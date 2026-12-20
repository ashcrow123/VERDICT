"""步骤 2：异步对齐的首次分叉定位，以及淘汰赛配对缓存。"""

from __future__ import annotations

import hashlib
import re

from diverge_topo.domain.models import CallRole, DivergenceCrux, OpinionGroup, Trajectory
from diverge_topo.llm.structured_parser import JSONExtractError, extract_json_object
from diverge_topo.prompting import PromptStore
from diverge_topo.tasks.answer_matcher import extract_boxed

_BOXED = r"\boxed{"


def strip_boxed(text: str) -> str:
    current = text
    while True:
        start = current.find(_BOXED)
        if start < 0:
            break
        cursor = start + len(_BOXED)
        depth = 1
        end = None
        while cursor < len(current) and depth:
            if current[cursor] == "{":
                depth += 1
            elif current[cursor] == "}":
                depth -= 1
                if depth == 0:
                    end = cursor + 1
                    break
            cursor += 1
        if end is None:
            break
        current = (current[:start] + current[end:]).strip()
    current = re.sub(r"(?im)^answer\s*[:=].*$", "", current).strip()
    return current


_FINAL_ANSWER_TAIL_RE = re.compile(
    r"""(?:(?P<prefix>^|.*?(?:[.!?]\s+|\n+))|(?P<clause_prefix>.*?)[,;]\s*)
    (?:(?:therefore|thus|hence|so)\s*,?\s*)?
    (?:\*\*)?\s*
    (?:
        (?:the\s+)?final\s+answer\s*(?:\*\*)?\s*(?:is|:|=)
        |
        the\s+answer\s*(?:\*\*)?\s*(?:is|:|=)
        |
        answer\s*(?:\*\*)?\s*[:=]
    )
    [^\n]*\s*$
    """,
    re.VERBOSE | re.IGNORECASE | re.DOTALL,
)


def _strip_final_answer_sentences(text: str) -> str:
    """移除末尾或独立成行的显式答案收尾句。"""

    current = strip_boxed(text).strip()
    while current:
        match = _FINAL_ANSWER_TAIL_RE.fullmatch(current)
        if match is None:
            break
        prefix = match.group("prefix")
        shortened = (prefix if prefix is not None else match.group("clause_prefix")).strip()
        if shortened == current:
            break
        current = shortened
    return current


strip_final_answer_sentences = _strip_final_answer_sentences


def _truncate_locator_step(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    marker = "\n...\n"
    if limit <= len(marker) + 1:
        return text[:limit]
    remaining = limit - len(marker)
    head_size = max(1, int(remaining * 0.6))
    tail_size = remaining - head_size
    return f"{text[:head_size]}{marker}{text[-tail_size:] if tail_size else ''}"


def _format_for_locator(trajectory: Trajectory, max_total_chars: int = 10000) -> str:
    """生成带步号、去答案且对每一步均匀压缩的定位器输入。"""

    if trajectory.steps:
        numbered = [
            (step.step_idx, _strip_final_answer_sentences(step.content))
            for step in trajectory.steps
        ]
    else:
        numbered = [(1, _strip_final_answer_sentences(trajectory.reasoning_text))]

    rendered = "\n".join(
        f"[Step {step_idx}] {content}".rstrip() for step_idx, content in numbered
    )
    if len(rendered) <= max_total_chars:
        return rendered

    labels = [f"[Step {step_idx}]" for step_idx, _ in numbered]
    fixed_size = sum(len(label) for label in labels) + max(0, len(labels) - 1)
    content_budget = max(0, max_total_chars - fixed_size - len(labels))
    per_step, remainder = divmod(content_budget, len(numbered))
    lines: list[str] = []
    for position, ((_, content), label) in enumerate(zip(numbered, labels, strict=True)):
        allowance = per_step + (1 if position < remainder else 0)
        shortened = _truncate_locator_step(content, allowance)
        lines.append(f"{label} {shortened}".rstrip())
    return "\n".join(lines)


def _normalize_step(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _endpoint_count(llm) -> int:
    endpoints = getattr(llm, "endpoints", None)
    if not endpoints:
        return 1
    size = len(endpoints)
    return size if size >= 2 else 1


def trajectory_fingerprint(trajectory: Trajectory) -> str:
    raw = trajectory.raw_response or trajectory.reasoning_text
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class CruxCache:
    """同一轮淘汰赛内的配对缓存。查询反向键时交换分叉步。"""

    def __init__(self, backing: dict[str, dict] | None = None) -> None:
        self._items: dict[tuple[int, int], DivergenceCrux] = {}
        self._backing: dict[str, dict] = {} if backing is None else backing

    def get(self, group_u: int, group_v: int) -> DivergenceCrux | None:
        direct = self._items.get((group_u, group_v))
        if direct is not None:
            return direct
        reverse = self._items.get((group_v, group_u))
        if reverse is None:
            return None
        return DivergenceCrux(
            group_u=group_u,
            group_v=group_v,
            consensus_prefix=reverse.consensus_prefix,
            u_diverge_step_idx=reverse.v_diverge_step_idx,
            v_diverge_step_idx=reverse.u_diverge_step_idx,
            step_u_crux=reverse.step_v_crux,
            step_v_crux=reverse.step_u_crux,
            divergence_category=reverse.divergence_category,
            locator_agent_id=reverse.locator_agent_id,
            u_post_chain=reverse.v_post_chain,
            v_post_chain=reverse.u_post_chain,
            u_challenge_to_v=reverse.v_challenge_to_u,
            v_challenge_to_u=reverse.u_challenge_to_v,
        )

    def put(self, crux: DivergenceCrux) -> None:
        self._items[(crux.group_u, crux.group_v)] = crux

    def get_by_fingerprints(
        self, hu: str, hv: str, group_u: int, group_v: int
    ) -> DivergenceCrux | None:
        direct = self._backing.get(f"{hu}|||{hv}")
        if direct is not None:
            return DivergenceCrux(
                group_u=group_u,
                group_v=group_v,
                consensus_prefix=tuple(direct["consensus_prefix"]),
                u_diverge_step_idx=direct["u_diverge_step_idx"],
                v_diverge_step_idx=direct["v_diverge_step_idx"],
                step_u_crux=direct["step_u_crux"],
                step_v_crux=direct["step_v_crux"],
                divergence_category=direct["divergence_category"],
                locator_agent_id=direct["locator_agent_id"],
                u_post_chain=tuple(direct["u_post_chain"]),
                v_post_chain=tuple(direct["v_post_chain"]),
                u_challenge_to_v=direct["u_challenge_to_v"],
                v_challenge_to_u=direct["v_challenge_to_u"],
            )
        reverse = self._backing.get(f"{hv}|||{hu}")
        if reverse is None:
            return None
        return DivergenceCrux(
            group_u=group_u,
            group_v=group_v,
            consensus_prefix=tuple(reverse["consensus_prefix"]),
            u_diverge_step_idx=reverse["v_diverge_step_idx"],
            v_diverge_step_idx=reverse["u_diverge_step_idx"],
            step_u_crux=reverse["step_v_crux"],
            step_v_crux=reverse["step_u_crux"],
            divergence_category=reverse["divergence_category"],
            locator_agent_id=reverse["locator_agent_id"],
            u_post_chain=tuple(reverse["v_post_chain"]),
            v_post_chain=tuple(reverse["u_post_chain"]),
            u_challenge_to_v=reverse["v_challenge_to_u"],
            v_challenge_to_u=reverse["u_challenge_to_v"],
        )

    def put_by_fingerprints(self, hu: str, hv: str, crux: DivergenceCrux) -> None:
        self._backing[f"{hu}|||{hv}"] = {
            "consensus_prefix": list(crux.consensus_prefix),
            "u_diverge_step_idx": int(crux.u_diverge_step_idx),
            "v_diverge_step_idx": int(crux.v_diverge_step_idx),
            "step_u_crux": str(crux.step_u_crux),
            "step_v_crux": str(crux.step_v_crux),
            "divergence_category": str(crux.divergence_category),
            "locator_agent_id": crux.locator_agent_id,
            "u_post_chain": list(crux.u_post_chain),
            "v_post_chain": list(crux.v_post_chain),
            "u_challenge_to_v": str(crux.u_challenge_to_v),
            "v_challenge_to_u": str(crux.v_challenge_to_u),
        }

    def __len__(self) -> int:
        return len(self._items)


def orient_crux(crux: DivergenceCrux, winner_group: int) -> tuple[tuple[str, ...], str]:
    if crux.group_u == winner_group:
        return crux.consensus_prefix, crux.step_u_crux
    if crux.group_v == winner_group:
        return crux.consensus_prefix, crux.step_v_crux
    raise KeyError(f"group {winner_group} is not part of the crux")


def lexical_divergence(group_u: OpinionGroup, group_v: OpinionGroup, left: Trajectory, right: Trajectory) -> DivergenceCrux:
    prefix: list[str] = []
    limit = min(len(left.steps), len(right.steps))
    index = 0
    while index < limit and _normalize_step(left.steps[index].content) == _normalize_step(
        right.steps[index].content
    ):
        prefix.append(left.steps[index].content)
        index += 1
    u_idx = min(index + 1, max(1, len(left.steps)))
    v_idx = min(index + 1, max(1, len(right.steps)))
    u_text = left.steps[u_idx - 1].content if left.steps else left.reasoning_text
    v_text = right.steps[v_idx - 1].content if right.steps else right.reasoning_text
    u_claim = strip_boxed(u_text)
    v_claim = strip_boxed(v_text)
    return DivergenceCrux(
        group_u=group_u.group_id,
        group_v=group_v.group_id,
        consensus_prefix=tuple(strip_boxed(item) for item in prefix),
        u_diverge_step_idx=u_idx,
        v_diverge_step_idx=v_idx,
        step_u_crux=u_claim,
        step_v_crux=v_claim,
        divergence_category="lexical_fallback",
        u_post_chain=_fallback_post_chain(left, u_idx, u_claim),
        v_post_chain=_fallback_post_chain(right, v_idx, v_claim),
    )


class DivergenceLocator:
    def __init__(
        self,
        llm,
        prompts: PromptStore,
        *,
        truncate_downstream: bool,
        temperature: float,
        max_tokens: int,
        cache: CruxCache | None = None,
        all_agent_ids: tuple[int, ...] = (),
        round_idx: int = 1,
        reasoning_effort: str | None = None,
        max_input_chars: int = 10000,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.truncate_downstream = truncate_downstream
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache if cache is not None else CruxCache()
        self.all_agent_ids = all_agent_ids
        self.round_idx = round_idx
        self.reasoning_effort = reasoning_effort
        self.max_input_chars = max_input_chars

    def _select_locator_agent_id(self, group_u: OpinionGroup, group_v: OpinionGroup) -> int:
        endpoint_count = _endpoint_count(self.llm)
        rotate = (self.round_idx + group_u.group_id + group_v.group_id) % endpoint_count
        used = {
            group_u.representative_id % endpoint_count,
            group_v.representative_id % endpoint_count,
        }
        if endpoint_count >= 3 and self.all_agent_ids:
            members_u = set(group_u.member_ids)
            members_v = set(group_v.member_ids)
            candidates = [
                aid
                for aid in self.all_agent_ids
                if aid % endpoint_count not in used
                and aid not in members_u
                and aid not in members_v
            ]
            if candidates:
                pick = (self.round_idx + group_u.group_id + group_v.group_id) % len(candidates)
                return candidates[pick]
        return rotate

    async def find(
        self,
        question: str,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        trajectories: dict[int, Trajectory],
    ) -> DivergenceCrux:
        left = trajectories.get(group_u.representative_id)
        right = trajectories.get(group_v.representative_id)
        if left is not None and right is not None:
            hu = trajectory_fingerprint(left)
            hv = trajectory_fingerprint(right)
            cached = self.cache.get_by_fingerprints(
                hu, hv, group_u.group_id, group_v.group_id
            )
            if cached is not None:
                self.cache.put(cached)
                return cached
        cached = self.cache.get(group_u.group_id, group_v.group_id)
        if cached is not None:
            return cached
        left = trajectories[group_u.representative_id]
        right = trajectories[group_v.representative_id]
        crux = await self._locate(question, group_u, group_v, left, right)
        self.cache.put(crux)
        self.cache.put_by_fingerprints(
            trajectory_fingerprint(left), trajectory_fingerprint(right), crux
        )
        return crux

    async def _locate(
        self,
        question: str,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        left: Trajectory,
        right: Trajectory,
    ) -> DivergenceCrux:
        prompt = self.prompts.render(
            "divergence_locator.j2",
            question=question,
            trajectory_u=_format_for_locator(left, max_total_chars=self.max_input_chars),
            trajectory_v=_format_for_locator(right, max_total_chars=self.max_input_chars),
        )
        locator_agent_id = self._select_locator_agent_id(group_u, group_v)
        messages = [{"role": "user", "content": prompt}]
        response = await self.llm.complete(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            logprobs=False,
            role=CallRole.DIVERGENCE_LOCATE,
            agent_id=locator_agent_id,
            reasoning_effort=self.reasoning_effort,
        )
        try:
            data = extract_json_object(response.text)
        except JSONExtractError:
            repair = list(messages)
            repair.append({"role": "assistant", "content": response.text})
            repair.append(
                {
                    "role": "user",
                    "content": "Return only the JSON object requested above. Do not add prose.",
                }
            )
            response = await self.llm.complete(
                repair,
                temperature=0.0,
                max_tokens=self.max_tokens,
                logprobs=False,
                role=CallRole.DIVERGENCE_LOCATE,
                agent_id=locator_agent_id,
                reasoning_effort=self.reasoning_effort,
            )
            try:
                data = extract_json_object(response.text)
            except JSONExtractError:
                return lexical_divergence(group_u, group_v, left, right)
        return self._from_payload(
            data, group_u, group_v, left, right, locator_agent_id=locator_agent_id
        )

    def _from_payload(
        self,
        data: dict,
        group_u: OpinionGroup,
        group_v: OpinionGroup,
        left: Trajectory,
        right: Trajectory,
        *,
        locator_agent_id: int | None = None,
    ) -> DivergenceCrux:
        u_idx = _clamp_step(data.get("u_diverge_step"), len(left.steps))
        v_idx = _clamp_step(data.get("v_diverge_step"), len(right.steps))
        prefix_raw = data.get("consensus_summary_steps") or []
        if not isinstance(prefix_raw, list):
            prefix_raw = []
        prefix = tuple(strip_boxed(str(item)).strip() for item in prefix_raw if str(item).strip())
        if not prefix and u_idx > 1:
            prefix = tuple(strip_boxed(step.content) for step in left.steps[: u_idx - 1])
        u_claim = str(data.get("u_crux_claim") or "").strip()
        v_claim = str(data.get("v_crux_claim") or "").strip()
        u_post_chain = _payload_chain(data.get("u_post_chain"))
        v_post_chain = _payload_chain(data.get("v_post_chain"))
        if not u_post_chain:
            u_post_chain = _fallback_post_chain(left, u_idx, u_claim)
        if not v_post_chain:
            v_post_chain = _fallback_post_chain(right, v_idx, v_claim)
        u_challenge_to_v = _clean_challenge(data.get("u_challenge_to_v"))
        v_challenge_to_u = _clean_challenge(data.get("v_challenge_to_u"))
        if left.steps:
            raw_u = left.steps[u_idx - 1].content
        else:
            raw_u = u_claim or left.reasoning_text
        if right.steps:
            raw_v = right.steps[v_idx - 1].content
        else:
            raw_v = v_claim or right.reasoning_text
        if self.truncate_downstream:
            step_u = strip_boxed(raw_u)
            step_v = strip_boxed(raw_v)
            prefix = tuple(strip_boxed(item) for item in prefix)
        else:
            step_u = _full_visible(left)
            step_v = _full_visible(right)
        category = str(data.get("divergence_type") or data.get("divergence_category") or "")
        return DivergenceCrux(
            group_u=group_u.group_id,
            group_v=group_v.group_id,
            consensus_prefix=prefix,
            u_diverge_step_idx=u_idx,
            v_diverge_step_idx=v_idx,
            step_u_crux=step_u,
            step_v_crux=step_v,
            divergence_category=category,
            locator_agent_id=locator_agent_id,
            u_post_chain=u_post_chain,
            v_post_chain=v_post_chain,
            u_challenge_to_v=u_challenge_to_v,
            v_challenge_to_u=v_challenge_to_u,
        )


def _payload_chain(value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for item in value:
        text = _strip_final_answer_sentences(str(item)).strip()
        if text:
            cleaned.append(text)
        if len(cleaned) == 5:
            break
    return tuple(cleaned)


def _clean_challenge(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", _strip_final_answer_sentences(str(value))).strip()


def _fallback_post_chain(
    trajectory: Trajectory,
    diverge_idx: int,
    crux_claim: str,
) -> tuple[str, ...]:
    if trajectory.steps:
        chain: list[str] = []
        for step in trajectory.steps[diverge_idx - 1 : diverge_idx + 3]:
            cleaned = _strip_final_answer_sentences(step.content).strip()
            if cleaned:
                chain.append(cleaned[:600].strip())
        return tuple(chain)
    cleaned_claim = _strip_final_answer_sentences(crux_claim).strip()
    return (cleaned_claim[:600].strip(),) if cleaned_claim else ()


def _clamp_step(value, size: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = 1
    if size <= 0:
        return 1
    return min(max(parsed, 1), size)


def _full_visible(trajectory: Trajectory) -> str:
    answer = trajectory.raw_answer or ""
    boxed = f"\n\\boxed{{{answer}}}" if answer else ""
    return f"{trajectory.reasoning_text}{boxed}".strip()


def blind_answer_leaked(text: str) -> bool:
    return extract_boxed(text) is not None or bool(re.search(r"(?i)\banswer\s*[:=]", text))
