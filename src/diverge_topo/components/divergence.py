"""步骤 2：异步对齐的首次分叉定位，以及淘汰赛配对缓存。"""

from __future__ import annotations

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


def _normalize_step(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _endpoint_count(llm) -> int:
    endpoints = getattr(llm, "endpoints", None)
    if not endpoints:
        return 1
    size = len(endpoints)
    return size if size >= 2 else 1


class CruxCache:
    """同一轮淘汰赛内的配对缓存。查询反向键时交换分叉步。"""

    def __init__(self) -> None:
        self._items: dict[tuple[int, int], DivergenceCrux] = {}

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
        )

    def put(self, crux: DivergenceCrux) -> None:
        self._items[(crux.group_u, crux.group_v)] = crux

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
    return DivergenceCrux(
        group_u=group_u.group_id,
        group_v=group_v.group_id,
        consensus_prefix=tuple(strip_boxed(item) for item in prefix),
        u_diverge_step_idx=u_idx,
        v_diverge_step_idx=v_idx,
        step_u_crux=strip_boxed(u_text),
        step_v_crux=strip_boxed(v_text),
        divergence_category="lexical_fallback",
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
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.truncate_downstream = truncate_downstream
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache or CruxCache()
        self.all_agent_ids = all_agent_ids
        self.round_idx = round_idx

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
        cached = self.cache.get(group_u.group_id, group_v.group_id)
        if cached is not None:
            return cached
        left = trajectories[group_u.representative_id]
        right = trajectories[group_v.representative_id]
        crux = await self._locate(question, group_u, group_v, left, right)
        self.cache.put(crux)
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
            trajectory_u=left.reasoning_text,
            trajectory_v=right.reasoning_text,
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
        )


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
