"""从模型输出中提取 JSON 与分步标记。"""

from __future__ import annotations

import json
import re

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JUDGE_KEYS = frozenset(
    {"choice", "rationale", "analysis", "loser_flaw", "fault_location", "fault_step_hint"}
)
_ALL_SCHEMA_KEYS = (
    "rationale",
    "analysis",
    "loser_flaw",
    "fault_location",
    "fault_step_hint",
    "choice",
    "u_diverge_step",
    "v_diverge_step",
    "consensus_summary_steps",
    "u_crux_claim",
    "v_crux_claim",
    "u_post_chain",
    "v_post_chain",
    "u_challenge_to_v",
    "v_challenge_to_u",
    "divergence_type",
    "divergence_category",
)
_KEYS_ALT = "|".join(_ALL_SCHEMA_KEYS)
_NEXT_KEY_RE = re.compile(rf'\s*"(?:{_KEYS_ALT})"\s*:', flags=re.IGNORECASE)
_ANY_KEY_AFTER_COMMA_RE = re.compile(r'\s*"[^"\n]{1,40}"\s*:')
_JSON_VAL_START_RE = re.compile(r'\s*(?:"|\[|\{|-?\d|true\b|false\b|null\b)')
_SCHEMA_OBJECT_START_RE = re.compile(rf'\{{\s*"(?:{_KEYS_ALT})"\s*:', flags=re.IGNORECASE)
_PLAIN_HEADER_IN_STR_RE = re.compile(
    r"(?im)^[ \t]*\*{0,2}(?:loser[ _]flaw|fault[ _]location|fault[ _]step[ _]hint|choice)\*{0,2}\s*:"
)
_PLAIN_BOUNDARY_RE = re.compile(
    r"\n\s*(?:\*{0,2}(?:final\s+)?(?:choice|rationale|analysis|loser[ _]flaw|fault[ _]location|fault[ _]step[ _]hint)\*{0,2}\s*[:=]|\*{2}(?:final\s+)?(?:choice|rationale|analysis|loser[ _]flaw|fault[ _]location|fault[ _]step[ _]hint)\s*[:=]\*{2})|\n\s*\}\s*$",
    flags=re.IGNORECASE,
)
_FIELD_BOUNDARY_RE = re.compile(
    r'(?:"\s*,?\s*|\n\s*)"?(?:rationale|analysis|loser_flaw|fault_location|fault_step_hint|choice)"?\s*:|"\s*\}|\n\s*(?:\*{0,2}(?:final\s+)?(?:choice|rationale|analysis|loser[ _]flaw|fault[ _]location|fault[ _]step[ _]hint)\*{0,2}\s*[:=]|\*{2}(?:final\s+)?(?:choice|rationale|analysis|loser[ _]flaw|fault[ _]location|fault[ _]step[ _]hint)\s*[:=]\*{2})|\n\s*\}\s*$',
    flags=re.IGNORECASE,
)


class JSONExtractError(ValueError):
    pass


def _balanced_object(text: str, start: int) -> str | None:
    depth = 0
    in_str = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_str:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_str = False
            continue
        if char == '"':
            in_str = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _all_balanced_objects(text: str) -> list[str]:
    """Scan all balanced top-level `{...}` substrings in `text`."""
    objects: list[str] = []
    pos = 0
    while pos < len(text):
        start = text.find("{", pos)
        if start < 0:
            break
        blob = _balanced_object(text, start)
        if blob is not None:
            objects.append(blob)
            pos = start + len(blob)
        else:
            pos = start + 1
    return objects


def _repair_json_string(blob: str) -> str:
    """Repair unescaped LaTeX backslashes and raw control chars inside JSON string literals."""
    out: list[str] = []
    in_str = False
    i = 0
    n = len(blob)
    while i < n:
        ch = blob[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue

        if ch == '"':
            out.append('"')
            in_str = False
            i += 1
        elif ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = blob[i + 1]
            if nxt in ('"', "\\", "/", "n"):
                out.append("\\" + nxt)
                i += 2
            elif nxt == "u":
                if i + 6 <= n and all(c in _HEX_DIGITS for c in blob[i + 2 : i + 6]):
                    out.append(blob[i : i + 6])
                    i += 6
                else:
                    out.append("\\\\u")
                    i += 2
            elif nxt in ("f", "b", "r", "t"):
                if i + 2 < n and blob[i + 2].isascii() and blob[i + 2].isalpha():
                    out.append("\\\\" + nxt)
                else:
                    out.append("\\" + nxt)
                i += 2
            else:
                out.append("\\\\" + nxt)
                i += 2
        elif ord(ch) < 0x20:
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(f"\\u{ord(ch):04x}")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _repair_json_structure(blob: str) -> str:
    """Repair common structural defects (missing quotes/commas, unescaped inner quotes)."""
    # 1. Stray ')' after closing quote before comma + known key.
    s = re.sub(rf'"\)\s*,(\s*"?(?:{_KEYS_ALT})"\s*:)', r'",\1', blob, flags=re.IGNORECASE)
    # 2. Missing opening quote on known keys.
    s = re.sub(rf'(\{{\s*)({_KEYS_ALT})"(\s*:)', r'\1"\2"\3', s, flags=re.IGNORECASE)
    s = re.sub(rf'("\s*,\s*)({_KEYS_ALT})"(\s*:)', r'\1"\2"\3', s, flags=re.IGNORECASE)
    s = re.sub(rf'("\s*\n[ \t]*)({_KEYS_ALT})"(\s*:)', r'",\n"\2"\3', s, flags=re.IGNORECASE)
    s = re.sub(
        rf'(?<![",{{\[\s])([ \t]*\n+[ \t]*)({_KEYS_ALT})"(\s*:)',
        r'",\1"\2"\3',
        s,
        flags=re.IGNORECASE,
    )

    # 3/4. Deterministic state machine inside JSON strings (run before comma regex on non-strings
    # so we don't insert commas inside unclosed string literals).
    out: list[str] = []
    stack: list[str] = []
    expect_key = False
    in_str = False
    is_key = False
    last_non_ws = ""
    str_start_out_idx = 0
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        if not in_str:
            if ch == '"':
                if (
                    stack
                    and stack[-1] == "{"
                    and not expect_key
                    and _NEXT_KEY_RE.match(s, i)
                    and last_non_ws not in (":", ",", "{")
                ):
                    out.append(",")
                    expect_key = True
                is_key = expect_key
                in_str = True
                out.append(ch)
                str_start_out_idx = len(out)
                i += 1
                continue
            if ch == "{":
                stack.append("{")
                expect_key = True
                last_non_ws = ch
            elif ch == "[":
                stack.append("[")
                expect_key = False
                last_non_ws = ch
            elif ch == "}":
                if stack and stack[-1] == "{":
                    stack.pop()
                expect_key = False
                last_non_ws = ch
            elif ch == "]":
                if stack and stack[-1] == "[":
                    stack.pop()
                expect_key = False
                last_non_ws = ch
            elif ch == ",":
                expect_key = bool(stack and stack[-1] == "{")
                last_non_ws = ch
            elif ch == ":":
                expect_key = False
                last_non_ws = ch
            elif not ch.isspace():
                last_non_ws = ch
            out.append(ch)
            i += 1
            continue

        # Inside string
        if ch == "\\":
            if i + 1 < n:
                out.append(s[i : i + 2])
                i += 2
            else:
                out.append("\\\\")
                i += 1
            continue

        if ch == '"':
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            nxt = s[j] if j < n else ""
            if is_key:
                if j < n and nxt == ":":
                    out.append('"')
                    in_str = False
                    is_key = False
                    last_non_ws = '"'
                else:
                    out.append('\\"')
                i += 1
                continue

            if nxt == '"' and _NEXT_KEY_RE.match(s, j):
                out.append('",')
                in_str = False
                expect_key = True
                last_non_ws = ","
                i += 1
                continue

            closes = False
            if j >= n or nxt in ("}", "]"):
                closes = True
            elif nxt == ",":
                if stack and stack[-1] == "{":
                    closes = bool(
                        _NEXT_KEY_RE.match(s, j + 1) or _ANY_KEY_AFTER_COMMA_RE.match(s, j + 1)
                    )
                elif stack and stack[-1] == "[":
                    closes = bool(_JSON_VAL_START_RE.match(s, j + 1))
            if closes:
                out.append('"')
                in_str = False
                last_non_ws = '"'
            else:
                out.append('\\"')
            i += 1
            continue

        if ch == "\n" and not is_key:
            k = i + 1
            while k < n and s[k] in " \t\r\n":
                k += 1
            if k < n and s[k] == '"' and _NEXT_KEY_RE.match(s, k):
                out.append('",')
                out.append(s[i:k])
                in_str = False
                expect_key = True
                last_non_ws = ","
                i = k
                continue
            if (
                k == n - 1
                and s[k] == "}"
                and len(stack) == 1
                and stack[-1] == "{"
                and not _PLAIN_HEADER_IN_STR_RE.search("".join(out[str_start_out_idx:]))
            ):
                out.append('"')
                out.append(s[i:k])
                in_str = False
                last_non_ws = '"'
                i = k
                continue

        if (
            ch == "}"
            and not is_key
            and i == n - 1
            and len(stack) == 1
            and stack[-1] == "{"
            and not _PLAIN_HEADER_IN_STR_RE.search("".join(out[str_start_out_idx:]))
        ):
            out.append('"}')
            stack.pop()
            in_str = False
            last_non_ws = "}"
            i += 1
            continue

        out.append(ch)
        i += 1

    repaired = "".join(out)
    # 3. Missing comma after closed JSON value + newline before "<known_key>":.
    repaired = re.sub(
        rf'(["\]\}}0-9]|\btrue\b|\bfalse\b|\bnull\b)([ \t]*\n+[ \t]*)("(?:{_KEYS_ALT})"\s*:)',
        r"\1,\2\3",
        repaired,
        flags=re.IGNORECASE,
    )
    # 5. Final pass for LaTeX backslashes and raw control chars.
    return _repair_json_string(repaired)


def _try_parse_json_dict(blob: str) -> dict | None:
    """Parse `blob` into a dict, preferring LaTeX/control-char repaired JSON first."""
    repaired = _repair_json_string(blob)
    candidates = (repaired,) if repaired == blob else (repaired, blob)
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    struct_repaired = _repair_json_structure(blob)
    try:
        data = json.loads(struct_repaired)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _schema_fallback_slice(segment: str) -> str | None:
    matches = list(_SCHEMA_OBJECT_START_RE.finditer(segment))
    if not matches:
        return None
    start = matches[-1].start()
    last_close = segment.rfind("}", start)
    if last_close > start:
        return segment[start : last_close + 1]
    return None


def extract_json_object(text: str, *, preferred_keys: frozenset[str] | None = None) -> dict:
    cleaned = text.strip()
    candidates: list[str] = []
    fences = list(
        re.finditer(r"```(?:json)?\s*(.+?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    )
    for match in reversed(fences):
        block = match.group(1)
        candidates.extend(reversed(_all_balanced_objects(block)))
        fallback_slice = _schema_fallback_slice(block)
        if fallback_slice is not None:
            candidates.append(fallback_slice)

    candidates.extend(reversed(_all_balanced_objects(cleaned)))
    fallback_slice = _schema_fallback_slice(cleaned)
    if fallback_slice is not None:
        candidates.append(fallback_slice)

    fallback_nonempty: dict | None = None
    fallback_empty: dict | None = None
    for blob in candidates:
        data = _try_parse_json_dict(blob)
        if data is None:
            continue
        if preferred_keys and (preferred_keys & set(data.keys())):
            return data
        if data:
            if fallback_nonempty is None:
                fallback_nonempty = data
        elif fallback_empty is None:
            fallback_empty = data

    if fallback_nonempty is not None:
        return fallback_nonempty
    if fallback_empty is not None:
        return fallback_empty
    raise JSONExtractError("no valid JSON object found")


def _extract_judge_dict(text: str) -> dict | None:
    """Extract a JSON object only when it actually contains judge schema keys."""
    try:
        data = extract_json_object(text, preferred_keys=_JUDGE_KEYS)
    except JSONExtractError:
        return None
    if _JUDGE_KEYS & set(data.keys()):
        return data
    return None


def extract_choice(text: str) -> str | None:
    data = _extract_judge_dict(text)
    if data is not None and "choice" in data:
        raw = str(data.get("choice") or "").strip().upper()
        if raw in {"A", "B", "TIE"}:
            return raw

    quoted = re.findall(r'"?choice"?\s*:\s*"(A|B|TIE)"', text, flags=re.IGNORECASE)
    if quoted:
        return quoted[-1].upper()

    anchored = re.findall(
        r"(?:^|\n)\s*(?:\*{0,2}(?:final\s+)?choice\*{0,2}\s*[:=]|\*{2}(?:final\s+)?choice\s*[:=]\*{2})\s*\*{0,2}(TIE|A|B)\b",
        text,
        flags=re.IGNORECASE,
    )
    if anchored:
        return anchored[-1].upper()
    return None


def _ends_with_unescaped_quote(value: str) -> bool:
    """Return True if `value` ends with `"` preceded by an even number of backslashes."""
    if not value.endswith('"'):
        return False
    backslashes = 0
    idx = len(value) - 2
    while idx >= 0 and value[idx] == "\\":
        backslashes += 1
        idx -= 1
    return backslashes % 2 == 0


def _extract_field_fallback(text: str, keys: tuple[str, ...]) -> str:
    """Fallback field extractor anchored on the last key occurrence and known-key boundaries."""
    best_start = -1
    for key in keys:
        for match in re.finditer(
            rf'(?:^|[\n,{{\s])"?{re.escape(key)}"?\s*:\s*"',
            text,
            flags=re.IGNORECASE,
        ):
            if match.end() > best_start:
                best_start = match.end()
    if best_start >= 0:
        tail = text[best_start:]
        boundary = _FIELD_BOUNDARY_RE.search(tail)
        raw = tail[: boundary.start()] if boundary else tail
        raw = raw.rstrip()
        if boundary is None:
            raw = raw.rstrip("}, \t\r\n")
            if _ends_with_unescaped_quote(raw):
                raw = raw[:-1].rstrip()
        raw = raw.replace('\\"', '"').replace("\\n", "\n")
        return raw.strip()

    # Plain-text line-start Key: Value fallback (with optional bold Markdown markers).
    plain_start = -1
    for key in keys:
        key_pat = key.replace("_", "[ _]")
        pattern = (
            rf"(?:^|\n)\s*(?:\*{{0,2}}{key_pat}\*{{0,2}}\s*[:=]"
            rf"|\*{{2}}{key_pat}\s*[:=]\*{{2}})[ \t]*"
        )
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if match.end() > plain_start:
                plain_start = match.end()
    if plain_start < 0:
        return ""

    tail = text[plain_start:]
    boundary = _PLAIN_BOUNDARY_RE.search(tail)
    raw = tail[: boundary.start()] if boundary else tail
    raw = re.sub(r"^(?:\*\*\s*)+|(?:\s*\*\*)+$", "", raw.strip())
    return raw.strip()


def extract_rationale(text: str) -> str:
    data = _extract_judge_dict(text)
    if data is not None and ("rationale" in data or "analysis" in data):
        return str(data.get("rationale") or data.get("analysis") or "").strip()
    return _extract_field_fallback(text, ("rationale", "analysis"))


def extract_loser_flaw(text: str) -> str:
    data = _extract_judge_dict(text)
    if data is not None and "loser_flaw" in data:
        return str(data.get("loser_flaw") or "").strip()
    return _extract_field_fallback(text, ("loser_flaw",))


def extract_fault_location(text: str) -> str:
    data = _extract_judge_dict(text)
    if data is not None and "fault_location" in data:
        raw = str(data.get("fault_location") or "").strip().lower()
    else:
        raw = _extract_field_fallback(text, ("fault_location",)).strip().lower()
    match = re.match(r"^(crux_step|downstream|none)(?:\b|$)", raw)
    return match.group(1) if match else "none"


def extract_fault_step_hint(text: str) -> str:
    data = _extract_judge_dict(text)
    if data is not None and "fault_step_hint" in data:
        return str(data.get("fault_step_hint") or "").strip()
    return _extract_field_fallback(text, ("fault_step_hint",))


def has_explicit_none_fault_location(text: str) -> bool:
    """Return True if the judge explicitly emitted fault_location=\"none\"."""
    data = _extract_judge_dict(text)
    if data is not None and "fault_location" in data:
        return str(data.get("fault_location") or "").strip().lower() == "none"
    raw = _extract_field_fallback(text, ("fault_location",)).strip().lower()
    return bool(re.match(r"^none(?:\b|$)", raw))
