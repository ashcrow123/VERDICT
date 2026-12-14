"""从模型输出中提取 JSON 与分步标记。"""

from __future__ import annotations

import json
import re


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


def extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    if start < 0:
        raise JSONExtractError("no JSON object found")
    blob = _balanced_object(cleaned, start)
    if blob is None:
        raise JSONExtractError("unterminated JSON object")
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise JSONExtractError(str(exc)) from exc
    if not isinstance(data, dict):
        raise JSONExtractError("JSON value is not an object")
    return data


def extract_choice(text: str) -> str | None:
    try:
        data = extract_json_object(text)
    except JSONExtractError:
        data = None
    if data is not None:
        raw = str(data.get("choice", "")).strip().upper()
        if raw in {"A", "B", "TIE"}:
            return raw
    match = re.search(r"\b(TIE|A|B)\b", text.upper())
    if match:
        return match.group(1)
    return None


def extract_rationale(text: str) -> str:
    try:
        data = extract_json_object(text)
    except JSONExtractError:
        return ""
    return str(data.get("rationale", "")).strip()


def extract_loser_flaw(text: str) -> str:
    try:
        data = extract_json_object(text)
    except JSONExtractError:
        return ""
    return str(data.get("loser_flaw", "")).strip()
