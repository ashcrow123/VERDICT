"""Pencil Puzzle Bench 的走子重放判分。

对错不比较标准走法字符串。模型给出 JSON 走子列表后，用作者仓库里的
``ppbench.Puzzle`` 在原题上重放，以 ``isComplete()`` 为准。
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar

from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher, extract_boxed
from diverge_topo.tasks.dataset_loader import ProblemSample


_PUZZLE_URL: ContextVar[str | None] = ContextVar("pencil_puzzle_url", default=None)
_REPLAY = None
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)


def bind_puzzle_url(url: str | None):
    return _PUZZLE_URL.set(url)


def reset_puzzle_url(token) -> None:
    _PUZZLE_URL.reset(token)


def current_puzzle_url() -> str | None:
    return _PUZZLE_URL.get()


def puzzle_url_of(problem: ProblemSample) -> str | None:
    for key in ("puzzlink_url", "puzzle_url"):
        value = problem.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    gold = problem.gold_answer.strip()
    if gold.startswith("http://") or gold.startswith("https://"):
        return gold
    return None


def set_puzzle_replay(fn) -> None:
    """测试注入。传入 None 时恢复作者仓库的 ppbench 重放。"""
    global _REPLAY
    _REPLAY = fn


def _ppbench_replay(url: str, moves: list[str]) -> bool:
    try:
        from ppbench.puzzle import Puzzle
    except ImportError as exc:
        raise ImportError(
            "Pencil Puzzle 判分需要 Node.js 和 ppbench。"
            "在仓库根目录执行："
            "uv pip install --python .venv/bin/python "
            "'ppbench @ git+https://github.com/approximatelabs/pencil-puzzle-bench'"
        ) from exc
    fresh = Puzzle.from_url(url)
    for move in moves:
        try:
            fresh.send_move(move)
        except Exception:
            return False
    return bool(fresh.isComplete())


def replay_solved(url: str, moves: list[str]) -> bool:
    replay = _ppbench_replay if _REPLAY is None else _REPLAY
    return bool(replay(url, moves))


def _as_url(text: str | None) -> str | None:
    if text is None:
        return None
    raw = str(text).strip()
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw.split()[0]
    return None


def parse_moves(text: str | None) -> list[str] | None:
    if text is None:
        return None
    raw = str(text).strip()
    boxed = extract_boxed(raw)
    if boxed is not None:
        raw = boxed.strip()
    match = _JSON_BLOCK.search(raw)
    candidate = match.group(1) if match else raw
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if isinstance(data, list) and all(isinstance(item, str) for item in data):
        return data
    return None


def _canonical_moves(moves: list[str]) -> str:
    return json.dumps(moves, ensure_ascii=False, separators=(",", ":"))


class PencilPuzzleMatcher(AnswerEquivalenceMatcher):
    def canonicalize(self, raw: str | None) -> str | None:
        url = _as_url(raw)
        if url is not None:
            return url
        moves = parse_moves(raw)
        if moves is not None:
            return _canonical_moves(moves)
        if raw is None:
            return None
        text = str(raw).strip()
        return text or None

    def equivalent(self, left: str | None, right: str | None) -> bool:
        left_url = _as_url(left)
        right_url = _as_url(right)
        left_moves = None if left_url else parse_moves(left)
        right_moves = None if right_url else parse_moves(right)
        if left_url and right_moves is not None:
            return replay_solved(left_url, right_moves)
        if right_url and left_moves is not None:
            return replay_solved(right_url, left_moves)
        if left_url and right_url:
            return left_url == right_url
        if left_moves is None or right_moves is None:
            return False
        if _canonical_moves(left_moves) == _canonical_moves(right_moves):
            return True
        url = current_puzzle_url()
        if not url:
            return False
        return replay_solved(url, left_moves) and replay_solved(url, right_moves)
