"""Pencil Puzzle Bench 的走子重放判分。

推理期 ``equivalent`` 只比较两套候选走子：规范化列表相同，或在当前题面上
重放后的终盘字符串相同，不调用 ``isComplete()``。终局 ``matches_gold``
才用 ``isComplete()``：一侧是 puzz.link URL、另一侧能解析出走子时重放判对错。
"""

from __future__ import annotations

import json
import re
import threading
from contextvars import ContextVar

from diverge_topo.tasks.answer_matcher import AnswerEquivalenceMatcher, extract_boxed
from diverge_topo.tasks.dataset_loader import ProblemSample


_PUZZLE_URL: ContextVar[str | None] = ContextVar("pencil_puzzle_url", default=None)
_REPLAY = None
_BOARD_STATE = None
_CACHE_LOCK = threading.Lock()
_SOLVED_CACHE: dict[tuple[str, str], bool] = {}
_BOARD_CACHE: dict[tuple[str, str], str | None] = {}
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)
_JSON_FENCE = re.compile(r"```json\s*(.*?)```", re.DOTALL)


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


def _clear_replay_caches() -> None:
    _SOLVED_CACHE.clear()
    _BOARD_CACHE.clear()


def set_puzzle_replay(fn) -> None:
    """测试注入。传入 None 时恢复作者仓库的 ppbench 重放。"""
    global _REPLAY
    with _CACHE_LOCK:
        _REPLAY = fn
        _clear_replay_caches()


def set_puzzle_board_state(fn) -> None:
    """测试注入终盘字符串。传入 None 时恢复 ppbench 的棋盘重放。"""
    global _BOARD_STATE
    with _CACHE_LOCK:
        _BOARD_STATE = fn
        _clear_replay_caches()


def _import_puzzle():
    try:
        from ppbench.puzzle import Puzzle
    except ImportError as exc:
        raise ImportError(
            "Pencil Puzzle 判分需要 Node.js 和 ppbench。"
            "在仓库根目录执行："
            "uv pip install --python .venv/bin/python "
            "'ppbench @ git+https://github.com/approximatelabs/pencil-puzzle-bench'"
        ) from exc
    return Puzzle


def _ppbench_replay(url: str, moves: list[str]) -> bool:
    fresh = _import_puzzle().from_url(url)
    for move in moves:
        try:
            fresh.send_move(move)
        except Exception:
            return False
    return bool(fresh.isComplete())


def _ppbench_board_state(url: str, moves: list[str]) -> str | None:
    fresh = _import_puzzle().from_url(url)
    for move in moves:
        try:
            fresh.send_move(move)
        except Exception:
            return None
    return fresh.get_string_repr()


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


def _replay_cache_key(url: str, moves: list[str]) -> tuple[str, str]:
    return (url, _canonical_moves(moves))


def replay_solved(url: str, moves: list[str]) -> bool:
    key = _replay_cache_key(url, moves)
    with _CACHE_LOCK:
        if key in _SOLVED_CACHE:
            return _SOLVED_CACHE[key]
        replay = _ppbench_replay if _REPLAY is None else _REPLAY
        result = bool(replay(url, moves))
        _SOLVED_CACHE[key] = result
        return result


def replay_board_state(url: str, moves: list[str]) -> str | None:
    key = _replay_cache_key(url, moves)
    with _CACHE_LOCK:
        if key in _BOARD_CACHE:
            return _BOARD_CACHE[key]
        board_state = _ppbench_board_state if _BOARD_STATE is None else _BOARD_STATE
        result = board_state(url, moves)
        _BOARD_CACHE[key] = result
        return result


def _nonempty_string_list(text: str) -> list[str] | None:
    try:
        data = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if isinstance(data, list) and data and all(isinstance(item, str) for item in data):
        return data
    return None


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

    def matches_gold(self, prediction: str | None, gold: str | None) -> bool:
        prediction_url = _as_url(prediction)
        gold_url = _as_url(gold)
        prediction_moves = None if prediction_url else parse_moves(prediction)
        gold_moves = None if gold_url else parse_moves(gold)
        if prediction_url and gold_moves is not None:
            return replay_solved(prediction_url, gold_moves)
        if gold_url and prediction_moves is not None:
            return replay_solved(gold_url, prediction_moves)
        if prediction_url and gold_url:
            return prediction_url == gold_url
        return False

    def equivalent(self, left: str | None, right: str | None) -> bool:
        if _as_url(left) or _as_url(right):
            return False
        left_moves = parse_moves(left)
        right_moves = parse_moves(right)
        if left_moves is None or right_moves is None:
            return False
        if _canonical_moves(left_moves) == _canonical_moves(right_moves):
            return True
        url = current_puzzle_url()
        if not url:
            return False
        left_state = replay_board_state(url, left_moves)
        right_state = replay_board_state(url, right_moves)
        return left_state is not None and left_state == right_state

    def extract_answer(self, text: str) -> str | None:
        boxed = extract_boxed(text)
        if boxed is not None:
            moves = parse_moves(boxed)
            if moves:
                return _canonical_moves(moves)
        chosen: list[str] | None = None
        for match in _JSON_FENCE.finditer(text):
            moves = _nonempty_string_list(match.group(1))
            if moves is not None:
                chosen = moves
        if chosen is not None:
            return _canonical_moves(chosen)
        return None
