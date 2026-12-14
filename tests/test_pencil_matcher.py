import json

from diverge_topo.tasks.dataset_loader import ProblemSample
from diverge_topo.tasks.pencil_matcher import (
    PencilPuzzleMatcher,
    bind_puzzle_url,
    puzzle_url_of,
    reset_puzzle_url,
    set_puzzle_board_state,
    set_puzzle_replay,
)


URL = "https://puzz.link/p?sudoku/test"


def _canonical(moves: list[str]) -> str:
    return json.dumps(moves, ensure_ascii=False, separators=(",", ":"))


def _replay(url: str, moves: list[str]) -> bool:
    return url == URL and moves[:1] == ["mouse,left,1,1"]


def test_replay_scores_a_move_list_against_the_puzzle_url():
    set_puzzle_replay(_replay)
    try:
        matcher = PencilPuzzleMatcher()
        solved = json.dumps(["mouse,left,1,1", "mouse,right,2,2"])
        missed = json.dumps(["mouse,left,9,9"])
        assert matcher.matches_gold(solved, URL)
        assert not matcher.matches_gold(missed, URL)
        assert matcher.matches_gold(rf"\boxed{{{solved}}}", URL)
        assert matcher.matches_gold(URL, URL)
        assert not matcher.matches_gold(solved, missed)
        assert not matcher.equivalent(solved, URL)
        assert matcher.equivalent(solved, solved)
        assert not matcher.equivalent(solved, missed)
    finally:
        set_puzzle_replay(None)


def test_different_solving_move_lists_form_one_group_on_the_same_board():
    def board(url: str, moves: list[str]) -> str:
        assert url == URL
        if moves == ["mouse,left,9,9"]:
            return "BOARD-WRONG"
        return "BOARD-SAME"

    set_puzzle_board_state(board)
    token = bind_puzzle_url(URL)
    try:
        matcher = PencilPuzzleMatcher()
        first = json.dumps(["mouse,left,1,1"])
        second = json.dumps(["mouse,left,1,1", "mouse,right,3,3"])
        wrong = json.dumps(["mouse,left,9,9"])
        assert matcher.equivalent(first, second)
        assert not matcher.equivalent(first, wrong)
        problem = ProblemSample(id="p", question="board", gold_answer=URL, metadata={})
        assert puzzle_url_of(problem) == URL
    finally:
        reset_puzzle_url(token)
        set_puzzle_board_state(None)


def test_equivalent_ignores_completion_when_final_boards_differ():
    replay_calls: list[tuple[str, tuple[str, ...]]] = []
    board_calls: list[tuple[str, ...]] = []

    def replay(url: str, moves: list[str]) -> bool:
        replay_calls.append((url, tuple(moves)))
        return True

    def board(url: str, moves: list[str]) -> str:
        assert url == URL
        board_calls.append(tuple(moves))
        if moves == ["mouse,left,1,1"]:
            return "BOARD-A"
        return "BOARD-B"

    set_puzzle_replay(replay)
    set_puzzle_board_state(board)
    token = bind_puzzle_url(URL)
    try:
        matcher = PencilPuzzleMatcher()
        moves1 = json.dumps(["mouse,left,1,1"])
        moves2 = json.dumps(["mouse,left,1,1", "mouse,right,3,3"])
        assert not matcher.equivalent(moves1, moves2)
        assert replay_calls == []
        assert board_calls == [
            ("mouse,left,1,1",),
            ("mouse,left,1,1", "mouse,right,3,3"),
        ]
        assert matcher.matches_gold(moves1, URL)
        assert matcher.matches_gold(moves2, URL)
    finally:
        reset_puzzle_url(token)
        set_puzzle_replay(None)
        set_puzzle_board_state(None)


def test_same_url_and_moves_replay_once():
    replay_calls: list[tuple[str, tuple[str, ...]]] = []
    board_calls: list[tuple[str, tuple[str, ...]]] = []

    def replay(url: str, moves: list[str]) -> bool:
        replay_calls.append((url, tuple(moves)))
        return url == URL

    def board(url: str, moves: list[str]) -> str:
        board_calls.append((url, tuple(moves)))
        return "SAME-BOARD"

    set_puzzle_replay(replay)
    set_puzzle_board_state(board)
    token = bind_puzzle_url(URL)
    try:
        matcher = PencilPuzzleMatcher()
        first = json.dumps(["mouse,left,1,1"])
        second = json.dumps(["mouse,right,4,4"])
        compact = _canonical(["mouse,left,1,1"])
        assert matcher.matches_gold(first, URL)
        assert matcher.matches_gold(URL, first)
        assert matcher.matches_gold(rf"\boxed{{{compact}}}", URL)
        assert replay_calls == [(URL, ("mouse,left,1,1",))]

        assert matcher.equivalent(first, second)
        assert matcher.equivalent(second, first)
        assert board_calls == [
            (URL, ("mouse,left,1,1",)),
            (URL, ("mouse,right,4,4",)),
        ]

        set_puzzle_replay(replay)
        assert matcher.matches_gold(first, URL)
        assert len(replay_calls) == 2

        set_puzzle_board_state(board)
        assert matcher.equivalent(first, second)
        assert len(board_calls) == 4
    finally:
        reset_puzzle_url(token)
        set_puzzle_replay(None)
        set_puzzle_board_state(None)


def test_extract_answer_reads_the_last_multiline_json_block():
    matcher = PencilPuzzleMatcher()
    text = (
        "I will leave the moves in a fenced block.\n"
        "```json\n"
        '["mouse,left,1,1",\n'
        ' "mouse,right,2,2"]\n'
        "```"
    )
    assert matcher.extract_answer(text) == _canonical(
        ["mouse,left,1,1", "mouse,right,2,2"]
    )

    earlier = (
        "```json\n"
        '["mouse,left,9,9"]\n'
        "```\n"
        "revised:\n"
        "```json\n"
        '["mouse,left,1,1",\n'
        ' "mouse,right,2,2"]\n'
        "```\n"
        "```json\n"
        '{"not": "a move list"}\n'
        "```"
    )
    assert matcher.extract_answer(earlier) == _canonical(
        ["mouse,left,1,1", "mouse,right,2,2"]
    )

    boxed = (
        '\\boxed{["mouse,left,1,1"]}\n'
        "```json\n"
        '["mouse,right,2,2"]\n'
        "```"
    )
    assert matcher.extract_answer(boxed) == _canonical(["mouse,left,1,1"])
