import json

from diverge_topo.tasks.dataset_loader import ProblemSample
from diverge_topo.tasks.pencil_matcher import (
    PencilPuzzleMatcher,
    bind_puzzle_url,
    puzzle_url_of,
    reset_puzzle_url,
    set_puzzle_replay,
)


URL = "https://puzz.link/p?sudoku/test"


def _replay(url: str, moves: list[str]) -> bool:
    return url == URL and moves[:1] == ["mouse,left,1,1"]


def test_replay_scores_a_move_list_against_the_puzzle_url():
    set_puzzle_replay(_replay)
    try:
        matcher = PencilPuzzleMatcher()
        solved = json.dumps(["mouse,left,1,1", "mouse,right,2,2"])
        missed = json.dumps(["mouse,left,9,9"])
        assert matcher.equivalent(solved, URL)
        assert not matcher.equivalent(missed, URL)
        assert matcher.equivalent(rf"\boxed{{{solved}}}", URL)
    finally:
        set_puzzle_replay(None)


def test_different_solving_move_lists_form_one_group_on_the_same_board():
    set_puzzle_replay(_replay)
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
        set_puzzle_replay(None)
