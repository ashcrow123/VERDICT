import pytest

from diverge_topo.domain.models import ReasoningStep, Trajectory
from diverge_topo.domain.topology import DirectedEdge, DirectedGraph
from diverge_topo.tasks.answer_matcher import MathSympyMatcher


def _traj(agent_id: int, answer: str, content: str, logprob: float | None = None) -> Trajectory:
    matcher = MathSympyMatcher()
    return Trajectory(
        agent_id=agent_id,
        round_idx=1,
        steps=(ReasoningStep(1, content),),
        raw_answer=answer,
        canonical_answer=matcher.canonicalize(answer),
        avg_logprob=logprob,
        raw_response=content,
    )


def test_equivalent_answers_share_a_group_until_grouping_is_disabled():
    from diverge_topo.components.grouping import OpinionGrouper
    from diverge_topo.components.representative import build_selector

    matcher = MathSympyMatcher()
    population = [
        _traj(0, r"\frac{1}{2}", "half"),
        _traj(1, "0.5", "decimal"),
        _traj(2, "50%", "percent"),
        _traj(3, "3", "three"),
    ]
    selector = build_selector("auto", seed=0)
    grouped = OpinionGrouper(matcher, selector, enabled=True).group(population)
    assert len(grouped) == 2
    sizes = sorted(len(group.member_ids) for group in grouped)
    assert sizes == [1, 3]
    split = OpinionGrouper(matcher, selector, enabled=False).group(population)
    assert len(split) == 4


def test_logprob_selector_prefers_higher_score_and_singleton_is_free():
    from diverge_topo.components.representative import LogProbSelector

    population = [
        _traj(0, "1", "short", -0.9),
        _traj(1, "1", "x" * 40, -0.2),
    ]
    chosen, score = LogProbSelector().select(population, population)
    assert chosen.agent_id == 1
    assert score == pytest.approx(-0.2)
    only, _ = LogProbSelector().select([population[0]], population)
    assert only.agent_id == 0


def test_semantic_pair_uses_median_length_when_similarity_ties():
    from diverge_topo.components.representative import SemanticCentralitySelector

    short = _traj(0, "1", "a")
    long = _traj(1, "1", "b" * 200)
    population = [short, long, _traj(2, "9", "c" * 200)]
    chosen, _ = SemanticCentralitySelector().select([short, long], population)
    assert chosen.agent_id == 1


def test_directed_graph_accepts_a_star_and_rejects_a_cycle():
    graph = DirectedGraph()
    graph.add_edge(DirectedEdge(0, 1))
    graph.add_edge(DirectedEdge(0, 2))
    assert graph.is_dag()
    assert graph.out_degree(0) == 2
    assert graph.in_degree(1) == 1
    graph.assert_star_from(0)
    cyc = DirectedGraph([DirectedEdge(0, 1), DirectedEdge(1, 0)])
    assert not cyc.is_dag()
    with pytest.raises(ValueError):
        cyc.assert_dag()
