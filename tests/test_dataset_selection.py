"""评测集按难度过滤，并按种子抽取固定数量。"""

from diverge_topo.config import DatasetConfig, load_experiment
from diverge_topo.paths import project_root
from diverge_topo.tasks.dataset_loader import ProblemSample, load_dataset, select_samples


def _sample(sample_id: str, level: object | None) -> ProblemSample:
    metadata = {} if level is None else {"level": level}
    return ProblemSample(id=sample_id, question="q", gold_answer="1", metadata=metadata)


def test_math500_keeps_only_levels_4_and_5():
    root = project_root()
    experiment = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/diverge_topo.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )
    assert experiment.dataset.levels == [4, 5]
    assert experiment.dataset.sample_size == 100
    assert experiment.dataset.sample_seed == 42
    samples = load_dataset(experiment.dataset)
    assert [sample.id for sample in samples] == ["math-1", "math-2"]
    assert {sample.metadata["level"] for sample in samples} == {4, 5}


def test_level_labels_and_missing_levels():
    rows = [
        _sample("a", 4),
        _sample("b", "Level 5"),
        _sample("c", "3"),
        _sample("d", None),
    ]
    kept = select_samples(rows, levels=[4, 5])
    assert [sample.id for sample in kept] == ["a", "b"]


def test_level_filter_runs_before_the_fixed_draw():
    rows = [_sample(f"hard-{index:03d}", 4 + index % 2) for index in range(140)]
    rows.extend(_sample(f"easy-{index:03d}", 3) for index in range(40))
    picked = select_samples(rows, levels=[4, 5], sample_size=100, sample_seed=42)
    assert len(picked) == 100
    assert {sample.metadata["level"] for sample in picked} <= {4, 5}
    again = select_samples(list(reversed(rows)), levels=[4, 5], sample_size=100, sample_seed=42)
    assert [sample.id for sample in picked] == [sample.id for sample in again]


def test_logiqa_and_gpqa_sample_100_with_a_stable_seed():
    root = project_root()
    base = root / "configs/base.yaml"
    method = root / "configs/methods/diverge_topo.yaml"
    model = root / "configs/models/gpt41_mini.yaml"
    for relative in ("configs/datasets/logiqa2.yaml", "configs/datasets/gpqa_diamond.yaml"):
        experiment = load_experiment(base, method, model, root / relative)
        assert experiment.dataset.sample_size == 100
        assert experiment.dataset.sample_seed == 42
        assert load_dataset(experiment.dataset)

    pool = [_sample(f"item-{index:03d}", None) for index in range(180)]
    first = select_samples(pool, sample_size=100, sample_seed=42)
    second = select_samples(list(reversed(pool)), sample_size=100, sample_seed=42)
    assert len(first) == 100
    assert [sample.id for sample in first] == [sample.id for sample in second]
    assert first != select_samples(pool, sample_size=100, sample_seed=7)


def test_dataset_config_accepts_the_new_fields():
    config = DatasetConfig(
        name="math500",
        path="data/samples/math500.jsonl",
        levels=[4, 5],
        sample_size=100,
        sample_seed=42,
    )
    assert config.levels == [4, 5]
