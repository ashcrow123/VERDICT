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


def _diff(sample_id: str, difficulty: object) -> ProblemSample:
    return ProblemSample(
        id=sample_id,
        question="q",
        gold_answer="1",
        metadata={"difficulty": difficulty},
    )


def test_difficulty_interval_keeps_closed_t4_range():
    rows = [
        _diff("low", 6.9),
        _diff("edge", 7),
        _diff("mid", 7.5),
        _diff("high", 10),
        _diff("over", 10.25),
        _diff("missing", "hard"),
    ]
    kept = select_samples(rows, difficulty_min=7, difficulty_max=10)
    assert [sample.id for sample in kept] == ["edge", "mid", "high"]


def test_stratum_draw_is_stable_and_caps_each_group():
    rows = []
    for kind, count in (("sudoku", 8), ("tapa", 3), ("slither", 5)):
        for index in range(count):
            rows.append(
                ProblemSample(
                    id=f"{kind}-{index:02d}",
                    question="q",
                    gold_answer="https://puzz.link/p?x",
                    metadata={"pid": kind},
                )
            )
    picked = select_samples(rows, stratum_field="pid", per_stratum=5, sample_seed=42)
    again = select_samples(list(reversed(rows)), stratum_field="pid", per_stratum=5, sample_seed=42)
    assert [sample.id for sample in picked] == [sample.id for sample in again]
    counts = {}
    for sample in picked:
        counts[sample.metadata["pid"]] = counts.get(sample.metadata["pid"], 0) + 1
    assert counts == {"slither": 5, "sudoku": 5, "tapa": 3}


def test_new_benchmarks_load_their_hundred_item_slices():
    root = project_root()
    base = root / "configs/base.yaml"
    method = root / "configs/methods/diverge_topo.yaml"
    model = root / "configs/models/gpt41_mini.yaml"

    small = load_experiment(base, method, model, root / "configs/datasets/smallmath.yaml")
    small_rows = load_dataset(small.dataset)
    assert small.dataset.levels == [1, 2, 3, 4, 5, 6]
    assert small.dataset.sample_seed == 529
    assert small.dataset.sample_size == 100
    assert len(small_rows) == 100
    assert {row.metadata["level"] for row in small_rows} == {1, 2, 3, 4, 5, 6}

    omni = load_experiment(base, method, model, root / "configs/datasets/omni_math_rule.yaml")
    omni_rows = load_dataset(omni.dataset)
    assert omni.dataset.matcher == "math_rule"
    assert omni.dataset.difficulty_min == 7
    assert omni.dataset.difficulty_max == 10
    assert len(omni_rows) == 100
    assert all(7 <= row.metadata["difficulty"] <= 10 for row in omni_rows)

    pencil = load_experiment(base, method, model, root / "configs/datasets/pencil_puzzle.yaml")
    pencil_rows = load_dataset(pencil.dataset)
    assert pencil.dataset.matcher == "pencil_puzzle"
    assert pencil.dataset.per_stratum == 5
    assert pencil.dataset.initial_prompt == "pencil_initial.j2"
    assert len(pencil_rows) == 100
    counts = {}
    for row in pencil_rows:
        counts[row.metadata["pid"]] = counts.get(row.metadata["pid"], 0) + 1
    assert len(counts) == 20
    assert set(counts.values()) == {5}
