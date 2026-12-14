from pathlib import Path

import pytest

from diverge_topo.config import load_experiment, load_matrix
from diverge_topo.paths import project_root
from diverge_topo.tasks.dataset_loader import load_dataset


def test_all_declared_configs_validate():
    root = project_root()
    methods = sorted((root / "configs").rglob("*.yaml"))
    method_files = [
        path
        for path in methods
        if "methods" in path.parts or path.parent.name == "sensitivity"
    ]
    assert method_files
    for path in method_files:
        experiment = load_experiment(
            root / "configs/base.yaml",
            path,
            root / "configs/models/gpt41_mini.yaml",
            root / "configs/datasets/math500.yaml",
        )
        assert experiment.method.method_name
    pool = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/diverge_topo.yaml",
        root / "configs/models/heterogeneous_pool.example.yaml",
        root / "configs/datasets/logiqa2.yaml",
    )
    assert [item.model for item in pool.model.endpoints()] == [
        "qwen3.7-flash",
        "stepfun/step-3.7-flash",
        "ZHIPU/GLM-5.3-Flash",
        "hy4-flash",
    ]
    assert [item.api_key_env for item in pool.model.endpoints()] == [
        "ALIYUN_MAAS_API_KEY",
        "ALIYUN_MAAS_API_KEY",
        "ALIYUN_MAAS_API_KEY",
        "TENCENT_MAAS_API_KEY",
    ]
    assert pool.model.max_tokens == 128000
    assert pool.model.timeout == 1200
    assert all(not item.supports_logprobs for item in pool.model.endpoints())
    assert all(item.api_key is None for item in pool.model.endpoints())
    private_pool = root / "configs/models/heterogeneous_pool.yaml"
    if private_pool.is_file():
        local = load_experiment(
            root / "configs/base.yaml",
            root / "configs/methods/diverge_topo.yaml",
            private_pool,
            root / "configs/datasets/logiqa2.yaml",
        )
        assert [item.model for item in local.model.endpoints()] == [
            item.model for item in pool.model.endpoints()
        ]
        assert all(item.api_key for item in local.model.endpoints())
    matrix = load_matrix(root / "configs/matrix.yaml")
    assert "diverge_topo" in Path(matrix.methods[-1]).name or any(
        "diverge_topo" in item for item in matrix.methods
    )
    samples = load_dataset(experiment.dataset)
    assert samples and samples[0].gold_answer


def test_hosted_flash_models_use_128k_and_keep_keys_out_of_dumps():
    root = project_root()
    expected = {
        "qwen37_flash.yaml": ("qwen3.7-flash", "llm-p2o88you2a8fbq3e.cn-beijing.maas.aliyuncs.com"),
        "step37_flash.yaml": ("stepfun/step-3.7-flash", "llm-p2o88you2a8fbq3e.cn-beijing.maas.aliyuncs.com"),
        "glm53_flash.yaml": ("ZHIPU/GLM-5.3-Flash", "llm-p2o88you2a8fbq3e.cn-beijing.maas.aliyuncs.com"),
        "hy4_flash.yaml": ("hy4-flash", "tokenhub.tencentmaas.com"),
    }
    for filename, (model_name, host) in expected.items():
        experiment = load_experiment(
            root / "configs/base.yaml",
            root / "configs/methods/cot_single.yaml",
            root / "configs/models" / filename,
            root / "configs/datasets/math500.yaml",
        )
        endpoint = experiment.model.endpoints()[0]
        assert endpoint.model == model_name
        assert host in (endpoint.base_url or "")
        assert experiment.model.max_tokens == 128000
        assert experiment.model.timeout == 1200
        assert endpoint.api_key
        assert "api_key" not in endpoint.model_dump()


def test_choice_dataset_loads():
    from diverge_topo.config import DatasetConfig

    samples = load_dataset(
        DatasetConfig(name="logiqa2", path="data/samples/logiqa2.jsonl", matcher="choice")
    )
    assert {sample.gold_answer for sample in samples} <= {"A", "B", "C", "D"}


@pytest.mark.asyncio
async def test_evaluator_resumes_without_new_calls(tmp_path):
    from diverge_topo.llm.mock import MockLLMClient
    from diverge_topo.runner.rollout_cache import SharedRolloutCache
    from diverge_topo.runtime import build_evaluator

    calls = {"n": 0}

    def handler(messages, role, agent_id):
        del messages, role, agent_id
        calls["n"] += 1
        return "[Step 1] one plus one\n\\boxed{2}"

    root = project_root()
    config = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/cot_single.yaml",
        root / "configs/models/gpt41_mini.yaml",
        root / "configs/datasets/math500.yaml",
    )
    llm = MockLLMClient(handler)

    def evaluator():
        return build_evaluator(
            config,
            llm=llm,
            limit=2,
            resume=True,
            quiet=True,
            log_dir=str(tmp_path),
            rollout_cache=SharedRolloutCache(tmp_path / "rollouts", enabled=False),
        )

    first_eval = evaluator()
    first = await first_eval.run()
    assert first_eval.protocol.num_agents == 1
    assert len(first.episodes) == 2
    assert calls["n"] == 2
    second = await evaluator().run()
    assert calls["n"] == 2
    assert [row["problem_id"] for row in second.episodes] == [
        row["problem_id"] for row in first.episodes
    ]
