"""对话补全默认带上低思考强度。"""

from diverge_topo.config import ModelConfig, ModelEndpoint, load_experiment
from diverge_topo.llm.openai_compat import chat_params
from diverge_topo.paths import project_root


def test_chat_params_default_to_low_effort():
    endpoint = ModelEndpoint(name="qwen", model="qwen3.7-plus")
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_omit_effort_when_unset():
    endpoint = ModelEndpoint(name="gpt", model="gpt-4.1-mini", reasoning_effort=None)
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
    )
    assert "reasoning_effort" not in params


def test_model_configs_set_low_effort_except_gpt41_mini():
    root = project_root()
    base = root / "configs/base.yaml"
    method = root / "configs/methods/diverge_topo.yaml"
    dataset = root / "configs/datasets/math500.yaml"
    qwen = load_experiment(base, method, root / "configs/models/qwen3_open.yaml", dataset)
    assert qwen.model.endpoints()[0].reasoning_effort == "low"
    gpt = load_experiment(base, method, root / "configs/models/gpt41_mini.yaml", dataset)
    assert gpt.model.endpoints()[0].reasoning_effort is None
    pool = load_experiment(base, method, root / "configs/models/heterogeneous_pool.example.yaml", dataset)
    efforts = [item.reasoning_effort for item in pool.model.endpoints()]
    assert efforts == ["low", "low", "low", "low"]
    assert ModelConfig(name="plain", model="deepseek-v4-pro").reasoning_effort == "low"
