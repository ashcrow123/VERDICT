"""对话补全默认带上低思考强度，并支持按次覆盖。"""

from diverge_topo.config import CacheConfig, ModelConfig, ModelEndpoint, load_experiment
from diverge_topo.domain.models import CallRole
from diverge_topo.llm.middlewares import DiskCacheClient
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


def test_chat_params_override_endpoint_effort():
    endpoint = ModelEndpoint(name="qwen", model="qwen3.7-plus", reasoning_effort="low")
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="none",
    )
    assert params["reasoning_effort"] == "none"


def test_chat_params_minimax_none_falls_back_to_low():
    endpoint = ModelEndpoint(
        name="minimax31_flash",
        model="MiniMax/MiniMax-M3.1-Flash",
        reasoning_effort="low",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="none",
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_minimax_endpoint_none_falls_back_to_low():
    endpoint = ModelEndpoint(
        name="minimax",
        model="MiniMax-M3.1-Flash",
        reasoning_effort="none",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_minimax_keeps_explicit_low():
    endpoint = ModelEndpoint(
        name="minimax31_flash",
        model="minimax/minimax-m3.1-flash",
        reasoning_effort="low",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="low",
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_glm_none_falls_back_to_low():
    endpoint = ModelEndpoint(
        name="glm53_flash",
        model="ZHIPU/GLM-5.3-Flash",
        reasoning_effort="low",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="none",
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_glm_endpoint_none_falls_back_to_low():
    endpoint = ModelEndpoint(
        name="glm",
        model="glm-5.3-flash",
        reasoning_effort="none",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_glm_keeps_explicit_low():
    endpoint = ModelEndpoint(
        name="glm53_flash",
        model="zhipu/glm-5.3-flash",
        reasoning_effort="low",
    )
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="low",
    )
    assert params["reasoning_effort"] == "low"


def test_chat_params_ignore_override_when_endpoint_effort_is_unset():
    endpoint = ModelEndpoint(name="gpt", model="gpt-4.1-mini", reasoning_effort=None)
    params = chat_params(
        endpoint,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32,
        logprobs=False,
        reasoning_effort="none",
    )
    assert "reasoning_effort" not in params


def test_disk_cache_key_uses_effective_reasoning_effort():
    messages = [{"role": "user", "content": "hi"}]
    cache_config = CacheConfig(enabled=False)
    supported = DiskCacheClient(
        None,
        cache_config,
        model="qwen3.7-plus",
        reasoning_effort="low",
    )
    default_key = supported._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
    )
    overridden_key = supported._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="none",
    )
    assert default_key != overridden_key

    unsupported = DiskCacheClient(
        None,
        cache_config,
        model="gpt-4.1-mini",
        reasoning_effort=None,
    )
    unsupported_default_key = unsupported._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
    )
    unsupported_override_key = unsupported._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="none",
    )
    assert unsupported_default_key == unsupported_override_key

    minimax = DiskCacheClient(
        None,
        cache_config,
        model="MiniMax/MiniMax-M3.1-Flash",
        reasoning_effort="low",
    )
    minimax_low_key = minimax._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="low",
    )
    minimax_none_key = minimax._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="none",
    )
    assert minimax_none_key == minimax_low_key

    glm = DiskCacheClient(
        None,
        cache_config,
        model="ZHIPU/GLM-5.3-Flash",
        reasoning_effort="low",
    )
    glm_low_key = glm._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="low",
    )
    glm_none_key = glm._key(
        messages,
        0.0,
        32,
        False,
        CallRole.ANONYMOUS_JUDGE,
        reasoning_effort="none",
    )
    assert glm_none_key == glm_low_key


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


def test_diverge_topo_method_config_reasoning_and_token_budgets():
    root = project_root()
    exp = load_experiment(
        root / "configs/base.yaml",
        root / "configs/methods/diverge_topo.yaml",
        root / "configs/models/qwen3_open.yaml",
        root / "configs/datasets/math500.yaml",
    )
    assert exp.method.max_rounds == 4
    assert exp.method.divergence.locator_max_chars == 10000
    assert exp.method.control_reasoning_effort == "none"
    assert exp.method.control_max_tokens == 4096
    assert exp.method.judge_reasoning_effort == "low"
    assert exp.method.judge_max_tokens == 32768
    assert exp.method.judge_thinking_budget is None
    assert exp.method.max_tie_challenges == 2
    assert exp.method.challenge_chain_steps == 5


def test_chat_params_thinking_budget_and_disk_cache_isolation(tmp_path):
    qwen = ModelEndpoint(name="qwen", model="qwen3.7-flash", reasoning_effort="low")
    params_budget = chat_params(
        qwen,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=32768,
        logprobs=False,
        reasoning_effort="low",
        thinking_budget=4096,
    )
    assert params_budget["reasoning_effort"] == "low"
    assert params_budget["extra_body"] == {"thinking_budget": 4096}

    params_none = chat_params(
        qwen,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=4096,
        logprobs=False,
        reasoning_effort="none",
        thinking_budget=4096,
    )
    assert params_none["reasoning_effort"] == "none"
    assert "extra_body" not in params_none

    gpt = ModelEndpoint(name="gpt", model="gpt-4.1-mini", reasoning_effort=None)
    params_gpt = chat_params(
        gpt,
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=4096,
        logprobs=False,
        reasoning_effort="low",
        thinking_budget=4096,
    )
    assert "extra_body" not in params_gpt

    cache_cfg = CacheConfig(enabled=True, directory=str(tmp_path))
    cache = DiskCacheClient(None, cache_cfg, model="qwen3.7-flash", reasoning_effort="low")
    msgs = [{"role": "user", "content": "check"}]
    key_unbudgeted = cache._key(msgs, 0.0, 32768, False, CallRole.ANONYMOUS_JUDGE, reasoning_effort="low")
    key_budgeted = cache._key(
        msgs, 0.0, 32768, False, CallRole.ANONYMOUS_JUDGE, reasoning_effort="low", thinking_budget=4096
    )
    key_none_plain = cache._key(msgs, 0.0, 4096, False, CallRole.DIVERGENCE_LOCATE, reasoning_effort="none")
    key_none_budget = cache._key(
        msgs, 0.0, 4096, False, CallRole.DIVERGENCE_LOCATE, reasoning_effort="none", thinking_budget=4096
    )
    assert key_unbudgeted != key_budgeted
    assert key_none_plain == key_none_budget
