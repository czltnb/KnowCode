"""模型注册表。

内置 Claude 的几个型号；其余厂商用 `provider/model-id` 指定，只要它提供 OpenAI 兼容接口。
自定义厂商写在 ~/.knowcode/config.json 的 providers 里。
"""

from __future__ import annotations

from dataclasses import replace

from knowcode.providers.base import Model, Provider, ProviderError

DEFAULT_MODEL = "anthropic/claude-opus-5-6"


def _claude(id: str, price: tuple[float, float, float, float], fallbacks: bool = True) -> Model:
    return Model(
        "anthropic", id, 1_000_000, 128_000, price, reasoning=True,
        api_key_env="ANTHROPIC_API_KEY", options={"fallbacks": fallbacks},
    )  # fmt: skip


MODELS = {
    m.name: m
    for m in (
        _claude("claude-opus-5-6", (4, 20, 0.20, 5)),
        _claude("claude-sonnet-5-6", (2, 10, 0.10, 2.5)),
        _claude("claude-fable-5-2", (8, 40, 0.20, 10)),
        # Haiku 5.5 超过 100K 的提示词按更高档计价，这里只登记低档价，因此长会话的费用会偏低。
        _claude("claude-haiku-5-5", (0.10, 0.50, 0.01, 0.125), fallbacks=False),
        Model("faux", "demo", 200_000, 8_000, (0, 0, 0, 0)),
    )
}

# OpenAI 兼容端点。模型 id 由用户给出，避免在代码里写死很快过期的型号。
PRESETS: dict[str, dict] = {
    "openai": {"base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY",
               "options": {"max_tokens_field": "max_completion_tokens"}},
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY",
                 "options": {"echo_reasoning": True}},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "api_key_env": "DASHSCOPE_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1"},
}  # fmt: skip


def resolve_model(name: str, custom: dict[str, dict] | None = None) -> Model:
    """`claude-opus-5-6`、`anthropic/claude-opus-5-6`、`deepseek/<任意 id>` 都可以。"""
    custom = custom or {}
    if "/" not in name:
        matches = [m for m in MODELS.values() if m.id == name]
        if not matches:
            raise ProviderError(f"Unknown model {name!r}. Use provider/model-id, e.g. deepseek/<model-id>.")
        return matches[0]
    provider, model_id = name.split("/", 1)
    if not model_id:
        raise ProviderError("Model id is empty")
    if name in MODELS and provider not in custom:
        return MODELS[name]
    if provider == "anthropic":
        # 未登记的 Claude 型号：按同样的接口调用，但不猜价格，也不启用回退。
        return replace(MODELS[DEFAULT_MODEL], id=model_id, price=None, options={"fallbacks": False})
    spec = {**PRESETS.get(provider, {}), **custom.get(provider, {})}
    if not spec.get("base_url"):
        known = ", ".join(sorted({"anthropic", "faux", *PRESETS, *custom}))
        raise ProviderError(f"Unknown provider {provider!r}. Known: {known}. Add others under 'providers' in config.json.")
    allowed = {"base_url", "api_key_env", "options", "context_window", "max_output"}
    if unknown := set(spec) - allowed:
        raise ProviderError(f"Provider {provider!r}: unknown keys {sorted(unknown)}")
    return Model(provider=provider, id=model_id, **spec)


def create_provider(model: Model) -> Provider:
    if model.provider == "anthropic":
        from knowcode.providers.claude import ClaudeProvider

        return ClaudeProvider()
    if model.provider == "faux":
        from knowcode.providers.faux import FauxProvider

        return FauxProvider.demo()
    from knowcode.providers.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(model)
