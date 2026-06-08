"""Factory for building agents from the project config.

Centralizes how API credentials (key, base URL, model name) flow from
`config/config.yaml` into the ReActAgent, so that scripts don't each have
to re-implement credential wiring.
"""

import os
from pathlib import Path
from typing import Optional

import yaml

from .react_agent import ReActAgent

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"

# Map backbone prefix -> provider key in config.yaml `agent.providers`
PROVIDER_PREFIXES = {
    "mimo-": "mimo",
    "deepseek-": "deepseek",
    "gpt-": "openai",
    "claude-": "anthropic",
}


def load_config(config_path: Optional[str] = None) -> dict:
    """Load the YAML config file."""
    path = Path(config_path) if config_path else CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_provider(backbone: str) -> Optional[str]:
    """Infer provider name from backbone prefix."""
    for prefix, provider in PROVIDER_PREFIXES.items():
        if backbone.startswith(prefix):
            return provider
    return None


def _resolve_api_credentials(agent_cfg: dict, backbone: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolve api_key, api_base, and api_model_name for a backbone.

    Priority:
        1. Environment variables (OPENAI_API_KEY / OPENAI_API_BASE)
        2. config `agent.providers.<provider>`
        3. Legacy flat fields `agent.api_key` / `agent.api_base`
    """
    api_key = os.environ.get("OPENAI_API_KEY") or None
    api_base = os.environ.get("OPENAI_API_BASE") or None

    provider = _resolve_provider(backbone)
    providers = agent_cfg.get("providers") or {}

    if provider and provider in providers:
        provider_cfg = providers[provider]
        api_key = api_key or provider_cfg.get("api_key")
        api_base = api_base or provider_cfg.get("api_base")

    # Legacy flat config fallback
    api_key = api_key or agent_cfg.get("api_key")
    api_base = api_base or agent_cfg.get("api_base")

    configured_model = agent_cfg.get("api_model_name") or None
    config_backbone = agent_cfg.get("backbone")

    if configured_model:
        api_model_name = configured_model
    elif backbone == config_backbone:
        api_model_name = config_backbone
    else:
        # Explicit --backbone override: use backbone as API model name
        api_model_name = backbone

    return api_key, api_base, api_model_name


def build_agent(
    backbone: Optional[str] = None,
    config_path: Optional[str] = None,
    model_path: Optional[str] = None,
) -> ReActAgent:
    """Build a ReActAgent using credentials from config.yaml.

    Args:
        backbone: Override the backbone from config (e.g. "mimo-v2-flash",
            "deepseek-v4-flash", "qwen2.5-7b-instruct"). If None, uses config value.
        config_path: Optional path to a config file.
        model_path: Override the local model path from config.

    Returns:
        A configured ReActAgent.
    """
    cfg = load_config(config_path)
    agent_cfg = cfg.get("agent", {})

    backbone = backbone or agent_cfg.get("backbone", "gpt-4o-mini")
    api_key, api_base, api_model_name = _resolve_api_credentials(agent_cfg, backbone)

    return ReActAgent(
        backbone=backbone,
        model_path=model_path or agent_cfg.get("model_path"),
        api_key=api_key,
        api_base=api_base,
        api_model_name=api_model_name,
        max_context_length=agent_cfg.get("max_context_length", 4096),
        max_new_tokens=agent_cfg.get("max_new_tokens", 2048),
        quantize_4bit=agent_cfg.get("quantize_4bit", True),
        api_retry_max=agent_cfg.get("api_retry_max", 6),
        api_retry_base_delay=agent_cfg.get("api_retry_base_delay", 2.0),
        api_min_interval=agent_cfg.get("api_min_interval", 0.5),
    )
