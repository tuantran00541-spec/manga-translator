from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse


AIProtocol = Literal["gemini", "openai"]
AIRequestProfile = Literal["gemini", "standard", "deepseek"]
AIImageTransport = Literal["inline_base64", "data_url"]

_PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ALLOWED_PROTOCOLS = frozenset({"openai", "gemini"})


_VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high"})
_REASONING_MODEL_RE = re.compile(
    r"(?:^|/)(?:deepseek-(?:v4|r1)|qwen-?[34]|gpt-[56]|o[134](?:[-.]|$)|gemini-(?:2\.5|3)|gemma-4|agnes-|kimi-k\d|muse-ember\b)",
    re.I,
)
_QWEN3_MODEL_RE = re.compile(r"(?:^|/)(?:qwen-?[34](?:\b|[-.])|muse-ember\b)", re.I)
_AUX_MINIMAL_STAGES = frozenset({"scan", "review", "setting", "discover", "l2_grounding"})
_QWEN3_DEFAULT_REASONING_MAX_TOKENS = 256
_QWEN3_AUX_REASONING_MAX_TOKENS = 128
_COST_TRACKING_PROVIDERS = frozenset({"deepseek", "minirouter", "openrouter"})
_COST_TRACKING_HOSTS = frozenset({"api.minirouter.sh", "openrouter.ai", "api.deepseek.com"})
# Gateways whose published error contract states that specific pre-dispatch
# fault codes ran no upstream inference and are not charged. Keyed by host so
# a custom provider pointing at the gateway inherits the contract from its
# configured api_base, not from its id string.
_FAULT_CONTRACT_BY_HOST = {"api.minirouter.sh": "minirouter"}


def fault_contract_for_host(host: str) -> str:
    return _FAULT_CONTRACT_BY_HOST.get((host or "").lower(), "")


def is_deepseek_v41_model(model: str | None) -> bool:
    return "deepseek-v4.1" in str(model or "").strip().lower()


def is_reasoning_model(model: str | None) -> bool:
    name = str(model or "").strip().lower()
    if not name:
        return False
    return is_deepseek_v41_model(name) or bool(_REASONING_MODEL_RE.search(name))


def default_reasoning_effort(model: str | None = None, *, stage: str | None = None) -> str | None:
    """Bound reasoning tokens on reasoning-capable models without collapsing quality.

    Benchmark probes showed unbounded default reasoning burns 75-93% of output
    tokens, while 'none' degrades terminology on fast models. Classification
    stages default to 'minimal'; translation stages default to 'low'.
    Operators can override via MANGA_TRANSLATION_REASONING_EFFORT.
    """
    override = os.getenv("MANGA_TRANSLATION_REASONING_EFFORT", "").strip().lower()
    if override in _VALID_REASONING_EFFORTS:
        return override
    if is_reasoning_model(model):
        if str(stage or "").strip().lower() in _AUX_MINIMAL_STAGES:
            return "minimal"
        return "low"
    return None


def reasoning_payload_fields(
    model: str | None,
    *,
    stage: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_max_tokens: int | None = None,
    provider_id: str | None = None,
) -> dict:
    """Build provider-agnostic reasoning control fields for OpenAI-compatible payloads.

    Live gateway tests showed Qwen3 models expand reasoning_effort='low'/'minimal'
    to 1024+ reasoning tokens, whereas reasoning.max_tokens=256 caps thinking
    precisely without causing language leaks seen at 'none'.

    FPT (token-api.fpt.ai) rejects the nested ``reasoning`` object with
    HTTP 400 (verified live 2026-12-26 with Qwen4-35B-A3B vision), while
    plain ``reasoning_effort`` is accepted, so FPT always gets the flat field.
    """
    explicit_effort = str(reasoning_effort or "").strip().lower()
    if str(provider_id or "").strip().lower() == "fpt":
        # FPT accepts only reasoning_effort low/high (verified live
        # 2026-12-26: none/minimal/medium -> HTTP 400, low/high -> OK).
        effort = "high" if explicit_effort in {"high", "xhigh"} else "low"
        return {"reasoning_effort": effort}
    if reasoning_max_tokens and int(reasoning_max_tokens) > 0:
        effort = explicit_effort if explicit_effort in _VALID_REASONING_EFFORTS else "high"
        return {"reasoning_effort": effort, "reasoning": {"max_tokens": int(reasoning_max_tokens)}}
    env_effort = os.getenv("MANGA_TRANSLATION_REASONING_EFFORT", "").strip().lower()
    cap_raw = os.getenv("MANGA_TRANSLATION_REASONING_MAX_TOKENS", "").strip()
    explicit_cap = 0
    if cap_raw and is_reasoning_model(model):
        try:
            explicit_cap = max(0, int(cap_raw))
        except ValueError:
            explicit_cap = 0

    if explicit_effort in _VALID_REASONING_EFFORTS:
        fields: dict = {"reasoning_effort": explicit_effort}
        if explicit_cap > 0:
            fields["reasoning"] = {"max_tokens": explicit_cap}
        elif explicit_effort in {"minimal", "low"} and _QWEN3_MODEL_RE.search(str(model or "").strip()):
            st = str(stage or "").strip().lower()
            cap = _QWEN3_AUX_REASONING_MAX_TOKENS if (explicit_effort == "minimal" or st in _AUX_MINIMAL_STAGES) else _QWEN3_DEFAULT_REASONING_MAX_TOKENS
            return {"reasoning": {"max_tokens": cap}}
        return fields

    if env_effort in _VALID_REASONING_EFFORTS:
        fields = {"reasoning_effort": env_effort}
        if explicit_cap > 0:
            fields["reasoning"] = {"max_tokens": explicit_cap}
        return fields

    if explicit_cap > 0:
        return {"reasoning": {"max_tokens": explicit_cap}}

    name = str(model or "").strip()
    if _QWEN3_MODEL_RE.search(name):
        is_aux = str(stage or "").strip().lower() in _AUX_MINIMAL_STAGES
        cap = _QWEN3_AUX_REASONING_MAX_TOKENS if is_aux else _QWEN3_DEFAULT_REASONING_MAX_TOKENS
        return {"reasoning": {"max_tokens": cap}}

    effort = default_reasoning_effort(model, stage=stage)
    return {"reasoning_effort": effort} if effort else {}


@dataclass(frozen=True)
class AIProvider:
    id: str
    label: str
    protocol: AIProtocol
    api_base: str
    default_qc_model: str
    default_translation_model: str | None
    env_names: tuple[str, ...]
    request_profile: AIRequestProfile
    image_transport: AIImageTransport
    supports_visual_qc: bool = True
    supports_translation: bool = False
    tracks_cost: bool = False
    builtin: bool = True
    # Documented gateway contract under which specific pre-dispatch fault
    # codes are free (no upstream inference ran). "" = no such contract;
    # fault classification then never treats an attempt as free.
    fault_contract: str = ""

    @property
    def chat_url(self) -> str | None:
        if self.protocol != "openai":
            return None
        return f"{self.api_base.rstrip('/')}/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self.api_base.rstrip('/')}/models"

    def chat_completion_extras(self, model: str | None = None) -> dict:
        if self.protocol != "openai":
            return {}
        if self.request_profile == "deepseek":
            if is_deepseek_v41_model(model):
                return {"reasoning_effort": "low"}
            return {"thinking": {"type": "disabled"}}
        return {}

    def public_capabilities(self) -> dict:
        return {
            "visual_qc": self.supports_visual_qc,
            "translation": self.supports_translation,
            "model_listing": True,
            "cost_tracking": self.tracks_cost,
            "image_transport": self.image_transport,
            "judge": self.supports_visual_qc,
            "vision_judge": self.supports_visual_qc,
            "text_judge": self.supports_visual_qc or self.supports_translation,
        }


PROVIDERS: dict[str, AIProvider] = {
    "fpt": AIProvider(
        id="fpt",
        label="FPT AI",
        protocol="openai",
        api_base="https://token-api.fpt.ai/v1",
        default_qc_model=os.getenv("FPT_VISUAL_QC_MODEL", "Qwen4-35B-A3B"),
        default_translation_model=os.getenv("FPT_TRANSLATION_MODEL", "Qwen4-35B-A3B"),
        env_names=("FPT_API_KEY",),
        request_profile="standard",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=False,
    ),
    "gemini": AIProvider(
        id="gemini",
        label="Google Gemini",
        protocol="gemini",
        api_base="https://generativelanguage.googleapis.com/v1beta",
        default_qc_model=os.getenv("GEMINI_VISUAL_QC_MODEL", "gemini-3.7-flash"),
        default_translation_model=None,
        env_names=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        request_profile="gemini",
        image_transport="inline_base64",
        supports_visual_qc=True,
        supports_translation=False,
        tracks_cost=False,
    ),
    "deepseek": AIProvider(
        id="deepseek",
        label="DeepSeek",
        protocol="openai",
        api_base="https://api.deepseek.com",
        default_qc_model=os.getenv("DEEPSEEK_VISUAL_QC_MODEL", "deepseek-v4-flash-vision-exp"),
        default_translation_model=os.getenv("MANGA_DEEPSEEK_TRANSLATION_MODEL", "deepseek-v4-flash"),
        env_names=("DEEPSEEK_API_KEY",),
        request_profile="deepseek",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=True,
    ),
    "openai": AIProvider(
        id="openai",
        label="OpenAI",
        protocol="openai",
        api_base="https://api.openai.com/v1",
        default_qc_model=os.getenv("OPENAI_VISUAL_QC_MODEL", "gpt-5-mini"),
        default_translation_model=os.getenv("OPENAI_TRANSLATION_MODEL", "gpt-5-mini"),
        env_names=("OPENAI_API_KEY",),
        request_profile="standard",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=False,
    ),
    "openrouter": AIProvider(
        id="openrouter",
        label="OpenRouter",
        protocol="openai",
        api_base="https://openrouter.ai/api/v1",
        default_qc_model=os.getenv("OPENROUTER_VISUAL_QC_MODEL", "google/gemini-2.5-flash"),
        default_translation_model=os.getenv("OPENROUTER_TRANSLATION_MODEL", "google/gemini-2.5-flash"),
        env_names=("OPENROUTER_API_KEY",),
        request_profile="standard",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=False,
    ),
}

def normalize_provider_id(value: str) -> str:
    provider_id = (value or "").strip().lower()
    if not _PROVIDER_ID_RE.fullmatch(provider_id):
        raise ValueError(
            "AI provider id must be 1-64 lowercase letters, numbers, '-' or '_'"
        )
    return provider_id


def validate_provider_label(
    value: str | None,
    *,
    default: str = "Custom AI",
) -> str:
    label = (value or default).strip()
    if not label or len(label) > 80:
        raise ValueError(
            "AI provider label must contain between 1 and 80 characters"
        )
    if any(ord(char) < 32 for char in label):
        raise ValueError("AI provider label contains invalid control characters")
    return label


def validate_protocol(value: str | None) -> str:
    protocol = (value or "").strip().lower()
    if protocol not in _ALLOWED_PROTOCOLS:
        raise ValueError("AI protocol must be 'openai' or 'gemini'")
    return protocol


KNOWN_API_BASES: dict[str, str] = {
    "api.openai.com": "/v1",
    "api.anthropic.com": "/v1",
    "generativelanguage.googleapis.com": "/v1beta/openai",
    "api.deepseek.com": "/v1",
    "openrouter.ai": "/api/v1",
    "api.groq.com": "/openai/v1",
    "api.together.xyz": "/v1",
    "api.fireworks.ai": "/inference/v1",
    "api.mistral.ai": "/v1",
    "api.x.ai": "/v1",
    "api.cerebras.ai": "/v1",
    "api.sambanova.ai": "/v1",
    "api.perplexity.ai": "",
    "api.moonshot.ai": "/v1",
    "api.moonshot.cn": "/v1",
    "api.z.ai": "/api/paas/v4",
    "open.bigmodel.cn": "/api/paas/v4",
    "dashscope.aliyuncs.com": "/compatible-mode/v1",
    "dashscope-intl.aliyuncs.com": "/compatible-mode/v1",
    "api.siliconflow.cn": "/v1",
    "api.siliconflow.com": "/v1",
    "integrate.api.nvidia.com": "/v1",
    "router.huggingface.co": "/v1",
    "models.github.ai": "/inference",
    "apihub.agnes-ai.com": "/v1",
}
_AZURE_SUFFIXES = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")
_ENDPOINT_TAILS = ("/chat/completions", "/completions", "/responses", "/embeddings", "/messages", "/models")
_VERSION_TAIL = re.compile(r"/v\d+[a-z0-9]*$")


def is_azure_host(host: str | None) -> bool:
    return bool(host) and str(host).lower().endswith(_AZURE_SUFFIXES)


def normalize_api_base(value: str | None) -> str:
    raw = (value or "").strip()
    if raw and "://" not in raw:
        raw = "https://" + raw
    try:
        parsed = urlparse(raw)
    except ValueError:
        return raw.rstrip("/")
    if not parsed.hostname:
        return raw.rstrip("/")
    host = parsed.hostname.lower()
    path = re.sub(r"/{2,}", "/", parsed.path or "").rstrip("/")
    lowered = path.lower()
    for tail in _ENDPOINT_TAILS:
        if lowered.endswith(tail):
            path, lowered = path[: -len(tail)].rstrip("/"), lowered[: -len(tail)].rstrip("/")
            break
    known = KNOWN_API_BASES.get(host)
    if known is not None and (not path or known.lower().startswith(lowered + "/")):
        path = known
    elif is_azure_host(host) and not lowered.endswith("/openai/v1"):
        path = "/openai/v1"
    scheme = (parsed.scheme or "https").lower()
    netloc = host if parsed.port in (None, 443) else f"{host}:{parsed.port}"
    return f"{scheme}://{netloc}{path}"


def api_base_candidates(api_base: str) -> list[str]:
    base = api_base.rstrip("/")
    host = (urlparse(base).hostname or "").lower()
    if host in KNOWN_API_BASES or is_azure_host(host) or _VERSION_TAIL.search(base):
        return [base]
    return [base, f"{base}/v1", f"{base}/api/v1", f"{base}/openai/v1"]


def auth_headers(provider: "AIProvider", api_key: str) -> dict:
    key = (api_key or "").strip()
    headers = {"Authorization": f"Bearer {key}"}
    if is_azure_host(urlparse(provider.api_base).hostname):
        headers["api-key"] = key
    return headers


def validate_api_base(value: str | None) -> str:
    try:
        pasted = urlparse((value or "").strip() if "://" in (value or "") else "https://" + (value or "").strip())
        if pasted.username is not None or pasted.password is not None:
            raise ValueError("Credentials are not allowed inside the AI API URL")
    except ValueError as exc:
        raise ValueError(str(exc) if "Credentials" in str(exc) else "AI API base URL is invalid") from exc
    api_base = normalize_api_base(value)
    if not api_base or len(api_base) > 2048:
        raise ValueError("AI API base URL is required")
    try:
        parsed = urlparse(api_base)
    except ValueError as exc:
        raise ValueError("AI API base URL is invalid") from exc
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("AI API base URL must be a public HTTPS URL")
    return api_base


def resolve_provider(
    provider_id: str,
    *,
    label: str | None = None,
    protocol: str | None = None,
    api_base: str | None = None,
) -> AIProvider:
    normalized = normalize_provider_id(provider_id)
    builtin = PROVIDERS.get(normalized)
    if builtin is not None:
        return builtin

    resolved_protocol = validate_protocol(protocol)
    if resolved_protocol != "openai":
        raise ValueError(
            "Custom providers must use the OpenAI-compatible protocol"
        )
    validated_base = validate_api_base(api_base)
    host = (urlparse(validated_base).hostname or "").lower()
    return AIProvider(
        id=normalized,
        label=validate_provider_label(label, default=normalized),
        protocol="openai",
        api_base=validated_base,
        default_qc_model="",
        default_translation_model="",
        env_names=(),
        request_profile="standard",
        image_transport="data_url",
        supports_visual_qc=True,
        supports_translation=True,
        tracks_cost=(normalized in _COST_TRACKING_PROVIDERS or host in _COST_TRACKING_HOSTS),
        builtin=False,
        fault_contract=_FAULT_CONTRACT_BY_HOST.get(host, ""),
    )


def validate_model_name(value: str | None, *, default: str) -> str:
    model = (value or default).strip()
    if not model or len(model) > 200:
        raise ValueError("AI model name must contain between 1 and 200 characters")
    if any(ord(char) < 32 for char in model):
        raise ValueError("AI model name contains invalid control characters")
    return model
