from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import uuid

from app.ai_providers import (
    CLOUD_PROVIDER_ID,
    PROVIDERS,
    cloud_job_key,
    normalize_provider_id,
    resolve_provider,
    validate_provider_label,
)

_SERVICE_NAME = "manga-translator"
_GEMINI_ACCOUNT = "gemini-api-key"
_DEEPSEEK_ACCOUNT = "deepseek-api-key"
_PROVIDER_CONFIG_INDEX_ACCOUNT = "ai-provider-config-index"
_MAX_CUSTOM_PROVIDERS = 100
_STORE_LOCK = threading.RLock()


def _provider_account(provider_id: str) -> str:
    return f"ai-provider-{normalize_provider_id(provider_id)}-api-key"


def _provider_config_account(provider_id: str) -> str:
    return f"ai-provider-{normalize_provider_id(provider_id)}-config"


def _provider_meta(
    provider_id: str, provider_label: str | None = None
) -> tuple[str, tuple[str, ...], str]:
    normalized = normalize_provider_id(provider_id)
    provider = PROVIDERS.get(normalized)
    if provider is not None:
        return provider.id, provider.env_names, provider.label
    return normalized, (), validate_provider_label(provider_label, default=normalized)


def _validate_secret_value(value: str, provider: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError(f"{provider} API key is required")
    if len(cleaned) > 65536:
        raise ValueError(f"{provider} API key is unexpectedly long")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{provider} API key contains invalid control characters")
    return cleaned


class SecretStoreUnavailable(RuntimeError):
    pass


class _GuardedKeyring:
    def __init__(self, keyring, error):
        self._keyring, self._error = keyring, error

    def __getattr__(self, name):
        attr = getattr(self._keyring, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            try:
                return attr(*args, **kwargs)
            except (KeyboardInterrupt, SystemExit, GeneratorExit):
                raise
            except self._error:
                raise
            except BaseException as exc:
                raise self._error(
                    f"secure storage backend failed ({type(exc).__name__})"
                ) from exc

        return call


def _secrets_file() -> Path:
    return (
        Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "manga-translator"
        / "secrets.json"
    )


class _FileKeyring:
    def __init__(self, error):
        self._error = error

    def _read(self) -> dict[str, str]:
        path = _secrets_file()
        try:
            if not path.is_file():
                return {}
            if path.is_symlink():
                raise self._error("local secrets file cannot be a symlink")
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except self._error:
            raise
        except (OSError, ValueError) as exc:
            raise self._error(f"cannot read local secrets file ({type(exc).__name__})") from exc
        if not isinstance(loaded, dict):
            raise self._error("local secrets file is corrupted")
        return loaded

    def _write(self, data: dict) -> None:
        path = _secrets_file()
        temp: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if os.name != "nt":
                try:
                    os.chmod(path.parent, 0o700)
                except OSError:
                    pass
            temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(temp, flags, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            if os.name != "nt":
                try:
                    os.chmod(temp, 0o600)
                except OSError:
                    pass
            os.replace(temp, path)
            temp = None
        except OSError as exc:
            raise self._error(f"cannot write local secrets file ({type(exc).__name__})") from exc
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def get_password(self, service: str, account: str) -> str | None:
        with _STORE_LOCK:
            val = self._read().get(f"{service}/{account}")
            return val if isinstance(val, str) else None

    def set_password(self, service: str, account: str, value: str) -> None:
        with _STORE_LOCK:
            data = self._read()
            data[f"{service}/{account}"] = value
            self._write(data)

    def delete_password(self, service: str, account: str) -> None:
        with _STORE_LOCK:
            data = self._read()
            if data.pop(f"{service}/{account}", None) is None:
                raise self._error("password not found")
            self._write(data)


_os_store_works: bool | None = None


def _os_store_usable(keyring) -> bool:
    global _os_store_works
    with _STORE_LOCK:
        if _os_store_works is None:
            try:
                from keyring.backends import fail  # type: ignore

                unusable: tuple[type, ...] = (fail.Keyring,)
                try:
                    from keyring.backends import null  # type: ignore

                    unusable = (fail.Keyring, null.Keyring)
                except ImportError:
                    pass
                _os_store_works = not isinstance(keyring.get_keyring(), unusable)
            except (KeyboardInterrupt, SystemExit, GeneratorExit):
                raise
            except BaseException:
                _os_store_works = False
        return _os_store_works


def _keyring_module():
    try:
        import keyring  # type: ignore
        from keyring.errors import KeyringError  # type: ignore
    except ImportError as exc:
        raise SecretStoreUnavailable(
            "Secure secret storage is unavailable. Install the 'keyring' dependency."
        ) from exc
    if not _os_store_usable(keyring):
        return _FileKeyring(KeyringError), KeyringError
    return _GuardedKeyring(keyring, KeyringError), KeyringError


def _store_source() -> str:
    return "os_secure_storage" if _os_store_works is not False else "local_file"


def store_source() -> str:
    """Where provider keys actually persist: OS keyring or plaintext file fallback."""
    return _store_source()


def _get_api_key(account: str, env_names: tuple[str, ...], provider: str) -> str | None:
    for env_name in env_names:
        env_value = os.getenv(env_name)
        if env_value and env_value.strip():
            return env_value.strip()

    keyring, KeyringError = _keyring_module()
    try:
        value = keyring.get_password(_SERVICE_NAME, account)
    except KeyringError as exc:
        raise SecretStoreUnavailable(
            f"Cannot read {provider} API key from OS secure storage: {exc}"
        ) from exc
    return value.strip() if value and value.strip() else None


def _set_api_key(account: str, value: str, provider: str) -> None:
    cleaned = _validate_secret_value(value, provider)
    keyring, KeyringError = _keyring_module()
    try:
        keyring.set_password(_SERVICE_NAME, account, cleaned)
    except KeyringError as exc:
        raise SecretStoreUnavailable(
            f"Cannot save {provider} API key to OS secure storage: {exc}"
        ) from exc


def _delete_api_key(account: str, provider: str) -> None:
    keyring, KeyringError = _keyring_module()
    try:
        keyring.delete_password(_SERVICE_NAME, account)
    except KeyringError as exc:
        detail = str(exc).lower()
        if "not found" not in detail and "no password" not in detail:
            raise SecretStoreUnavailable(
                f"Cannot delete {provider} API key from OS secure storage: {exc}"
            ) from exc


def _key_status(
    account: str,
    env_names: tuple[str, ...],
    provider: str,
) -> dict:
    for env_name in env_names:
        env_value = os.getenv(env_name)
        if env_value and env_value.strip():
            keys = split_keys(env_value)
            if keys:
                return {"configured": True, "source": "environment", "count": len(keys)}
    try:
        keys = split_keys(_get_api_key(account, env_names, provider))
        return {
            "configured": bool(keys),
            "source": _store_source() if keys else "none",
            "count": len(keys),
        }
    except SecretStoreUnavailable as exc:
        return {
            "configured": False,
            "source": "unavailable",
            "detail": str(exc),
        }


def get_gemini_api_key() -> str | None:
    return _get_api_key(
        _GEMINI_ACCOUNT,
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "Gemini",
    )


def gemini_key_status() -> dict:
    return _key_status(
        _GEMINI_ACCOUNT,
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "Gemini",
    )


def get_deepseek_api_key() -> str | None:
    return _get_api_key(
        _DEEPSEEK_ACCOUNT,
        ("DEEPSEEK_API_KEY",),
        "DeepSeek",
    )


def deepseek_key_status() -> dict:
    return _key_status(
        _DEEPSEEK_ACCOUNT,
        ("DEEPSEEK_API_KEY",),
        "DeepSeek",
    )


MAX_KEYS = 100
_ROTATION_CURSORS: dict[str, int] = {}
_KEY_COOLDOWNS: dict[tuple[str, str], float] = {}


def mask_api_key(value: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return f"{cleaned[:2]}…{cleaned[-2:]}" if len(cleaned) >= 4 else "••••"
    return f"{cleaned[:6]}…{cleaned[-4:]}"


def parse_key_lines(raw_text: str | None) -> list[str]:
    """Parse newline-separated API keys (e.g. 'sk-...\\nsk-...') with deduplication."""
    if not raw_text:
        return []
    keys: list[str] = []
    seen: set[str] = set()
    for line in str(raw_text).splitlines():
        token = line.strip()
        if not token or token.startswith("#") or token.startswith("//"):
            continue
        token = token.rstrip(",;").strip()
        if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
            token = token[1:-1].strip()
        if not token or token in seen:
            continue
        seen.add(token)
        keys.append(token)
    return keys


def split_keys(raw: str | None) -> list[str]:
    raw = (raw or "").strip()
    if raw.startswith("["):
        try:
            values = json.loads(raw)
        except ValueError:
            values = None
        if isinstance(values, list):
            return [v.strip() for v in values if isinstance(v, str) and v.strip()]
    return [raw] if raw else []


def _raw_provider_key(provider_id: str, provider_label: str | None) -> str | None:
    provider_id, env_names, label = _provider_meta(provider_id, provider_label)
    if provider_id == "gemini":
        return get_gemini_api_key()
    if provider_id == "deepseek":
        return get_deepseek_api_key()
    return _get_api_key(_provider_account(provider_id), env_names, label)


def get_provider_api_keys(
    provider_id: str, *, provider_label: str | None = None
) -> list[str]:
    if (provider_id or "").strip().lower() == CLOUD_PROVIDER_ID:
        key = cloud_job_key()
        return [key] if key else []
    return split_keys(_raw_provider_key(provider_id, provider_label))


def get_provider_key_hints(
    provider_id: str, *, provider_label: str | None = None
) -> list[str]:
    return [mask_api_key(k) for k in get_provider_api_keys(provider_id, provider_label=provider_label)]


def mark_provider_key_rate_limited(
    provider_id: str,
    api_key: str,
    *,
    cooldown_seconds: float = 60.0,
) -> None:
    import time

    normalized = normalize_provider_id(provider_id)
    key = (api_key or "").strip()
    if not key or cooldown_seconds <= 0:
        return
    with _STORE_LOCK:
        _KEY_COOLDOWNS[(normalized, key)] = time.monotonic() + float(cooldown_seconds)


def get_provider_api_key(
    provider_id: str,
    *,
    provider_label: str | None = None,
    rotate: bool = True,
) -> str | None:
    keys = get_provider_api_keys(provider_id, provider_label=provider_label)
    if not keys:
        return None
    if len(keys) == 1 or not rotate:
        return keys[0]
    import time

    normalized = (provider_id or "").strip().lower()
    now = time.monotonic()
    with _STORE_LOCK:
        cursor = _ROTATION_CURSORS.get(normalized, 0) % len(keys)
        chosen_idx = cursor
        for offset in range(len(keys)):
            idx = (cursor + offset) % len(keys)
            until = _KEY_COOLDOWNS.get((normalized, keys[idx]), 0.0)
            if until <= now:
                chosen_idx = idx
                break
        _ROTATION_CURSORS[normalized] = (chosen_idx + 1) % len(keys)
        return keys[chosen_idx]


def set_provider_api_keys(
    provider_id: str,
    values: list[str],
    *,
    provider_label: str | None = None,
    append: bool = False,
) -> int:
    provider_id, _env_names, label = _provider_meta(provider_id, provider_label)
    account = {
        "gemini": _GEMINI_ACCOUNT,
        "deepseek": _DEEPSEEK_ACCOUNT,
    }.get(provider_id, _provider_account(provider_id))
    cleaned_keys: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = _validate_secret_value(raw, label)
        if cleaned.startswith("["):
            raise ValueError(f"{label} API key is invalid")
        if cleaned not in seen:
            seen.add(cleaned)
            cleaned_keys.append(cleaned)
    if not cleaned_keys:
        raise ValueError(f"{label} API key is required")
    with _STORE_LOCK:
        keys = list(cleaned_keys)
        if append:
            keyring, KeyringError = _keyring_module()
            try:
                stored = split_keys(keyring.get_password(_SERVICE_NAME, account))
            except KeyringError as exc:
                raise SecretStoreUnavailable(
                    f"Cannot read {label} API key from OS secure storage: {exc}"
                ) from exc
            keys = stored + [k for k in cleaned_keys if k not in stored]
        if len(keys) > MAX_KEYS:
            raise ValueError(f"At most {MAX_KEYS} keys per provider")
        _set_api_key(account, keys[0] if len(keys) == 1 else json.dumps(keys), label)
        _ROTATION_CURSORS[provider_id] = 0
        for k in list(_KEY_COOLDOWNS):
            if k[0] == provider_id:
                _KEY_COOLDOWNS.pop(k, None)
        return len(keys)


def set_provider_api_key(
    provider_id: str,
    value: str,
    *,
    provider_label: str | None = None,
    append: bool = False,
) -> int:
    return set_provider_api_keys(
        provider_id,
        [value],
        provider_label=provider_label,
        append=append,
    )


def delete_provider_api_key(
    provider_id: str, *, provider_label: str | None = None
) -> None:
    provider_id, _env_names, label = _provider_meta(provider_id, provider_label)
    account = {
        "gemini": _GEMINI_ACCOUNT,
        "deepseek": _DEEPSEEK_ACCOUNT,
    }.get(provider_id, _provider_account(provider_id))
    with _STORE_LOCK:
        _ROTATION_CURSORS.pop(provider_id, None)
        for k in list(_KEY_COOLDOWNS):
            if k[0] == provider_id:
                _KEY_COOLDOWNS.pop(k, None)
    _delete_api_key(account, label)


def provider_key_status(
    provider_id: str, *, provider_label: str | None = None
) -> dict:
    provider_id, env_names, label = _provider_meta(provider_id, provider_label)
    if provider_id == "gemini":
        return gemini_key_status()
    if provider_id == "deepseek":
        return deepseek_key_status()
    return _key_status(_provider_account(provider_id), env_names, label)


def _provider_configs_file() -> Path:
    return (
        Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "manga-translator"
        / "provider_configs.json"
    )


def _read_provider_configs_file() -> dict[str, dict]:
    path = _provider_configs_file()
    try:
        if not path.is_file() or path.is_symlink():
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    configs = loaded.get("providers") if isinstance(loaded.get("providers"), dict) else loaded
    result: dict[str, dict] = {}
    for key, value in configs.items():
        if isinstance(value, dict):
            try:
                provider_id = normalize_provider_id(str(key))
            except ValueError:
                continue
            result[provider_id] = {
                "id": provider_id,
                "label": str(value.get("label") or provider_id),
                "protocol": str(value.get("protocol") or "openai"),
                "api_base": str(value.get("api_base") or ""),
            }
    return result


def _write_provider_configs_file(configs: dict[str, dict]) -> None:
    path = _provider_configs_file()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"providers": configs}, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def _custom_provider_ids() -> list[str]:
    result: list[str] = [pid for pid in _read_provider_configs_file() if pid not in PROVIDERS]
    KeyringError: type[BaseException] = OSError
    try:
        keyring, KeyringError = _keyring_module()
        raw = keyring.get_password(_SERVICE_NAME, _PROVIDER_CONFIG_INDEX_ACCOUNT)
    except (SecretStoreUnavailable, KeyringError):
        return result[:_MAX_CUSTOM_PROVIDERS]
    if not raw:
        return result[:_MAX_CUSTOM_PROVIDERS]
    try:
        values = json.loads(raw)
    except (TypeError, ValueError):
        return result[:_MAX_CUSTOM_PROVIDERS]
    if not isinstance(values, list):
        return result[:_MAX_CUSTOM_PROVIDERS]
    for value in values:
        try:
            provider_id = normalize_provider_id(str(value))
        except ValueError:
            continue
        if provider_id not in PROVIDERS and provider_id not in result:
            result.append(provider_id)
    return result[:_MAX_CUSTOM_PROVIDERS]


def _set_custom_provider_ids(values: list[str]) -> None:
    normalized = []
    for value in values:
        provider_id = normalize_provider_id(value)
        if provider_id not in PROVIDERS and provider_id not in normalized:
            normalized.append(provider_id)
    KeyringError: type[BaseException] = OSError
    try:
        keyring, KeyringError = _keyring_module()
        keyring.set_password(
            _SERVICE_NAME,
            _PROVIDER_CONFIG_INDEX_ACCOUNT,
            json.dumps(normalized[:_MAX_CUSTOM_PROVIDERS], separators=(",", ":")),
        )
    except (SecretStoreUnavailable, KeyringError):
        pass


def set_provider_config(
    provider_id: str,
    *,
    label: str,
    protocol: str,
    api_base: str,
) -> None:
    normalized = normalize_provider_id(provider_id)
    if normalized in PROVIDERS:
        return
    provider = resolve_provider(
        normalized,
        label=label,
        protocol=protocol,
        api_base=api_base,
    )
    payload = json.dumps(
        {
            "id": provider.id,
            "label": provider.label,
            "protocol": provider.protocol,
            "api_base": provider.api_base,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    with _STORE_LOCK:
        configs = _read_provider_configs_file()
        if normalized not in configs and len(configs) >= _MAX_CUSTOM_PROVIDERS:
            raise ValueError(f"At most {_MAX_CUSTOM_PROVIDERS} custom AI providers")
        configs[normalized] = {
            "id": provider.id,
            "label": provider.label,
            "protocol": provider.protocol,
            "api_base": provider.api_base,
        }
        try:
            _write_provider_configs_file(configs)
        except OSError as exc:
            raise SecretStoreUnavailable(
                f"Cannot save {label} provider configuration: {exc}"
            ) from exc
        KeyringError: type[BaseException] = OSError
        try:
            keyring, KeyringError = _keyring_module()
            keyring.set_password(
                _SERVICE_NAME, _provider_config_account(normalized), payload
            )
        except (SecretStoreUnavailable, KeyringError):
            pass
        ids = _custom_provider_ids()
        if normalized not in ids:
            ids.append(normalized)
            _set_custom_provider_ids(ids)


def get_provider_config(provider_id: str) -> dict | None:
    normalized = normalize_provider_id(provider_id)
    if normalized in PROVIDERS:
        provider = PROVIDERS[normalized]
        return {
            "id": provider.id,
            "label": provider.label,
            "protocol": provider.protocol,
            "api_base": provider.api_base,
        }
    stored = _read_provider_configs_file().get(normalized)
    if stored is not None:
        return stored
    keyring, KeyringError = _keyring_module()
    try:
        raw = keyring.get_password(_SERVICE_NAME, _provider_config_account(normalized))
    except KeyringError as exc:
        raise SecretStoreUnavailable(
            f"Cannot read provider configuration from OS secure storage: {exc}"
        ) from exc
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise SecretStoreUnavailable("Stored AI provider configuration is invalid") from exc
    return payload if isinstance(payload, dict) else None


def list_provider_configs() -> list[dict]:
    result: list[dict] = []
    seen_endpoints: set[tuple[str, str]] = set()
    for provider_id in _custom_provider_ids():
        config = get_provider_config(provider_id)
        if isinstance(config, dict):
            key = (
                str(config.get("api_base") or "").rstrip("/").lower(),
                str(config.get("label") or "").strip().lower(),
            )
            if key[0] and key in seen_endpoints:
                continue
            if key[0]:
                seen_endpoints.add(key)
            result.append(config)
    return result


def _provider_endpoint(base) -> tuple[str, int | None] | None:
    from urllib.parse import urlparse
    try:
        parsed = urlparse(str(base or ""))
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return None
    if not host:
        return None
    if port is None:
        port = {"http": 80, "https": 443}.get((parsed.scheme or "").lower())
    return host, port


def configured_provider_endpoints() -> set[tuple[str, int | None]]:
    endpoints: set[tuple[str, int | None]] = set()
    for provider in PROVIDERS.values():
        endpoint = _provider_endpoint(provider.api_base)
        if endpoint:
            endpoints.add(endpoint)
    try:
        configs = list_provider_configs()
    except SecretStoreUnavailable:
        configs = list(_read_provider_configs_file().values())
    for config in configs:
        endpoint = _provider_endpoint(config.get("api_base"))
        if endpoint:
            endpoints.add(endpoint)
    return endpoints


def configured_provider_hosts() -> set[str]:
    return {host for host, _ in configured_provider_endpoints()}


def delete_provider_config(provider_id: str) -> None:
    normalized = normalize_provider_id(provider_id)
    if normalized in PROVIDERS:
        return
    with _STORE_LOCK:
        configs = _read_provider_configs_file()
        if configs.pop(normalized, None) is not None:
            try:
                _write_provider_configs_file(configs)
            except OSError as exc:
                raise SecretStoreUnavailable(
                    f"Cannot delete AI provider configuration: {exc}"
                ) from exc
        keyring, KeyringError = _keyring_module()
        try:
            keyring.delete_password(
                _SERVICE_NAME, _provider_config_account(normalized)
            )
        except KeyringError as exc:
            detail = str(exc).lower()
            if "not found" not in detail and "no password" not in detail:
                raise SecretStoreUnavailable(
                    f"Cannot delete AI provider configuration: {exc}"
                ) from exc
        ids = [pid for pid in _custom_provider_ids() if pid != normalized]
        _set_custom_provider_ids(ids)


_CLOUD_ACCOUNT = "manga-cloud-account-token"
_CLOUD_ENV = ("MANGA_CLOUD_TOKEN",)


def get_cloud_token() -> str | None:
    return _get_api_key(_CLOUD_ACCOUNT, _CLOUD_ENV, "Manga Cloud")


def set_cloud_token(value: str) -> None:
    _set_api_key(_CLOUD_ACCOUNT, value, "Manga Cloud")


def delete_cloud_token() -> None:
    _delete_api_key(_CLOUD_ACCOUNT, "Manga Cloud")
