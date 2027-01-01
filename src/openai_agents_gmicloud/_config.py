"""Configuration, URL/header validation, and credential redaction for GMI Cloud."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import quote, urlsplit

from .exceptions import GMIConfigError

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_ROUTER_BASE_URL = "https://console.gmicloud.ai/api/v1/ie/recommendation"
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 2
MAX_ERROR_BODY_BYTES = 64 * 1024

ENV_API_KEY = "GMI_API_KEY"
ENV_ORG_ID = "GMI_ORG_ID"
ENV_BASE_URL = "GMI_BASE_URL"
ENV_ROUTER_BASE_URL = "GMI_ROUTER_BASE_URL"

_AUTH_HEADER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)([^\s,;'\"\]\)}]+)")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._\-~+/=]{4,})")
_KEY_PREFIX_RE = re.compile(r"\b((?:gmi|sk)[_-][A-Za-z0-9_\-]{6,})\b")


def validate_header_value(value: str, *, field_name: str) -> str:
    """Validate an HTTP header value strictly without echoing the raw value in errors.

    Rejects non-strings, empty strings, leading/trailing whitespace, ASCII control
    characters (including CR/LF/NUL), and any non-ASCII characters.
    """
    if not isinstance(value, str):
        raise GMIConfigError(f"{field_name} must be a string.")
    if not value:
        raise GMIConfigError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise GMIConfigError(f"{field_name} must not contain leading or trailing whitespace.")
    if not value.isascii():
        raise GMIConfigError(f"{field_name} must contain only printable ASCII characters.")
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise GMIConfigError(
                f"{field_name} must not contain control characters or line breaks."
            )
    return value


def validate_base_url(url: str, *, field_name: str) -> str:
    """Validate and normalize an HTTP(S) base URL without echoing credentials."""
    if not isinstance(url, str):
        raise GMIConfigError(f"{field_name} must be a string.")
    if not url:
        raise GMIConfigError(f"{field_name} must not be empty.")
    if url != url.strip():
        raise GMIConfigError(f"{field_name} must not contain leading or trailing whitespace.")
    if not url.isascii():
        raise GMIConfigError(f"{field_name} must contain only ASCII characters.")
    for ch in url:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or ch.isspace():
            raise GMIConfigError(
                f"{field_name} must not contain whitespace or control characters."
            )

    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise GMIConfigError(f"{field_name} must use the http or https scheme.")
    if parsed.username is not None or parsed.password is not None:
        raise GMIConfigError(f"{field_name} must not include embedded credentials.")
    if not parsed.hostname:
        raise GMIConfigError(f"{field_name} must include a valid hostname.")
    try:
        _ = parsed.port
    except ValueError:
        raise GMIConfigError(f"{field_name} contains an invalid port.") from None
    if parsed.query or parsed.fragment:
        raise GMIConfigError(
            f"{field_name} must not contain query parameters or URL fragments."
        )

    return url.rstrip("/")


def redact_credentials(text: str, secrets: Iterable[str | None] = ()) -> str:
    """Scrub known credentials and Bearer token patterns from arbitrary text."""
    if not text:
        return text

    sanitized = text
    candidates: list[str] = []
    for secret in secrets:
        if not secret:
            continue
        variants = {secret, secret.strip()}
        escaped = repr(secret)[1:-1]
        if escaped:
            variants.add(escaped)
        encoded = quote(secret, safe="")
        if encoded:
            variants.add(encoded)
        for variant in variants:
            if variant:
                candidates.append(variant)

    # Replace longest variants first so substrings do not leave partial fragments.
    for candidate in sorted(set(candidates), key=len, reverse=True):
        sanitized = sanitized.replace(candidate, "[REDACTED]")

    sanitized = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _KEY_PREFIX_RE.sub("[REDACTED]", sanitized)
    return sanitized


@dataclass(frozen=True)
class GMICloudConfig:
    """Validated runtime configuration for GMI Cloud endpoints.

    Note on timeouts: ``timeout`` defaults to 120 seconds on the client.
    GMI Router non-streaming requests allow up to a 10-minute server window, so
    raise ``timeout`` when sending large prompts to non-streaming ``/autoroute``.
    """

    api_key: str = field(repr=False)
    organization_id: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_BASE_URL
    router_base_url: str = DEFAULT_ROUTER_BASE_URL
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES

    def __post_init__(self) -> None:
        validated_key = validate_header_value(self.api_key, field_name="api_key")
        object.__setattr__(self, "api_key", validated_key)

        if self.organization_id is not None:
            validated_org = validate_header_value(
                self.organization_id, field_name="organization_id"
            )
            object.__setattr__(self, "organization_id", validated_org)

        normalized_base = validate_base_url(self.base_url, field_name="base_url")
        object.__setattr__(self, "base_url", normalized_base)

        normalized_router = validate_base_url(
            self.router_base_url, field_name="router_base_url"
        )
        object.__setattr__(self, "router_base_url", normalized_router)

        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise GMIConfigError("timeout must be a finite positive number.")
        object.__setattr__(self, "timeout", float(self.timeout))

        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise GMIConfigError("max_retries must be a non-negative integer.")
        if self.max_retries < 0:
            raise GMIConfigError("max_retries must be a non-negative integer.")

    @classmethod
    def from_env(
        cls,
        *,
        api_key: str | None = None,
        organization_id: str | None = None,
        base_url: str | None = None,
        router_base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> GMICloudConfig:
        """Build a validated config from explicit arguments with env fallbacks."""
        resolved_key = api_key if api_key is not None else os.environ.get(ENV_API_KEY)
        if resolved_key is None:
            raise GMIConfigError(
                f"Missing GMI Cloud API key. Set {ENV_API_KEY} or pass api_key explicitly."
            )

        if organization_id is not None:
            resolved_org: str | None = organization_id
        else:
            env_org = os.environ.get(ENV_ORG_ID)
            resolved_org = env_org if env_org != "" else None

        resolved_base_url = (
            base_url
            if base_url is not None
            else (os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL)
        )
        resolved_router_url = (
            router_base_url
            if router_base_url is not None
            else (os.environ.get(ENV_ROUTER_BASE_URL) or DEFAULT_ROUTER_BASE_URL)
        )

        return cls(
            api_key=resolved_key,
            organization_id=resolved_org,
            base_url=resolved_base_url,
            router_base_url=resolved_router_url,
            timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
            max_retries=DEFAULT_MAX_RETRIES if max_retries is None else max_retries,
        )

    @classmethod
    def resolve(
        cls,
        *,
        config: GMICloudConfig | None = None,
        api_key: str | None = None,
        organization_id: str | None = None,
        base_url: str | None = None,
        router_base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> GMICloudConfig:
        """Resolve an existing config with optional overrides, or build from env."""
        if config is None:
            return cls.from_env(
                api_key=api_key,
                organization_id=organization_id,
                base_url=base_url,
                router_base_url=router_base_url,
                timeout=timeout,
                max_retries=max_retries,
            )

        if any(
            v is not None
            for v in (
                api_key,
                organization_id,
                base_url,
                router_base_url,
                timeout,
                max_retries,
            )
        ):
            return cls(
                api_key=api_key if api_key is not None else config.api_key,
                organization_id=(
                    organization_id if organization_id is not None else config.organization_id
                ),
                base_url=base_url if base_url is not None else config.base_url,
                router_base_url=(
                    router_base_url if router_base_url is not None else config.router_base_url
                ),
                timeout=timeout if timeout is not None else config.timeout,
                max_retries=max_retries if max_retries is not None else config.max_retries,
            )
        return config

    @property
    def secrets(self) -> tuple[str, ...]:
        """Return sensitive header values for credential redaction."""
        if self.organization_id is not None:
            return (self.api_key, self.organization_id)
        return (self.api_key,)

    def build_headers(self, *, include_auth: bool = True) -> dict[str, str]:
        """Build HTTP request headers for direct GMI Cloud API calls."""
        headers: dict[str, str] = {}
        if include_auth:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.organization_id is not None:
            headers["X-Organization-ID"] = self.organization_id
        return headers

    def build_default_headers(self) -> dict[str, str]:
        """Build extra default headers for the OpenAI SDK client."""
        headers: dict[str, str] = {}
        if self.organization_id is not None:
            headers["X-Organization-ID"] = self.organization_id
        return headers

    def __repr__(self) -> str:
        org_repr = "'[REDACTED]'" if self.organization_id is not None else "None"
        return (
            "GMICloudConfig("
            "api_key='[REDACTED]', "
            f"organization_id={org_repr}, "
            f"base_url={self.base_url!r}, "
            f"router_base_url={self.router_base_url!r}, "
            f"timeout={self.timeout!r}, "
            f"max_retries={self.max_retries!r})"
        )

    def __str__(self) -> str:
        return repr(self)
