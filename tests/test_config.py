"""Tests for configuration, validation, and credential redaction."""

from __future__ import annotations

import math
import traceback

import pytest

from openai_agents_gmicloud import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_ROUTER_BASE_URL,
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    GMIConfigError,
    redact_credentials,
    validate_base_url,
    validate_header_value,
)


class TestValidateHeaderValue:
    def test_accepts_valid_ascii_key(self) -> None:
        assert validate_header_value("gmi_live_abc123-XYZ", field_name="api_key") == (
            "gmi_live_abc123-XYZ"
        )

    @pytest.mark.parametrize(
        "bad_value",
        [
            "",
            "   ",
            " gmi_secret_lead",
            "gmi_secret_trail ",
            "\tgmi_secret_tab",
            "gmi_secret\r\nX-Injected: 1",
            "gmi_secret\nline2",
            "gmi_secret\x00null",
            "gmi_secret\x7fdel",
            "gmi_secret_nonascii_\u00e9",
            "gmi_secret_emoji_\U0001f680",
        ],
    )
    def test_rejects_invalid_header_values_without_echoing_secret(self, bad_value: str) -> None:
        with pytest.raises(GMIConfigError) as exc_info:
            validate_header_value(bad_value, field_name="api_key")

        tb = traceback.format_exc()
        err_str = str(exc_info.value)
        err_repr = repr(exc_info.value)

        assert "api_key" in err_str
        if bad_value.strip():
            assert bad_value not in err_str
            assert bad_value not in err_repr
            assert bad_value.strip() not in err_str
            assert bad_value.strip() not in err_repr
            assert "gmi_secret" not in err_str
            assert "gmi_secret" not in err_repr
            assert "gmi_secret" not in tb

    def test_rejects_non_string(self) -> None:
        with pytest.raises(GMIConfigError):
            validate_header_value(12345, field_name="api_key")  # type: ignore[arg-type]


class TestValidateBaseUrl:
    def test_normalizes_trailing_slash(self) -> None:
        assert (
            validate_base_url("https://api.gmi-serving.com/v1/", field_name="base_url")
            == "https://api.gmi-serving.com/v1"
        )

    def test_accepts_http_loopback(self) -> None:
        assert (
            validate_base_url("http://127.0.0.1:8080/v1", field_name="base_url")
            == "http://127.0.0.1:8080/v1"
        )

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            " https://api.gmi-serving.com/v1",
            "https://api.gmi-serving.com/v1 ",
            "ftp://api.gmi-serving.com/v1",
            "file:///etc/passwd",
            "https:///missing-host",
            "https://api.gmi-serving.com/v1?key=secret",
            "https://api.gmi-serving.com/v1#frag",
            "https://api.gmi-serving.com/v1\r\nEvil: 1",
            "https://api.gmi-serving.com/v1/\u00e9",
            "https://api.gmi-serving.com:notaport/v1",
        ],
    )
    def test_rejects_invalid_urls(self, bad_url: str) -> None:
        with pytest.raises(GMIConfigError):
            validate_base_url(bad_url, field_name="base_url")

    def test_rejects_embedded_credentials_without_leaking_password(self) -> None:
        secret = "super-secret-pass-999"
        with pytest.raises(GMIConfigError) as exc_info:
            validate_base_url(
                f"https://user:{secret}@api.gmi-serving.com/v1",
                field_name="base_url",
            )
        assert secret not in str(exc_info.value)
        assert secret not in repr(exc_info.value)


class TestRedactCredentials:
    def test_scrubs_explicit_and_pattern_secrets(self) -> None:
        secret = "my-custom-key-xyz987"
        raw = (
            f"Authorization: Bearer {secret} failed; "
            f"Bearer anotherToken_12345; key=gmi_abcdef123456; sk-9876543210"
        )
        redacted = redact_credentials(raw, secrets=[secret])
        assert secret not in redacted
        assert "anotherToken_12345" not in redacted
        assert "gmi_abcdef123456" not in redacted
        assert "sk-9876543210" not in redacted
        assert "[REDACTED]" in redacted

    def test_scrubs_whitespace_and_non_ascii_secrets(self) -> None:
        ws_secret = "  spaced-key-123  "
        unicode_secret = "key_unicod\u00e9_999"
        raw = (
            f"leaked raw={ws_secret!r} stripped={ws_secret.strip()} "
            f"unicode={unicode_secret} escaped={unicode_secret!r}"
        )
        redacted = redact_credentials(raw, secrets=[ws_secret, unicode_secret])
        assert "spaced-key-123" not in redacted
        assert unicode_secret not in redacted
        assert "\\xe9" not in redacted


class TestGMICloudConfig:
    def test_from_env_uses_environment_variables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GMI_API_KEY", "gmi_env_key_123456")
        monkeypatch.setenv("GMI_ORG_ID", "org_env_789")
        monkeypatch.setenv("GMI_BASE_URL", "https://custom.gmi.test/v1/")
        monkeypatch.setenv("GMI_ROUTER_BASE_URL", "https://router.gmi.test/rec/")

        cfg = GMICloudConfig.from_env()
        assert cfg.api_key == "gmi_env_key_123456"
        assert cfg.organization_id == "org_env_789"
        assert cfg.base_url == "https://custom.gmi.test/v1"
        assert cfg.router_base_url == "https://router.gmi.test/rec"
        assert cfg.timeout == DEFAULT_TIMEOUT
        assert cfg.max_retries == DEFAULT_MAX_RETRIES

    def test_from_env_defaults_when_optional_vars_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GMI_API_KEY", "gmi_env_key_only")
        monkeypatch.delenv("GMI_ORG_ID", raising=False)
        monkeypatch.delenv("GMI_BASE_URL", raising=False)
        monkeypatch.delenv("GMI_ROUTER_BASE_URL", raising=False)

        cfg = GMICloudConfig.from_env()
        assert cfg.organization_id is None
        assert cfg.base_url == DEFAULT_BASE_URL
        assert cfg.router_base_url == DEFAULT_ROUTER_BASE_URL

    def test_from_env_missing_api_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GMI_API_KEY", raising=False)
        with pytest.raises(GMIConfigError, match="GMI_API_KEY"):
            GMICloudConfig.from_env()

    def test_repr_and_str_redact_secrets(self) -> None:
        cfg = GMICloudConfig(api_key="gmi_top_secret_42", organization_id="org_secret_99")
        for rendered in (str(cfg), repr(cfg)):
            assert "gmi_top_secret_42" not in rendered
            assert "org_secret_99" not in rendered
            assert "[REDACTED]" in rendered

    @pytest.mark.parametrize("bad_timeout", [0, -5.0, math.nan, math.inf, True])
    def test_rejects_invalid_timeout(self, bad_timeout: float) -> None:
        with pytest.raises(GMIConfigError, match="timeout"):
            GMICloudConfig(api_key="gmi_valid_key_123", timeout=bad_timeout)

    @pytest.mark.parametrize("bad_retries", [-1, True])
    def test_rejects_invalid_max_retries(self, bad_retries: int) -> None:
        with pytest.raises(GMIConfigError, match="max_retries"):
            GMICloudConfig(api_key="gmi_valid_key_123", max_retries=bad_retries)

    def test_headers_include_org_id_when_present(self) -> None:
        cfg = GMICloudConfig(api_key="gmi_valid_key_123", organization_id="org_123")
        assert cfg.build_headers() == {
            "Authorization": "Bearer gmi_valid_key_123",
            "X-Organization-ID": "org_123",
        }
        assert cfg.build_default_headers() == {"X-Organization-ID": "org_123"}
