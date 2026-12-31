"""Exception hierarchy for openai-agents-gmicloud."""

from __future__ import annotations


class GMICloudError(Exception):
    """Base exception for all GMI Cloud provider errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.request_id = request_id

    def __str__(self) -> str:
        return self.message

    def __repr__(self) -> str:
        parts = [repr(self.message)]
        if self.status_code is not None:
            parts.append(f"status_code={self.status_code!r}")
        if self.request_id is not None:
            parts.append(f"request_id={self.request_id!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


class GMIConfigError(GMICloudError):
    """Raised when configuration values, headers, or URLs are invalid."""


class GMIValidationError(GMICloudError):
    """Raised when a caller requests an unsupported feature or invalid parameter."""


class GMIAuthError(GMICloudError):
    """Raised when GMI Cloud rejects authentication or authorization (HTTP 401/403)."""


class GMIRateLimitError(GMICloudError):
    """Raised when GMI Cloud rate-limits a request (HTTP 429)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, request_id=request_id)
        self.retry_after = retry_after

    def __repr__(self) -> str:
        parts = [repr(self.message)]
        if self.status_code is not None:
            parts.append(f"status_code={self.status_code!r}")
        if self.request_id is not None:
            parts.append(f"request_id={self.request_id!r}")
        if self.retry_after is not None:
            parts.append(f"retry_after={self.retry_after!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


class GMIAPIError(GMICloudError):
    """Raised when GMI Cloud returns an unexpected non-2xx HTTP error."""


class GMITransportError(GMICloudError):
    """Raised when a network, timeout, or redirect error prevents completing a call."""


class GMIInvalidResponseError(GMICloudError):
    """Raised when GMI Cloud returns malformed UTF-8, invalid JSON, or missing fields."""


class GMIStreamError(GMICloudError):
    """Raised when a streaming response fails or terminates unexpectedly."""
