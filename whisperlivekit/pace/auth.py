"""Two-way HMAC-SHA256 authentication helpers for PACE integration.

Supported ``gpuToken`` formats
------------------------------
1. **Standard HS256 JWT** (3 dot-separated segments: ``header.payload.sig``):
   - ``header`` is base64url-encoded JSON with ``"alg": "HS256"``.
   - ``payload`` is base64url-encoded JSON containing at least ``exp`` and ``scope``
     (plus optional ``session_id`` and ``sub``).
   - ``sig`` is the unpadded base64url-encoded HMAC-SHA256 digest over
     ``f"{header}.{payload}"``.

2. **Compact 2-part HMAC token** (2 dot-separated segments: ``payload.sig``):
   - ``payload`` is base64url-encoded JSON with the same claims.
   - ``sig`` is the HMAC-SHA256 digest over ``payload`` encoded as either
     64-character hex (lowercase or uppercase) or unpadded base64url.

Outgoing ``turn_final`` signatures
----------------------------------
``sign_turn_final`` serializes the payload using canonical JSON
(``sort_keys=True, separators=(",", ":"), ensure_ascii=False``) and returns the
lowercase hexadecimal HMAC-SHA256 digest.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from pydantic import BaseModel

SHARED_SECRET_ENV_VAR = "PACE_GPU_SHARED_SECRET"


class AuthError(PermissionError):
    """Raised when PACE token verification or payload signing fails."""


@dataclass(frozen=True)
class TokenClaims:
    """Verified claims extracted from an incoming PACE ``gpuToken``."""

    exp: int
    scope: str | list[str]
    session_id: Optional[str] = None
    sub: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def scopes(self) -> set[str]:
        """Return the normalized set of granted scope strings."""
        if isinstance(self.scope, str):
            return {part for part in self.scope.split() if part}
        return {str(part) for part in self.scope if str(part)}

    def has_scope(self, required_scope: str) -> bool:
        """Return ``True`` if ``required_scope`` or wildcard ``*`` is granted."""
        granted = self.scopes()
        return "*" in granted or required_scope in granted


def resolve_shared_secret(secret: Optional[str] = None) -> Optional[str]:
    """Resolve the HMAC shared secret from explicit config or ``PACE_GPU_SHARED_SECRET``."""
    if secret is not None and secret != "":
        return secret
    env_secret = os.environ.get(SHARED_SECRET_ENV_VAR)
    if env_secret:
        return env_secret
    return None


def canonical_json(payload: dict[str, Any] | BaseModel) -> str:
    """Serialize a dict or Pydantic BaseModel into deterministic canonical JSON."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    if not encoded or any(ch.isspace() for ch in encoded):
        raise AuthError("Invalid base64url segment.")
    padding = "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(encoded.encode("ascii") + padding.encode("ascii"))
    except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
        raise AuthError("Malformed base64url encoding.") from exc


def _decode_json_segment(segment: str, label: str) -> dict[str, Any]:
    raw = _b64url_decode(segment)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuthError(f"Malformed {label} JSON.") from exc
    if not isinstance(obj, dict):
        raise AuthError(f"Token {label} must be a JSON object.")
    return obj


def _decode_signature_bytes(sig_str: str, allow_hex: bool) -> bytes:
    if not sig_str:
        raise AuthError("Missing token signature.")
    if allow_hex and len(sig_str) == 64:
        try:
            decoded = bytes.fromhex(sig_str)
            if len(decoded) == 32:
                return decoded
        except ValueError:
            pass
    decoded = _b64url_decode(sig_str)
    if len(decoded) != 32:
        raise AuthError("Invalid HMAC-SHA256 signature length.")
    return decoded


def sign_turn_final(
    payload: dict[str, Any] | BaseModel,
    secret: Optional[str] = None,
    dev_no_auth: bool = False,
) -> str:
    """Sign a ``turn_final`` payload with canonical-JSON HMAC-SHA256.

    When ``dev_no_auth=True`` and no shared secret is configured, returns
    ``"dev-no-auth"``. When a secret is available, always produces the real
    canonical HMAC-SHA256 hex digest.
    """
    resolved = resolve_shared_secret(secret)
    if resolved is None:
        if dev_no_auth:
            return "dev-no-auth"
        raise AuthError(
            f"Shared secret is required to sign turn_final (set --pace-shared-secret or {SHARED_SECRET_ENV_VAR})."
        )
    message = canonical_json(payload).encode("utf-8")
    return hmac.new(resolved.encode("utf-8"), message, hashlib.sha256).hexdigest()


def issue_gpu_token(
    secret: str,
    scope: str | list[str] = "*",
    exp: Optional[int] = None,
    ttl_seconds: int = 300,
    session_id: Optional[str] = None,
    sub: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
    fmt: Literal["compact", "jwt"] = "compact",
    sig_encoding: Literal["hex", "base64url"] = "hex",
    now: Optional[float] = None,
) -> str:
    """Create a signed ``gpuToken`` in compact 2-part or HS256 JWT format."""
    resolved = resolve_shared_secret(secret)
    if resolved is None:
        raise AuthError("Shared secret is required to issue a gpuToken.")

    current_time = time.time() if now is None else float(now)
    exp_ts = int(current_time + ttl_seconds) if exp is None else int(exp)

    claims: dict[str, Any] = dict(extra or {})
    claims["exp"] = exp_ts
    claims["scope"] = scope
    if session_id is not None:
        claims["session_id"] = session_id
    if sub is not None:
        claims["sub"] = sub

    payload_bytes = json.dumps(claims, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)

    if fmt == "jwt":
        header_bytes = json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
        header_b64 = _b64url_encode(header_bytes)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        digest = hmac.new(resolved.encode("utf-8"), signing_input, hashlib.sha256).digest()
        sig_b64 = _b64url_encode(digest)
        return f"{header_b64}.{payload_b64}.{sig_b64}"

    if fmt != "compact":
        raise ValueError(f"Unsupported token format: {fmt!r}")

    signing_input = payload_b64.encode("ascii")
    digest = hmac.new(resolved.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if sig_encoding == "hex":
        sig = digest.hex()
    elif sig_encoding == "base64url":
        sig = _b64url_encode(digest)
    else:
        raise ValueError(f"Unsupported signature encoding: {sig_encoding!r}")
    return f"{payload_b64}.{sig}"


def verify_gpu_token(
    token: Optional[str],
    secret: Optional[str] = None,
    required_scope: str = "pace:session",
    session_id: Optional[str] = None,
    dev_no_auth: bool = False,
    now: Optional[float] = None,
) -> TokenClaims:
    """Verify an incoming ``gpuToken`` (HS256 JWT or compact 2-part HMAC token).

    In ``dev_no_auth=True`` mode:
    - If ``token`` is empty/None OR no shared secret is configured, returns a
      synthetic local-dev ``TokenClaims(scope="*", ...)`` without verification.
    - If both ``token`` and a shared secret are provided, full signature and
      claim verification is performed so invalid tokens still fail predictably.
    """
    current_time = time.time() if now is None else float(now)
    resolved = resolve_shared_secret(secret)

    if dev_no_auth and (not token or resolved is None):
        return TokenClaims(
            exp=int(current_time) + 3600,
            scope="*",
            session_id=session_id,
            sub="dev-no-auth",
            extra={"dev_no_auth": True},
        )

    if resolved is None:
        raise AuthError(
            f"Shared secret is not configured (set --pace-shared-secret or {SHARED_SECRET_ENV_VAR})."
        )
    if not token or not isinstance(token, str):
        raise AuthError("Missing gpuToken.")

    parts = token.strip().split(".")
    if len(parts) == 3:
        header_b64, payload_b64, sig_str = parts
        header = _decode_json_segment(header_b64, "header")
        if header.get("alg") != "HS256":
            raise AuthError(f"Unsupported JWT algorithm: {header.get('alg')!r}")
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        actual_sig = _decode_signature_bytes(sig_str, allow_hex=False)
    elif len(parts) == 2:
        payload_b64, sig_str = parts
        signing_input = payload_b64.encode("ascii")
        actual_sig = _decode_signature_bytes(sig_str, allow_hex=True)
    else:
        raise AuthError("Malformed gpuToken structure.")

    expected_sig = hmac.new(resolved.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise AuthError("Invalid gpuToken signature.")

    claims_dict = _decode_json_segment(payload_b64, "payload")

    raw_exp = claims_dict.get("exp")
    if raw_exp is None or isinstance(raw_exp, bool) or not isinstance(raw_exp, (int, float)):
        raise AuthError("Token missing valid numeric 'exp' claim.")
    exp_val = float(raw_exp)
    if not math.isfinite(exp_val):
        raise AuthError("Token 'exp' claim must be finite.")
    if current_time >= exp_val:
        raise AuthError("gpuToken has expired.")

    raw_scope = claims_dict.get("scope")
    if isinstance(raw_scope, str):
        if not raw_scope.strip():
            raise AuthError("Token 'scope' claim must not be empty.")
        normalized_scope: str | list[str] = raw_scope
    elif isinstance(raw_scope, list) and raw_scope and all(isinstance(s, str) and s.strip() for s in raw_scope):
        normalized_scope = list(raw_scope)
    else:
        raise AuthError("Token missing valid 'scope' claim.")

    claim_session_id = claims_dict.get("session_id")
    if claim_session_id is not None and not isinstance(claim_session_id, str):
        raise AuthError("Token 'session_id' claim must be a string.")
    if claim_session_id is not None and session_id is not None and claim_session_id != session_id:
        raise AuthError("Token 'session_id' does not match target session.")

    raw_sub = claims_dict.get("sub")
    if raw_sub is not None and not isinstance(raw_sub, str):
        raise AuthError("Token 'sub' claim must be a string.")

    extra = {k: v for k, v in claims_dict.items() if k not in {"exp", "scope", "session_id", "sub"}}
    claims = TokenClaims(
        exp=int(exp_val),
        scope=normalized_scope,
        session_id=claim_session_id,
        sub=raw_sub,
        extra=extra,
    )

    if required_scope and not claims.has_scope(required_scope):
        raise AuthError(f"gpuToken lacks required scope {required_scope!r}.")

    return claims
