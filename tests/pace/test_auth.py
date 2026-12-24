"""Tests for two-way HMAC-SHA256 authentication in whisperlivekit.pace.auth."""

import hashlib
import hmac
import json

import pytest

from whisperlivekit.pace.auth import (
    SHARED_SECRET_ENV_VAR,
    AuthError,
    canonical_json,
    issue_gpu_token,
    resolve_shared_secret,
    sign_turn_final,
    verify_gpu_token,
)
from whisperlivekit.pace.schemas import TurnFinalPayload


def test_resolve_shared_secret_prefers_explicit_over_env(monkeypatch):
    monkeypatch.setenv(SHARED_SECRET_ENV_VAR, "env-secret")
    assert resolve_shared_secret("explicit-secret") == "explicit-secret"
    assert resolve_shared_secret(None) == "env-secret"
    assert resolve_shared_secret("") == "env-secret"
    monkeypatch.delenv(SHARED_SECRET_ENV_VAR)
    assert resolve_shared_secret(None) is None


@pytest.mark.parametrize(
    ("fmt", "sig_encoding"),
    [
        ("compact", "hex"),
        ("compact", "base64url"),
        ("jwt", "base64url"),
    ],
)
def test_issue_and_verify_valid_tokens_both_formats(fmt, sig_encoding):
    secret = "pace-test-secret"
    token = issue_gpu_token(
        secret=secret,
        scope="pace:session pace:enroll",
        ttl_seconds=120,
        session_id="sess-1",
        sub="pace-be",
        fmt=fmt,
        sig_encoding=sig_encoding,
        now=1_700_000_000,
    )
    claims = verify_gpu_token(
        token,
        secret=secret,
        required_scope="pace:enroll",
        session_id="sess-1",
        now=1_700_000_050,
    )
    assert claims.exp == 1_700_000_120
    assert claims.session_id == "sess-1"
    assert claims.sub == "pace-be"
    assert claims.has_scope("pace:session")
    assert claims.has_scope("pace:enroll")


def test_verify_gpu_token_rejects_expired_bad_scope_wrong_session_and_tampered():
    secret = "pace-test-secret"
    token = issue_gpu_token(
        secret=secret,
        scope=["pace:session"],
        exp=1000,
        session_id="sess-a",
    )

    with pytest.raises(AuthError, match="expired"):
        verify_gpu_token(token, secret=secret, required_scope="pace:session", now=1000)

    with pytest.raises(AuthError, match="scope"):
        verify_gpu_token(token, secret=secret, required_scope="pace:admin", now=900)

    with pytest.raises(AuthError, match="session_id"):
        verify_gpu_token(
            token, secret=secret, required_scope="pace:session", session_id="sess-b", now=900
        )

    tampered_compact = token[:-4] + ("0000" if not token.endswith("0000") else "1111")
    with pytest.raises(AuthError, match="signature"):
        verify_gpu_token(tampered_compact, secret=secret, required_scope="pace:session", now=900)

    jwt_tok = issue_gpu_token(secret=secret, scope="*", exp=2000, fmt="jwt")
    hdr, payload, sig = jwt_tok.split(".")
    tampered_jwt = f"{hdr}.{payload}.{sig[:-2]}AA"
    with pytest.raises(AuthError, match="signature"):
        verify_gpu_token(tampered_jwt, secret=secret, required_scope="pace:session", now=900)


def test_verify_gpu_token_fails_closed_without_secret_or_token(monkeypatch):
    monkeypatch.delenv(SHARED_SECRET_ENV_VAR, raising=False)
    token = issue_gpu_token(secret="secret-1", scope="*", exp=2000)

    with pytest.raises(AuthError, match="Shared secret"):
        verify_gpu_token(token, secret=None, required_scope="pace:session", now=1000)

    with pytest.raises(AuthError, match="Missing"):
        verify_gpu_token(None, secret="secret-1", required_scope="pace:session", now=1000)


def test_dev_no_auth_bypass_and_strict_when_secret_and_token_both_present(monkeypatch):
    monkeypatch.delenv(SHARED_SECRET_ENV_VAR, raising=False)
    dev_claims = verify_gpu_token(
        None,
        secret=None,
        required_scope="pace:session",
        session_id="sess-dev",
        dev_no_auth=True,
        now=500,
    )
    assert dev_claims.has_scope("pace:session")
    assert dev_claims.session_id == "sess-dev"

    # Even if a token string is sent, if no secret exists in dev_no_auth mode, bypass succeeds
    dev_claims_no_secret = verify_gpu_token(
        "arbitrary-dev-token",
        secret=None,
        required_scope="pace:session",
        dev_no_auth=True,
        now=500,
    )
    assert dev_claims_no_secret.sub == "dev-no-auth"

    # When both token and secret are provided, invalid tokens are still rejected
    with pytest.raises(AuthError):
        verify_gpu_token(
            "bad.token",
            secret="configured-secret",
            required_scope="pace:session",
            dev_no_auth=True,
            now=500,
        )


def test_sign_turn_final_canonical_json_and_dev_no_auth(monkeypatch):
    monkeypatch.delenv(SHARED_SECRET_ENV_VAR, raising=False)
    payload_a = {"b": 2, "a": "xin chào", "nested": {"z": 1, "x": 0}}
    payload_b = {"nested": {"x": 0, "z": 1}, "a": "xin chào", "b": 2}

    assert canonical_json(payload_a) == canonical_json(payload_b)
    assert canonical_json(payload_a) == '{"a":"xin chào","b":2,"nested":{"x":0,"z":1}}'

    sig_a = sign_turn_final(payload_a, secret="my-secret")
    sig_b = sign_turn_final(payload_b, secret="my-secret")
    expected = hmac.new(
        b"my-secret",
        json.dumps(payload_a, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert sig_a == sig_b == expected

    # Pydantic model produces identical signature to its dict dump
    model_payload = TurnFinalPayload(
        session_id="s1",
        turn_id="t1",
        duration_s=4.2,
        response_latency_s=0.35,
        silent_students=["sv2"],
    )
    assert sign_turn_final(model_payload, secret="my-secret") == sign_turn_final(
        model_payload.model_dump(mode="json"), secret="my-secret"
    )

    with pytest.raises(AuthError, match="Shared secret"):
        sign_turn_final(payload_a, secret=None, dev_no_auth=False)

    assert sign_turn_final(payload_a, secret=None, dev_no_auth=True) == "dev-no-auth"


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_and_sign_turn_final_reject_non_finite_floats(bad_val):
    with pytest.raises(ValueError):
        canonical_json({"x": bad_val})
    with pytest.raises(ValueError):
        sign_turn_final({"x": bad_val}, secret="my-secret")

    payload = TurnFinalPayload(
        session_id="s1",
        turn_id="t1",
        duration_s=bad_val,
        response_latency_s=0.1,
    )
    with pytest.raises(ValueError):
        canonical_json(payload)
    with pytest.raises(ValueError):
        sign_turn_final(payload, secret="my-secret")
