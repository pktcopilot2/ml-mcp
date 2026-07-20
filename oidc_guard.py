"""Optional OIDC (PKT SSO) validation for bearer tokens on the HTTP bridge.

When OIDC_JWKS_URL and OIDC_AUDIENCE are both set in .env, this bridge stops
accepting the shared static *_API_TOKEN and instead requires per-user RS256
JWT access tokens issued by the PKT SSO (Laravel Passport at
idp.localhost:8100): each chatbot-ai user authorizes this MCP server's OAuth
client at the SSO first, and every /mcp/* request then carries their own
token (see chatbot-ai's McpOauthService). Leave both unset to keep the
legacy static-token behavior (local/dev).

Validation is stateless: RS256 signature against the SSO's JWKS, `exp`
(with small leeway), and `aud` == OIDC_AUDIENCE (this server's OAuth client
id — proves the token was minted through THIS client's authorize flow, not
some other app's). Two quirks of this SSO's custom access tokens
(App\\Bridge\\AccessToken) shape the code here:

- No `kid` header and typically a single JWKS key, so instead of a per-kid
  lookup the token is tried against every RSA key in the JWKS.
- No `iss` claim, so issuer verification is impossible — trust is anchored
  purely in the JWKS URL configured here.

Revocations at the SSO are invisible to this stateless check; the SSO keeps
access tokens short-lived (1 hour) to bound that window. JWKS keys are
cached for 5 minutes (stale keys keep serving if a refetch fails); after a
key rotation at the SSO, tokens signed with the new key may be rejected
until the cache refreshes.
"""

import json
import os
import time
import urllib.request

import jwt
from jwt.algorithms import RSAAlgorithm

_JWKS_CACHE_TTL_SECONDS = 300

_cache: dict = {"keys": [], "fetched_at": 0.0}


def _jwks_url() -> str:
    # Read lazily (not at import time) so this module doesn't care whether
    # it's imported before or after the host app's load_dotenv() call.
    return os.environ.get("OIDC_JWKS_URL", "")


def _audience() -> str:
    return os.environ.get("OIDC_AUDIENCE", "")


class OidcRejected(Exception):
    pass


def enabled() -> bool:
    return bool(_jwks_url() and _audience())


def _signing_keys() -> list:
    now = time.monotonic()

    if _cache["keys"] and now - _cache["fetched_at"] <= _JWKS_CACHE_TTL_SECONDS:
        return _cache["keys"]

    try:
        with urllib.request.urlopen(_jwks_url(), timeout=10) as response:
            jwks = json.load(response)
        keys = [
            RSAAlgorithm.from_jwk(json.dumps(key))
            for key in jwks.get("keys", [])
            if key.get("kty") == "RSA"
        ]
    except Exception as exc:
        if _cache["keys"]:  # keep serving with stale keys rather than going down
            return _cache["keys"]
        raise OidcRejected(f"Gagal mengambil JWKS dari SSO: {exc}") from exc

    if not keys:
        raise OidcRejected("JWKS dari SSO tidak berisi kunci RSA.")

    _cache["keys"] = keys
    _cache["fetched_at"] = now

    return keys


def validate_token(token: str) -> dict:
    """Return the decoded claims, or raise OidcRejected."""
    last_error: Exception | None = None

    for key in _signing_keys():
        try:
            return jwt.decode(
                token,
                key=key,
                algorithms=["RS256"],
                audience=_audience(),
                leeway=30,
                options={"require": ["exp", "aud", "sub"]},
            )
        except jwt.InvalidTokenError as exc:
            last_error = exc

    raise OidcRejected(f"Token OIDC tidak valid: {last_error}")
