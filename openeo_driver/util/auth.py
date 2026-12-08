from __future__ import annotations

import logging
import re
import time
from typing import Mapping, NamedTuple, Optional, Union

import requests
from openeo.rest.auth.oidc import (
    AccessTokenResult,
    OidcClientCredentialsAuthenticator,
    OidcClientInfo,
    OidcException,
    OidcProviderInfo,
)
from openeo.util import str_truncate

_log = logging.getLogger(__name__)


class ClientCredentials(NamedTuple):
    """
    Necessary bits for doing OIDC client credentials flow:
    issuer URL, client id and secret.
    """

    oidc_issuer: str
    client_id: str
    client_secret: str

    def __repr__(self):
        return f"{self.__class__.__name__}(oidc_issuer={self.oidc_issuer!r}, client_id={self.client_id!r})"

    __str__ = __repr__

    @classmethod
    def from_mapping(cls, data: Mapping, *, strict: bool = True) -> Union[ClientCredentials, None]:
        """Build from mapping/dict/config"""
        keys = {"oidc_issuer", "client_id", "client_secret"}
        try:
            kwargs = {k: data[k] for k in keys}
        except KeyError:
            if strict:
                missing = keys.difference(data.keys())
                raise ValueError(f"Failed building {cls.__name__} from mapping: missing {missing!r}") from None
        else:
            return cls(**kwargs)

    @classmethod
    def from_credentials_string(cls, credentials: str, *, strict: bool = True) -> Union[ClientCredentials, None]:
        """
        Parse a credentials string of the form `{client_id}:{client_secret}@{oidc_issuer}` (old school basic auth URL style))
        This single string format simplifies specifying credentials through env vars
        as only one env var is necessary instead of three.
        """
        match = re.match(r"^(?P<client_id>[^:]+):(?P<client_secret>[^:@]+)@(?P<oidc_issuer>https?://.+)$", credentials)
        if match:
            return ClientCredentials(
                oidc_issuer=match.group("oidc_issuer"),
                client_id=match.group("client_id"),
                client_secret=match.group("client_secret"),
            )
        elif strict:
            # Avoid logging of secret
            creds_repr = str_truncate(credentials, width=min(8, len(credentials) // 4))
            _log.error(f"Failed parsing {cls.__name__} from credentials string {creds_repr!r} {len(credentials)=}")
            raise ValueError(f"Failed parsing {cls.__name__} from credentials string")


class ClientAssertionCredentials(NamedTuple):
    """
    Necessary bits for doing the OAuth client credentials flow with a JWT client assertion (RFC 7523)
    instead of a client secret.

    The assertion is a JWT issued by a party that the authorization server trusts for this client
    (e.g. a projected Kubernetes service account token in a "workload identity federation" setup),
    so no client secret has to be stored or rotated.
    """

    token_url: str
    client_id: str
    scope: str
    # Path of the file containing the JWT assertion
    assertion_file: str


class _ClientAssertionAuthenticator:
    """Get access tokens with `ClientAssertionCredentials`."""

    _REQUEST_TIMEOUT = 20

    def __init__(self, credentials: ClientAssertionCredentials, session: Optional[requests.Session] = None):
        self._credentials = credentials
        self._session = session or requests.Session()

    def get_tokens(self) -> AccessTokenResult:
        # Read the assertion for every token request: it is typically short-lived and rotated.
        with open(self._credentials.assertion_file) as f:
            assertion = f.read().strip()
        resp = self._session.post(
            self._credentials.token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self._credentials.client_id,
                "scope": self._credentials.scope,
                "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                "client_assertion": assertion,
            },
            timeout=self._REQUEST_TIMEOUT,
        )
        if resp.status_code != 200:
            try:
                data = resp.json()
                error = data.get("error") or f"status {resp.status_code}"
                description = (data.get("error_description") or "").splitlines()
                detail = f"{error}: {description[0]}" if description else error
            except Exception:
                detail = f"status {resp.status_code}"
            raise OidcException(f"Failed to get access token for client {self._credentials.client_id!r}: {detail}")
        data = resp.json()
        fields = {
            "access_token": data["access_token"],
            "expires_in": data.get("expires_in"),
            "token_type": data.get("token_type", "Bearer"),
        }
        # `token_type` is not a field in all supported openeo versions.
        return AccessTokenResult(**{k: v for k, v in fields.items() if k in AccessTokenResult._fields})


class _AccessTokenCache(NamedTuple):
    access_token: str
    expires_at: float


class ClientCredentialsAccessTokenHelper:
    """
    Helper to get OIDC access tokens using client credentials flow, e.g. to interact with an API (like EJR, ETL, ...)
    Caches access token too.

    Usage:
    - add an `OidcClientCredentialsHelper` instance to your class (e.g. in __init__)
    - call `setup_credentials()` with `ClientCredentials` instance (or do this directly from __init__)
    - call `get_access_token()` to get an access token where necessary
    """

    __slots__ = ("_authenticator", "_session", "_cache", "_default_ttl", "_expiration_buffer")

    def __init__(
        self,
        *,
        credentials: Union[ClientCredentials, ClientAssertionCredentials, None] = None,
        session: Optional[requests.Session] = None,
        default_ttl: float = 5 * 60,
        expiration_buffer: float = 300,
    ):
        self._session = session
        self._authenticator: Union[OidcClientCredentialsAuthenticator, _ClientAssertionAuthenticator, None] = None
        self._cache = _AccessTokenCache("", 0)
        self._default_ttl = default_ttl
        self._expiration_buffer = expiration_buffer

        if credentials:
            self.setup_credentials(credentials)

    def setup_credentials(self, credentials: Union[ClientCredentials, ClientAssertionCredentials]) -> None:
        """
        Set up an authenticator (that allows to fetch access tokens):
        an `OidcClientCredentialsAuthenticator` for client credentials with OIDC issuer configuration,
        or a client assertion based one for `ClientAssertionCredentials`.
        """
        # TODO: eliminate need for this separate `setup` and just do it always from `__init__`?
        self._cache = _AccessTokenCache("", 0)
        if isinstance(credentials, ClientAssertionCredentials):
            self._authenticator = _ClientAssertionAuthenticator(credentials=credentials, session=self._session)
            return
        # _log.debug(f"Setting up {self.__class__.__name__} with {credentials!r}")
        oidc_provider = OidcProviderInfo(
            issuer=credentials.oidc_issuer,
            requests_session=self._session,
        )
        client_info = OidcClientInfo(
            client_id=credentials.client_id,
            provider=oidc_provider,
            client_secret=credentials.client_secret,
        )
        self._authenticator = OidcClientCredentialsAuthenticator(
            client_info=client_info, requests_session=self._session
        )

    def _get_access_token(self) -> AccessTokenResult:
        """Get an access token using the configured authenticator."""
        if not self._authenticator:
            raise RuntimeError("No authentication set up")
        _log.debug(f"{self.__class__.__name__} getting access token")
        access_token_response = self._authenticator.get_tokens()
        return access_token_response

    def get_access_token(self) -> str:
        """Get an access token using the configured authenticator."""
        if time.time() > self._cache.expires_at:
            access_token_response = self._get_access_token()
            access_token = access_token_response.access_token
            self._cache = _AccessTokenCache(access_token, self._get_access_token_expiry_time(access_token_response))
        return self._cache.access_token

    def invalidate_cache(self) -> None:
        """Invalidate the cached access token, forcing a fresh fetch on the next call to ``get_access_token``."""
        self._cache = _AccessTokenCache("", 0)

    def _get_access_token_expiry_time(self, access_token_response: AccessTokenResult) -> float:
        if access_token_response.expires_in is None:
            return time.time() + self._default_ttl
        else:
            # Expire the cache entry before the entry actually expires
            return time.time() + (access_token_response.expires_in - self._expiration_buffer)
