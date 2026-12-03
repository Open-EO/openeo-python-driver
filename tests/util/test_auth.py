import logging
import re
import time
import urllib.parse
from typing import Optional

import pytest
import time_machine
from openeo.rest.auth.testing import OidcMock

from openeo.rest.auth.oidc import OidcException

from openeo_driver.util.auth import (
    ClientCredentials,
    ClientCredentialsAccessTokenHelper,
    WorkloadIdentityCredentials,
)


class TestClientCredentials:
    def test_basic(self):
        creds = ClientCredentials(oidc_issuer="https://oidc.test/", client_id="c123", client_secret="@#$")
        assert creds.oidc_issuer == "https://oidc.test/"
        assert creds.client_id == "c123"
        assert creds.client_secret == "@#$"
        assert creds == ("https://oidc.test/", "c123", "@#$")

    def test_repr(self):
        creds = ClientCredentials(oidc_issuer="https://oidc.test/", client_id="c123", client_secret="@#$")
        expected = "ClientCredentials(oidc_issuer='https://oidc.test/', client_id='c123')"
        assert repr(creds) == expected
        assert str(creds) == expected

    def test_get_from_mapping(self):
        creds = ClientCredentials.from_mapping(
            {"oidc_issuer": "https://oidc.test/", "client_id": "c456789", "client_secret": "s3cr3t"},
        )
        assert creds == ("https://oidc.test/", "c456789", "s3cr3t")

    def test_get_from_mapping_strictness(self):
        data = {"oidc_issuer": "https://oidc.test/", "client_id": "c456789"}
        with pytest.raises(
            ValueError, match="Failed building ClientCredentials from mapping: missing {'client_secret'}"
        ):
            _ = ClientCredentials.from_mapping(data)
        creds = ClientCredentials.from_mapping(data, strict=False)
        assert creds is None

    def test_get_from_credentials_string(self):
        creds = ClientCredentials.from_credentials_string("Klient:s3cr3t@https://oidc.test/")
        assert creds == ("https://oidc.test/", "Klient", "s3cr3t")

    @pytest.mark.parametrize(
        "data",
        [
            "Klient@https://oidc.test/auth/realms/test",
            "Klient:$ecret!:https://oidc.test/auth/realms/test",
            "Klient@$ecret!@https://oidc.test/auth/realms/test",
            "Klient:Klient:$ecret!@https://oidc.test/auth/realms/test",
            "SECRET",
        ],
    )
    def test_get_from_credentials_string_strictness(self, data, caplog):
        with pytest.raises(
            ValueError, match=re.compile("Failed parsing ClientCredentials from credentials string$")
        ) as exc_info:
            _ = ClientCredentials.from_credentials_string(data)
        assert "$ecret!" not in repr(exc_info.value)
        assert "$ecret!" not in caplog.text

        assert ClientCredentials.from_credentials_string(data, strict=False) is None


class TestClientCredentialsAccessTokenHelper:
    @pytest.fixture
    def credentials(self) -> ClientCredentials:
        return ClientCredentials(oidc_issuer="https://oidc.test", client_id="client123", client_secret="s3cr3t")

    @pytest.fixture
    def access_token_expires_in(self) -> Optional[int]:
        """By default we let access tokens of the mock expire in 1 hour"""
        return 3600

    @pytest.fixture
    def local_cache_ttl(self) -> int:
        """By default we let the local cache expire in 30 minutes"""
        return 1800

    @pytest.fixture
    def oidc_mock(self, requests_mock, credentials, access_token_expires_in) -> OidcMock:
        oidc_mock = OidcMock(
            requests_mock=requests_mock,
            oidc_issuer=credentials.oidc_issuer,
            expected_grant_type="client_credentials",
            expected_client_id=credentials.client_id,
            expected_fields={"client_secret": credentials.client_secret, "scope": "openid"},
            access_token_expires_in=access_token_expires_in,
        )
        return oidc_mock

    def test_basic(self, credentials, oidc_mock: OidcMock, local_cache_ttl):
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials, default_ttl=local_cache_ttl)
        assert helper.get_access_token() == oidc_mock.state["access_token"]

    @pytest.mark.parametrize(
        ["desc", "local_cache_ttl", "access_token_expires_in", "no_cache_at_30m", "no_cache_at_50m"],
        [
            ("Long caching", 3600, 3600, False, False),
            ("No/very short caching", 0, 0, True, True),
            ("Local cache expires after 30m but before 50m, no server expiry", 40 * 60, None, False, True),
            ("Server cache shortest and cause expiry after 30m but before 50m", 3600, 40 * 60, False, True),
            ("Local cache expires after 30m but access token does not", 40 * 60, 7200, False, False),
            ("Server cache shortest and shorter then default expiry", 3600, 10, True, True),
        ],
    )
    def test_caching(
        self,
        credentials,
        oidc_mock: OidcMock,
        local_cache_ttl,
        access_token_expires_in,
        no_cache_at_30m,
        no_cache_at_50m,
        desc: str,
    ):
        """
        Test caching by requesting an access token at start time and at the 30 and 50 minute mark.
        """
        now = time.time()
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials, default_ttl=local_cache_ttl)

        expected_chache_misses = 0
        with time_machine.travel(now):
            assert oidc_mock.mocks["token_endpoint"].call_count == expected_chache_misses
            assert helper.get_access_token() == oidc_mock.state["access_token"]
            expected_chache_misses += 1  # First request is always a miss
            assert oidc_mock.mocks["token_endpoint"].call_count == expected_chache_misses

        with time_machine.travel(now + 30 * 60):
            assert helper.get_access_token() == oidc_mock.state["access_token"]
            if no_cache_at_30m:
                expected_chache_misses += 1
            assert oidc_mock.mocks["token_endpoint"].call_count == expected_chache_misses

        with time_machine.travel(now + 50 * 60):
            assert helper.get_access_token() == oidc_mock.state["access_token"]
            if no_cache_at_50m:
                expected_chache_misses += 1
            assert oidc_mock.mocks["token_endpoint"].call_count == expected_chache_misses

    def test_invalidate_cache(self, credentials, oidc_mock: OidcMock):
        """invalidate_cache() forces a fresh token fetch on the next get_access_token() call."""
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)

        token1 = helper.get_access_token()
        assert oidc_mock.mocks["token_endpoint"].call_count == 1

        # Still cached — no new OIDC request.
        assert helper.get_access_token() == token1
        assert oidc_mock.mocks["token_endpoint"].call_count == 1

        # Invalidate; next call must fetch a fresh token.
        helper.invalidate_cache()
        token2 = helper.get_access_token()
        assert oidc_mock.mocks["token_endpoint"].call_count == 2
        assert token2 == oidc_mock.state["access_token"]

    @pytest.mark.skip(reason="Logging was removed for eu-cdse/openeo-cdse-infra#476")
    def test_secret_logging(self, credentials, oidc_mock: OidcMock, caplog):
        """Check that secret is not logged"""
        caplog.set_level(logging.DEBUG)
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)
        assert helper.get_access_token() == oidc_mock.state["access_token"]
        (setup_log,) = [
            log for log in caplog.messages if log.startswith("Setting up ClientCredentialsAccessTokenHelper")
        ]
        assert (
            setup_log
            == "Setting up ClientCredentialsAccessTokenHelper with ClientCredentials(oidc_issuer='https://oidc.test', client_id='client123')"
        )


class TestWorkloadIdentityAccessTokenHelper:
    TOKEN_URL = "https://login.test/tenant-1/oauth2/v2.0/token"

    @pytest.fixture
    def token_file(self, tmp_path):
        path = tmp_path / "azure-identity-token"
        path.write_text("service-account-token-1\n")
        return path

    @pytest.fixture
    def credentials(self, token_file) -> WorkloadIdentityCredentials:
        return WorkloadIdentityCredentials(
            tenant_id="tenant-1",
            client_id="caller-app",
            scope="api://registry/.default",
            token_file=str(token_file),
            authority_host="https://login.test/",
        )

    @pytest.fixture
    def token_endpoint(self, requests_mock):
        tokens = iter(f"access-token-{i}" for i in range(1, 10))
        return requests_mock.post(
            self.TOKEN_URL,
            json=lambda request, context: {
                "token_type": "Bearer",
                "access_token": next(tokens),
                "expires_in": 3600,
            },
        )

    def test_basic(self, credentials, token_endpoint):
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)
        assert helper.get_access_token() == "access-token-1"
        assert token_endpoint.call_count == 1
        assert urllib.parse.parse_qs(token_endpoint.last_request.text) == {
            "grant_type": ["client_credentials"],
            "client_id": ["caller-app"],
            "scope": ["api://registry/.default"],
            "client_assertion_type": ["urn:ietf:params:oauth:client-assertion-type:jwt-bearer"],
            "client_assertion": ["service-account-token-1"],
        }

    def test_default_authority_host(self, token_file, requests_mock):
        credentials = WorkloadIdentityCredentials(
            tenant_id="tenant-1", client_id="caller-app", scope="api://registry/.default", token_file=str(token_file)
        )
        endpoint = requests_mock.post(
            "https://login.microsoftonline.com/tenant-1/oauth2/v2.0/token",
            json={"token_type": "Bearer", "access_token": "access-token", "expires_in": 3600},
        )
        assert ClientCredentialsAccessTokenHelper(credentials=credentials).get_access_token() == "access-token"
        assert endpoint.call_count == 1

    def test_caching_and_token_file_rotation(self, credentials, token_file, token_endpoint):
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)
        assert helper.get_access_token() == "access-token-1"
        assert helper.get_access_token() == "access-token-1"
        assert token_endpoint.call_count == 1

        # The kubelet rotates the projected service account token: the new one must be used.
        token_file.write_text("service-account-token-2")
        helper.invalidate_cache()
        assert helper.get_access_token() == "access-token-2"
        assert urllib.parse.parse_qs(token_endpoint.last_request.text)["client_assertion"] == [
            "service-account-token-2"
        ]

    def test_expiry(self, credentials, token_endpoint):
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)
        with time_machine.travel("2026-01-01T00:00:00Z", tick=False) as traveller:
            assert helper.get_access_token() == "access-token-1"
            traveller.shift(30 * 60)
            assert helper.get_access_token() == "access-token-1"
            # expires_in 3600 minus the default 300s expiration buffer
            traveller.shift(26 * 60)
            assert helper.get_access_token() == "access-token-2"

    def test_error(self, credentials, requests_mock):
        requests_mock.post(
            self.TOKEN_URL,
            status_code=401,
            json={
                "error": "invalid_client",
                "error_description": "AADSTS70025: The client has no configured federated identity credentials.\r\nTrace ID: x",
            },
        )
        helper = ClientCredentialsAccessTokenHelper(credentials=credentials)
        with pytest.raises(OidcException, match="caller-app.*invalid_client: AADSTS70025") as exc_info:
            helper.get_access_token()
        assert "service-account-token" not in str(exc_info.value)
        assert "Trace ID" not in str(exc_info.value)
