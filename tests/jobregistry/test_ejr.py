from datetime import datetime

import pytest

from openeo_driver.config import OpenEoBackendConfig
from openeo_driver.constants import JOB_STATUS
from openeo_driver.jobregistry.ejr import (
    EjrError,
    build_elastic_job_registry,
    ejr_job_info_to_metadata,
    get_ejr_credentials_from_env,
)
from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry
from openeo_driver.jobregistry.ejr_api_v2 import ElasticJobRegistryV2
from openeo_driver.testing import config_overrides
from openeo_driver.util.auth import ClientAssertionCredentials

API = "https://ejr.test"


def test_get_ejr_credentials_from_env_legacy(monkeypatch):
    monkeypatch.setenv("OPENEO_EJR_OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_ID", "c-9876")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_SECRET", "!@#$%%")
    creds = get_ejr_credentials_from_env()
    assert creds == ("https://id.example", "c-9876", "!@#$%%")


def test_get_ejr_credentials_from_env_compact(monkeypatch):
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_CREDENTIALS", "c-534:!f00ba>@https://id2.example")
    creds = get_ejr_credentials_from_env()
    assert creds == ("https://id2.example", "c-534", "!f00ba>")


def test_get_ejr_credentials_from_env_both(monkeypatch):
    monkeypatch.setenv("OPENEO_EJR_OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_ID", "c-9876")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_SECRET", "!@#$%%")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_CREDENTIALS", "c-534:!f00ba>@https://id2.example")
    creds = get_ejr_credentials_from_env()
    assert creds == ("https://id2.example", "c-534", "!f00ba>")


def test_get_ejr_credentials_from_env_strictness_legacy(monkeypatch):
    monkeypatch.setenv("OPENEO_EJR_OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_ID", "c-9876")
    with pytest.raises(
        EjrError,
        match="Failed building ClientCredentials from env: missing {'OPENEO_EJR_OIDC_CLIENT_SECRET'}",
    ):
        _ = get_ejr_credentials_from_env()
    creds = get_ejr_credentials_from_env(strict=False)
    assert creds is None


def test_get_ejr_credentials_from_env_strictness_compact(monkeypatch):
    monkeypatch.setenv("OPENEO_EJR_OIDC_CLIENT_CREDENTIALS", "c-534@https://id2.example")
    with pytest.raises(ValueError, match="Failed parsing ClientCredentials from credentials string"):
        _ = get_ejr_credentials_from_env()
    creds = get_ejr_credentials_from_env(strict=False)
    assert creds is None


CLIENT_ASSERTION_ENV = {
    "OPENEO_EJR_OIDC_TOKEN_URL": "https://login.test/tenant-1/oauth2/v2.0/token",
    "OPENEO_EJR_OIDC_CLIENT_ID": "caller-app",
    "OPENEO_EJR_OIDC_SCOPE": "api://registry/.default",
    "OPENEO_EJR_OIDC_CLIENT_ASSERTION_FILE": "/var/run/secrets/tokens/identity-token",
}


def test_get_ejr_credentials_from_env_client_assertion():
    creds = get_ejr_credentials_from_env(CLIENT_ASSERTION_ENV)
    assert creds == ClientAssertionCredentials(
        token_url="https://login.test/tenant-1/oauth2/v2.0/token",
        client_id="caller-app",
        scope="api://registry/.default",
        assertion_file="/var/run/secrets/tokens/identity-token",
    )


def test_get_ejr_credentials_from_env_client_assertion_precedence():
    env = dict(
        CLIENT_ASSERTION_ENV,
        OPENEO_EJR_OIDC_ISSUER="https://id.example",
        OPENEO_EJR_OIDC_CLIENT_SECRET="!@#$%%",
    )
    assert isinstance(get_ejr_credentials_from_env(env), ClientAssertionCredentials)


def test_get_ejr_credentials_from_env_strictness_client_assertion():
    omitted = {"OPENEO_EJR_OIDC_TOKEN_URL", "OPENEO_EJR_OIDC_SCOPE"}
    env = {k: v for k, v in CLIENT_ASSERTION_ENV.items() if k not in omitted}
    with pytest.raises(
        EjrError,
        match=r"Failed building ClientAssertionCredentials from env: missing \['OPENEO_EJR_OIDC_TOKEN_URL', 'OPENEO_EJR_OIDC_SCOPE'\]",
    ):
        _ = get_ejr_credentials_from_env(env)
    assert get_ejr_credentials_from_env(env, strict=False) is None


def test_ejr_job_info_to_metadata():
    job_info = {
        "job_id": "j-123",
        "status": "running",
        "queued": "2025-01-01T09:01:00Z",
        "started": "2025-01-01T09:12:00Z",
        "unpublished": "2025-02-01T00:00:00Z",
        "results_metadata_uri": "s3://bucket/path/to/job_metadata.json",
    }

    metadata = ejr_job_info_to_metadata(job_info)
    assert metadata.status == JOB_STATUS.RUNNING
    assert metadata.queued == datetime(2025, 1, 1, 9, 1)
    assert metadata.started == datetime(2025, 1, 1, 9, 12)
    assert metadata.unpublished == datetime(2025, 2, 1)


class TestApiVersionSelection:
    def test_default_is_v1(self):
        registry = build_elastic_job_registry(api_url=API, backend_id="unittests")
        assert type(registry) is ElasticJobRegistry

    @pytest.mark.parametrize(
        ["api_version", "expected"],
        [("v1", ElasticJobRegistry), ("v2", ElasticJobRegistryV2)],
    )
    def test_explicit_version(self, api_version, expected):
        registry = build_elastic_job_registry(api_url=API, backend_id="unittests", api_version=api_version)
        assert type(registry) is expected

    def test_opt_in_through_config(self):
        with config_overrides(ejr_api_version="v2"):
            assert type(build_elastic_job_registry(api_url=API, backend_id="unittests")) is ElasticJobRegistryV2
            # Explicit argument takes precedence over config
            assert type(build_elastic_job_registry(api_url=API, backend_id="u", api_version="v1")) is ElasticJobRegistry

    def test_kwargs_are_passed(self):
        registry = build_elastic_job_registry(
            api_url=API, backend_id="unittests", api_version="v2", preserialize_process=True
        )
        assert registry._preserialize_process is True
        assert registry.backend_id == "unittests"

    def test_invalid_version(self):
        with pytest.raises(ValueError, match="Unsupported EJR API version 'v3'"):
            build_elastic_job_registry(api_url=API, backend_id="unittests", api_version="v3")

    def test_invalid_config_version(self):
        with pytest.raises(ValueError):
            OpenEoBackendConfig(ejr_api_version="v3")
