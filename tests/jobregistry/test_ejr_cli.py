import argparse
import shlex
from unittest import mock

import pytest
from openeo.rest.auth.testing import OidcMock

from openeo_driver.jobregistry.ejr import build_elastic_job_registry
from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry
from openeo_driver.jobregistry.ejr_api_v2 import ElasticJobRegistryV2
from openeo_driver.jobregistry.ejr_cli import CliApp
from openeo_driver.util.auth import ClientCredentials

API = "https://ejr.test"
JOBS = API + "/v2/jobs"
ETAG = '"' + "a" * 64 + '"'
JOB = {"job_id": "j-123", "backend_id": "unittests", "user_id": "john", "status": "created"}
CONTINUATION = {
    "as_of": "2026-01-01T00:00:00Z",
    "fingerprint": "a" * 64,
    "position": {"created": 1767225600000, "job_id": "j-123"},
}


@pytest.fixture
def oidc_mock(requests_mock):
    return OidcMock(
        requests_mock=requests_mock,
        oidc_issuer="https://oidc.test",
        expected_grant_type="client_credentials",
        expected_client_id="ejrclient",
        expected_fields={"client_secret": "secret", "scope": "openid"},
    )


@pytest.fixture
def ejr(oidc_mock, requests_mock):
    requests_mock.get(JOBS + "/j-123", json=JOB, headers={"ETag": ETAG})
    registry = ElasticJobRegistryV2(api_url=API, backend_id="unittests")
    registry.setup_auth_oidc_client_credentials(ClientCredentials("https://oidc.test", "ejrclient", "secret"))
    return registry


@pytest.mark.parametrize(
    ["environ", "expected"],
    [
        ({}, ElasticJobRegistry),
        ({"OPENEO_EJR_API_VERSION": ""}, ElasticJobRegistry),
        ({"OPENEO_EJR_API_VERSION": "v1"}, ElasticJobRegistry),
        ({"OPENEO_EJR_API_VERSION": "v2"}, ElasticJobRegistryV2),
    ],
)
def test_api_version_selection(environ, expected):
    app = CliApp(environ={"OPENEO_EJR_API": API, **environ})
    registry = app._get_job_registry(
        setup_auth=False, cli_args=argparse.Namespace(backend_id="unittests", show_curl=False)
    )
    assert type(registry) is expected


class TestCliListUser:
    def _run(self, registry, *args):
        app = CliApp(environ={})
        with mock.patch("sys.argv", ["jobregistry", "list-user", "john", *args]):
            with mock.patch.object(app, "_get_job_registry", return_value=registry):
                app.main()

    def test_next_page_with_printed_cursor(self, requests_mock, ejr, capsys):
        listing = requests_mock.post(
            JOBS + "/user",
            [{"json": {"jobs": [JOB], "next_page": CONTINUATION}}, {"json": {"jobs": [], "next_page": None}}],
        )
        self._run(ejr, "--limit", "1")
        (line,) = [l for l in capsys.readouterr().out.splitlines() if l.startswith("Next page: ")]
        self._run(ejr, *shlex.split(line[len("Next page: ") :]))
        assert listing.last_request.json()["next_page"] == CONTINUATION
        assert "Next page: " not in capsys.readouterr().out

    @pytest.mark.parametrize(
        ["api_version", "args", "message"],
        [
            ("v2", ["--limit", "10", "--page", "1"], "--page is not supported"),
            ("v2", ["--cursor", "{}"], "--cursor requires --limit"),
            ("v1", ["--limit", "10", "--cursor", "{}"], "--cursor is not supported"),
            ("v1", ["--page", "1"], "--page requires --limit"),
        ],
    )
    def test_invalid_pagination_options(self, api_version, args, message):
        registry = build_elastic_job_registry(api_url=API, backend_id="unittests", api_version=api_version)
        with pytest.raises(ValueError, match=message):
            self._run(registry, *args)

    def test_v1_page(self, requests_mock, oidc_mock):
        search = requests_mock.post(API + "/jobs/search/paginated", json={"jobs": [], "pagination": {}})
        registry = ElasticJobRegistry(api_url=API, backend_id="unittests")
        registry.setup_auth_oidc_client_credentials(ClientCredentials("https://oidc.test", "ejrclient", "secret"))
        self._run(registry, "--limit", "10", "--page", "2")
        assert search.last_request.qs["page"] == ["2"]
