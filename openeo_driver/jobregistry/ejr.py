"""Common Elastic Job Registry (EJR) components and client factory."""

from __future__ import annotations

import datetime
import logging
import os
import typing
from typing import Optional, Union

import requests
from openeo.util import rfc3339

from openeo_driver.backend import BatchJobMetadata
from openeo_driver.config import get_backend_config
from openeo_driver.jobregistry.common import JobDict
from openeo_driver.util.auth import (
    ClientAssertionCredentials,
    ClientCredentials,
)

if typing.TYPE_CHECKING:
    from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry

_log = logging.getLogger(__name__)


def ejr_job_info_to_metadata(job_info: JobDict, full: bool = True) -> BatchJobMetadata:
    """Convert job info dict (from JobRegistryInterface) to BatchJobMetadata"""
    # TODO: make this a classmethod in a more appropriate place, e.g. JobRegistryInterface?

    def map_safe(prop: str, f):
        value = job_info.get(prop)
        return f(value) if value else None

    def get_results_metadata(result_metadata_prop: str):
        return job_info.get("results_metadata", {}).get(result_metadata_prop)

    def map_results_metadata_safe(result_metadata_prop: str, f):
        value = get_results_metadata(result_metadata_prop)
        return f(value) if value is not None else None

    return BatchJobMetadata(
        id=job_info["job_id"],
        status=job_info["status"],
        created=map_safe("created", rfc3339.parse_datetime),
        process=job_info.get("process") if full else None,
        job_options=job_info.get("job_options") if full else None,
        title=job_info.get("title"),
        description=job_info.get("description"),
        updated=map_safe("updated", rfc3339.parse_datetime),
        queued=map_safe("queued", rfc3339.parse_datetime),
        started=map_safe("started", rfc3339.parse_datetime),
        finished=map_safe("finished", rfc3339.parse_datetime),
        unpublished=map_safe("unpublished", rfc3339.parse_datetime),
        memory_time_megabyte=map_safe(
            "memory_time_megabyte_seconds", lambda seconds: datetime.timedelta(seconds=seconds)
        ),
        cpu_time=map_safe("cpu_time_seconds", lambda seconds: datetime.timedelta(seconds=seconds)),
        geometry=get_results_metadata("geometry"),
        bbox=get_results_metadata("bbox"),
        start_datetime=map_results_metadata_safe("start_datetime", rfc3339.parse_datetime),
        end_datetime=map_results_metadata_safe("end_datetime", rfc3339.parse_datetime),
        instruments=get_results_metadata("instruments"),
        epsg=get_results_metadata("epsg"),
        links=get_results_metadata("links"),
        usage=job_info.get("usage"),
        costs=job_info.get("costs"),
        proj_shape=get_results_metadata("proj:shape"),
        proj_bbox=get_results_metadata("proj:bbox"),
    )


class EjrError(Exception):
    """Elastic Job Registry error (base class)."""

    pass


class EjrApiError(EjrError):
    """Generic error when trying/doing an EJR API request."""

    pass


class EjrApiResponseError(EjrApiError):
    """Error deducted from EJR API response"""

    def __init__(self, msg: str, status_code: Optional[int]):
        super().__init__(msg)
        self.status_code = status_code

    @classmethod
    def from_response(cls, response: requests.Response) -> EjrApiResponseError:
        request = response.request
        return cls(
            msg=f"Error communicating with the openEO job database system."
            + f" For transient errors it might be enough to retry."
            + f" Details: {response.status_code} {response.reason!r} on `{request.method} {request.url}`: {response.text}",
            status_code=response.status_code,
        )


def get_ejr_credentials_from_env(
    env: Optional[typing.Mapping] = None, *, strict: bool = True
) -> Union[ClientCredentials, ClientAssertionCredentials, None]:
    # TODO only really used in openeo-geopyspark-driver atm
    # TODO Generalize this functionality (map env vars to NamedTuple) in some way?
    env = env or os.environ

    if env.get("OPENEO_EJR_OIDC_CLIENT_ASSERTION_FILE"):
        # Provider-specific details (e.g. the token URL of a cloud provider's workload identity setup)
        # are supplied by the deployment through these env vars.
        env_var_mapping = {
            "token_url": "OPENEO_EJR_OIDC_TOKEN_URL",
            "client_id": "OPENEO_EJR_OIDC_CLIENT_ID",
            "scope": "OPENEO_EJR_OIDC_SCOPE",
            "assertion_file": "OPENEO_EJR_OIDC_CLIENT_ASSERTION_FILE",
        }
        missing = [e for e in env_var_mapping.values() if not env.get(e)]
        if missing:
            if strict:
                raise EjrError(f"Failed building {ClientAssertionCredentials.__name__} from env: missing {missing!r}")
        else:
            _log.debug("Got EJR credentials from env vars (client assertion style)")
            return ClientAssertionCredentials(**{a: env[e] for a, e in env_var_mapping.items()})

    if os.environ.get("OPENEO_EJR_OIDC_CLIENT_CREDENTIALS"):
        creds = ClientCredentials.from_credentials_string(
            os.environ["OPENEO_EJR_OIDC_CLIENT_CREDENTIALS"], strict=strict
        )
        if creds:
            _log.debug("Got EJR credentials from env var (compact style)")
            return creds

    # TODO: deprecate this legacy code path
    env_var_mapping = {
        "oidc_issuer": "OPENEO_EJR_OIDC_ISSUER",
        "client_id": "OPENEO_EJR_OIDC_CLIENT_ID",
        "client_secret": "OPENEO_EJR_OIDC_CLIENT_SECRET",
    }
    try:
        kwargs = {a: env[e] for a, e in env_var_mapping.items()}
    except KeyError:
        if strict:
            missing = set(env_var_mapping.values()).difference(env.keys())
            raise EjrError(f"Failed building {ClientCredentials.__name__} from env: missing {missing!r}") from None
    else:
        _log.debug("Got EJR credentials from env vars (legacy style)")
        return ClientCredentials(**kwargs)


EJR_API_VERSIONS = ("v1", "v2")


def build_elastic_job_registry(
    api_url: str,
    backend_id: Optional[str] = None,
    *,
    api_version: Optional[str] = None,
    **kwargs,
) -> ElasticJobRegistry:
    """
    Build an EJR client, using the legacy v1 API unless v2 is explicitly opted in.

    :param api_version: "v1" (legacy EJR API) or "v2" (opt-in jobs-v2 API).
        When not specified, the `ejr_api_version` backend config setting is used,
        which defaults to "v1".

    Additional keyword arguments are passed to the client constructor.
    """
    # Local imports to avoid circular imports (the client modules build on this module)
    from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry
    from openeo_driver.jobregistry.ejr_api_v2 import ElasticJobRegistryV2

    if api_version is None:
        api_version = get_backend_config().ejr_api_version
    if api_version == "v1":
        return ElasticJobRegistry(api_url=api_url, backend_id=backend_id, **kwargs)
    elif api_version == "v2":
        return ElasticJobRegistryV2(api_url=api_url, backend_id=backend_id, **kwargs)
    else:
        raise ValueError(f"Unsupported EJR API version {api_version!r}, expected one of {EJR_API_VERSIONS}")
