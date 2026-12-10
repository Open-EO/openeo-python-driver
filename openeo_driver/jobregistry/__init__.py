"""
Job registry components, e.g. clients for the Elastic Job Registry (EJR).

Re-exports the public API, so that it is available directly from `openeo_driver.jobregistry`.
"""

# TODO: get rid of these unnecessary openeo_driver.constants re-imports
from openeo_driver.constants import JOB_STATUS, PARTIAL_JOB_STATUS

from openeo_driver.jobregistry.common import (
    DEPENDENCY_STATUS,
    JobDict,
    JobRegistryInterface,
)
from openeo_driver.jobregistry.ejr import (
    EJR_API_VERSIONS,
    EjrApiError,
    EjrApiResponseError,
    EjrError,
    build_elastic_job_registry,
    ejr_job_info_to_metadata,
    get_ejr_credentials_from_env,
)
from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry
from openeo_driver.jobregistry.ejr_api_v2 import ElasticJobRegistryV2

__all__ = [
    "JOB_STATUS",
    "PARTIAL_JOB_STATUS",
    "DEPENDENCY_STATUS",
    "JobDict",
    "JobRegistryInterface",
    "ejr_job_info_to_metadata",
    "EjrError",
    "EjrApiError",
    "EjrApiResponseError",
    "get_ejr_credentials_from_env",
    "ElasticJobRegistry",
    "ElasticJobRegistryV2",
    "EJR_API_VERSIONS",
    "build_elastic_job_registry",
]
