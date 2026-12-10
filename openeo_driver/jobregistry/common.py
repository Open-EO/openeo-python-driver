"""General (non-EJR specific) job registry components."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional, Union

from openeo_driver.backend import JobListing
from openeo_driver.utils import generate_unique_id


class DEPENDENCY_STATUS:
    """
    Container of dependency status constants
    """

    # TODO #153: this is specific for SentinelHub batch process tracking in openeo-geopyspark-driver.
    #   Can this be moved there?

    AWAITING = "awaiting"
    AVAILABLE = "available"
    AWAITING_RETRY = "awaiting_retry"
    ERROR = "error"


# Just a type alias for now
JobDict = Dict[str, Any]


class JobRegistryInterface:
    """Base interface for job registries"""

    @staticmethod
    def generate_job_id() -> str:
        return generate_unique_id(prefix="j")

    def create_job(
        self,
        *,
        process: dict,
        user_id: str,
        job_id: Optional[str] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
        parent_id: Optional[str] = None,
        api_version: Optional[str] = None,
        job_options: Optional[dict] = None,
    ) -> JobDict:
        raise NotImplementedError

    def get_job(self, job_id: str, *, user_id: Optional[str] = None) -> JobDict:
        raise NotImplementedError

    def delete_job(self, job_id: str, *, user_id: Optional[str] = None, verify_deletion: bool = True) -> None:
        raise NotImplementedError

    def set_status(
        self,
        job_id: str,
        *,
        user_id: Optional[str] = None,
        status: str,
        updated: Optional[str] = None,
        started: Optional[str] = None,
        finished: Optional[str] = None,
        infra_id: Optional[str] = None,
    ) -> None:
        raise NotImplementedError

    def set_dependencies(
        self, job_id: str, *, user_id: Optional[str] = None, dependencies: List[Dict[str, str]]
    ) -> None:
        raise NotImplementedError

    def remove_dependencies(self, job_id: str, *, user_id: Optional[str] = None) -> None:
        raise NotImplementedError

    def set_dependency_status(self, job_id: str, *, user_id: Optional[str] = None, dependency_status: str) -> None:
        raise NotImplementedError

    def set_dependency_usage(self, job_id: str, *, user_id: Optional[str] = None, dependency_usage: Decimal) -> None:
        raise NotImplementedError

    def set_proxy_user(self, job_id: str, *, user_id: Optional[str] = None, proxy_user: str) -> None:
        # TODO #275 this "proxy_user" is a pretty implementation (YARN/VITO) specific field. Generalize this in some way?
        raise NotImplementedError

    def set_application_id(self, job_id: str, *, user_id: Optional[str] = None, application_id: str) -> None:
        raise NotImplementedError

    # TODO: improve name?
    def set_results_metadata(
        self,
        job_id: str,
        *,
        user_id: Optional[str] = None,
        costs: Optional[float],
        usage: dict,
        results_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        raise NotImplementedError

    def set_results_metadata_uri(
        self, job_id: str, *, user_id: Optional[str] = None, results_metadata_uri: str
    ) -> None:
        raise NotImplementedError

    def list_user_jobs(
        self,
        user_id: str,
        *,
        fields: Optional[List[str]] = None,
        limit: Optional[int] = None,
        request_parameters: Optional[dict] = None,
        # TODO #332 settle on returning just `JobListing` and eliminate other options/code paths.
    ) -> Union[JobListing, List[JobDict]]:
        """
        List all jobs of a user

        :param user_id: user id of user to list jobs for
        :param fields: job metadata fields that should be included in result

        :return: list of job metadata dictionaries
            The "process" field should not be included
        """
        raise NotImplementedError

    def list_active_jobs(
        self,
        *,
        fields: Optional[List[str]] = None,
        max_age: Optional[int] = None,
        max_updated_ago: Optional[int] = None,
        require_application_id: bool = False,
        infra_id: Optional[str] = None,
    ) -> List[JobDict]:
        """
        List active jobs (created, queued, running)

        :param fields: job metadata fields that should be included in result
        :param max_age: (optional) only return jobs created at most `max_age` days ago
        :param max_updated_ago: (optional) only return jobs `updated` at most `max_updated_ago` days ago
        :param require_application_id: whether to only return jobs with an application_id
        :param infra_id: whether to only return jobs which ran on specific infra
        """
        # TODO: option for job metadata fields that should be included in result
        raise NotImplementedError
