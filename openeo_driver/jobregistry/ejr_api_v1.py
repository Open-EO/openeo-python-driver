"""Job registry client for the legacy EJR (v1) API."""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import shlex
import time
import urllib.parse
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Union

import requests
import reretry
from openeo.util import TimingLogger, dict_no_none, repr_truncate, rfc3339, url_join

import openeo_driver._version
from openeo_driver.backend import JobListing
from openeo_driver.config import get_backend_config
from openeo_driver.constants import JOB_STATUS
from openeo_driver.errors import InternalException, JobNotFoundException
from openeo_driver.jobregistry.common import JobDict, JobRegistryInterface
from openeo_driver.jobregistry.ejr import EjrApiError, EjrApiResponseError, ejr_job_info_to_metadata
from openeo_driver.util.auth import (
    ClientAssertionCredentials,
    ClientCredentials,
    ClientCredentialsAccessTokenHelper,
)
from openeo_driver.util.logging import ExtraLoggingFilter

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _PaginatedSearchResult:
    jobs: List[JobDict]
    next_page: Union[int, None]


class ElasticJobRegistry(JobRegistryInterface):
    """
    (Base)class to manage storage of batch job metadata
    using the Job Registry Elastic API (openeo-job-tracker-elastic-api)
    """

    _REQUEST_TIMEOUT = 20

    # Request parameter used for page in pagination (e.g. of user job listings)
    PAGINATION_URL_PARAM = "page"

    def __init__(
        self,
        api_url: str,
        backend_id: Optional[str] = None,
        *,
        session: Optional[requests.Session] = None,
        preserialize_process: bool = False,
        _debug_show_curl: bool = False,
    ):
        if not api_url:
            raise ValueError(api_url)

        _log.debug(f"Creating ElasticJobRegistry with {backend_id=} and {api_url=} ({preserialize_process=})")
        self._backend_id: Optional[str] = backend_id
        self._api_url = api_url
        self._access_token_helper = ClientCredentialsAccessTokenHelper(session=session, default_ttl=45 * 60)

        if session:
            self._session = session
        else:
            self._session = requests.Session()
            self._set_user_agent()

        self._preserialize_process = bool(preserialize_process)
        self._debug_show_curl = _debug_show_curl

    def _set_user_agent(self):
        user_agent = f"openeo_driver-{openeo_driver._version.__version__}/{self.__class__.__name__}"
        if self._backend_id:
            user_agent += f"/{self._backend_id}"
        self._session.headers["User-Agent"] = user_agent

    @property
    def backend_id(self) -> str:
        assert self._backend_id
        return self._backend_id

    def _jobs_path(self, job_id: Optional[str] = None) -> str:
        """Path of the jobs collection, or of a single job."""
        path = "/jobs"
        if job_id is not None:
            path += f"/{job_id}"
        return path

    def setup_auth_oidc_client_credentials(
        self, credentials: Union[ClientCredentials, ClientAssertionCredentials]
    ) -> None:
        """Set up OAuth client credentials authentication (with client secret or JWT client assertion)."""
        # TODO: just move this to __init__ instead of requiring this additional setup method?
        self._access_token_helper.setup_credentials(credentials)

    def _do_request(
        self,
        method: str,
        path: str,
        *,
        json: Union[dict, list, None] = None,
        params: Optional[dict] = None,
        use_auth: bool = True,
        expected_status: int = 200,
        log_response_errors: bool = True,
        retry: bool = False,
    ) -> Union[dict, list, None]:
        """Do an HTTP request to Elastic Job Tracker service."""
        with TimingLogger(logger=_log.debug, title=f"EJR Request `{method} {path}`"):
            headers = {}
            if use_auth:
                access_token = self._access_token_helper.get_access_token()
                headers["Authorization"] = f"Bearer {access_token}"

            url = url_join(self._api_url, path)
            _log.debug(f"Doing EJR request `{method} {url}` {params=} {headers.keys()=}")
            if self._debug_show_curl:
                curl_command = self._as_curl(method=method, url=url, params=params, data=json, headers=headers)
                _log.debug(f"Equivalent curl command: {curl_command}")
            try:
                do_request = lambda: self._session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json,
                    headers=headers,
                    timeout=self._REQUEST_TIMEOUT,
                )
                if retry:
                    response = reretry.retry_call(
                        do_request,
                        exceptions=requests.exceptions.RequestException,
                        logger=_log,
                        **get_backend_config().ejr_retry_settings,
                    )
                else:
                    response = do_request()

                if response.status_code == 401 and use_auth:
                    # Cached token was likely invalidated server-side; discard it and retry once with a fresh token.
                    _log.warning("EJR request got 401; invalidating token cache and retrying with fresh token")
                    self._access_token_helper.invalidate_cache()
                    headers["Authorization"] = f"Bearer {self._access_token_helper.get_access_token()}"
                    response = do_request()
            except Exception as e:
                _log.exception(f"Failed to do EJR API request `{method} {url}`: {e!r}")
                raise EjrApiError(f"Failed to do EJR API request `{method} {url}`") from e
            _log.debug(f"EJR response on `{method} {path}`: {response.status_code!r}")
            if expected_status and response.status_code != expected_status:
                exc = EjrApiResponseError.from_response(response=response)
                if log_response_errors:
                    _log.error(str(exc))
                raise exc
            else:
                response.raise_for_status()

            if response.content:
                return response.json()

    def _as_curl(self, method: str, url: str, *, params: Optional[dict] = None, data: dict, headers: dict):
        cmd = ["curl", "-i", "-X", method.upper()]
        cmd += ["-H", "Content-Type: application/json"]
        for k, v in headers.items():
            cmd += ["-H", f"{k}: {v}"]
        cmd += ["--data", json.dumps(data, separators=(",", ":"))]
        if params:
            url += "?" + urllib.parse.urlencode(params)
        cmd += [url]
        return " ".join(shlex.quote(c) for c in cmd)

    def health_check(self, use_auth: bool = True, log: bool = True) -> dict:
        response = self._do_request("GET", "/health", use_auth=use_auth)
        if log:
            _log.info(f"EJR health check {response}")
        return response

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
        """
        Store/Initialize a new job
        """
        if not job_id:
            job_id = self.generate_job_id()
        created = rfc3339.now_utc()

        if self._preserialize_process:
            process = self._preserialize(process)

        job_data = {
            # Essential identifiers
            "backend_id": self.backend_id,
            "user_id": user_id,
            "job_id": job_id,
            # Essential job creation fields (as defined by openEO API)
            "process": process,
            "title": title,
            "description": description,
            # TODO: fields plan, budget?
            # Initialize essential status fields (as defined by openEO API)
            "status": JOB_STATUS.CREATED,
            "created": created,
            "updated": created,
            # TODO: costs and usage?
            # job options: important, but not standardized (yet?)
            "job_options": job_options,
            # various internal/optional housekeeping fields
            "parent_id": parent_id,
            "application_id": None,
            "api_version": api_version,
            # TODO: additional technical metadata, see https://github.com/Open-EO/openeo-api/issues/472
        }
        with ExtraLoggingFilter.with_extra_logging(job_id=job_id):
            _log.info(f"EJR creating {job_id=} {created=}")
            result = self._do_request("POST", self._jobs_path(), json=job_data, expected_status=201)
            return result

    def _preserialize(self, data: dict) -> str:
        """Preserialize given data structure to a string"""
        # TODO: additional processing: e.g. compression+base64 when dump is too large in some sense?
        return json.dumps(obj=data, separators=(",", ":"))

    def _postdeserialize(self, data: Union[dict, str]) -> dict:
        """Handle additional (pre)serialization of the data (if any)."""
        if isinstance(data, str) and data.startswith("{"):
            data = json.loads(data)
        return data

    def get_job(self, job_id: str, *, user_id: Optional[str] = None) -> JobDict:
        return self._get_job(job_id=job_id, user_id=user_id)

    def _get_job(self, job_id: str, *, user_id: Optional[str] = None, fields: Optional[List[str]] = None) -> JobDict:
        with ExtraLoggingFilter.with_extra_logging(job_id=job_id, user_id=user_id):
            _log.debug(f"EJR get job data {job_id=} {user_id=}")

            filters = [
                {"term": {"backend_id": self.backend_id}},
                {"term": {"job_id": job_id}},
            ]
            if user_id is not None:
                filters.append({"term": {"user_id": user_id}})

            query = {"bool": {"filter": filters}}

            # Return full document, by default
            jobs = self._search(query=query, fields=fields or ["*"])
            if len(jobs) == 1:
                job = jobs[0]
                assert job["job_id"] == job_id, f"{job['job_id']=} != {job_id=}"
                assert user_id is None or job["user_id"] == user_id, f"{job['user_id']=} != {user_id=}"
                if "process" in job:
                    job["process"] = self._postdeserialize(job["process"])
                return job
            elif len(jobs) == 0:
                _log.warning(f"Found no jobs for {job_id=} {user_id=}")
                raise JobNotFoundException(job_id=job_id)
            else:
                summary = [{k: j.get(k) for k in ["user_id", "created"]} for j in jobs]
                _log.error(
                    f"Found multiple ({len(jobs)}) jobs for {job_id=} {user_id=}: {repr_truncate(summary, width=200)}"
                )
                raise InternalException(message=f"Found {len(jobs)} jobs for {job_id=} {user_id=}")

    def delete_job(self, job_id: str, *, user_id: Optional[str] = None, verify_deletion: bool = True) -> None:
        with ExtraLoggingFilter.with_extra_logging(job_id=job_id, user_id=user_id):
            try:
                self._get_job(job_id=job_id, user_id=user_id, fields=["job_id"])  # assert own job
                self._do_request(method="DELETE", path=self._jobs_path(job_id), log_response_errors=False)
                _log.info(f"EJR deleted {job_id=}")
            except EjrApiResponseError as e:
                if e.status_code == 404:
                    raise JobNotFoundException(job_id=job_id) from e
                raise e
            if verify_deletion:
                self._verify_job_existence(job_id=job_id, user_id=user_id, exists=False)

    def _verify_job_existence(
        self,
        job_id: str,
        user_id: Optional[str] = None,
        exists: bool = True,
        backoffs: Sequence[float] = (0, 0.1, 1.0, 5.0),
    ):
        """
        Verify that EJR committed the job creation/deletion
        :param job_id: job id
        :param exists: whether the job should exist (after creation) or not exist (after deletion)
        :return:
        """
        if not backoffs:
            return
        for backoff in backoffs:
            _log.debug(f"_verify_job_existence {job_id=} {user_id=} {exists=} {backoff=}")
            time.sleep(backoff)
            try:
                self._get_job(job_id=job_id, user_id=user_id, fields=["job_id"])
                if exists:
                    return
            except JobNotFoundException:
                if not exists:
                    return
            except Exception as e:
                # TODO: fail hard instead of just logging?
                _log.exception(f"Unexpected error while verifying {job_id=} {user_id=} {exists=}: {e=}")
                return
        # TODO: fail hard instead of just logging?
        _log.error(f"Verification of {job_id=} {user_id=} {exists=} unsure after {len(backoffs)} attempts")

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
        data = {
            "status": status,
            "updated": rfc3339.datetime(updated) if updated else rfc3339.now_utc(),
        }
        if infra_id:
            data["infra_id"] = infra_id
        if started:
            data["started"] = rfc3339.datetime(started)
        if finished:
            data["finished"] = rfc3339.datetime(finished)
        self._update(job_id=job_id, data=data)

    def _update(self, job_id: str, data: dict) -> JobDict:
        """Generic update method"""
        with ExtraLoggingFilter.with_extra_logging(job_id=job_id):
            _log.info(f"EJR update {job_id=} {data=}")
            return self._do_request("PATCH", self._jobs_path(job_id), json=data)

    def set_dependencies(
        self, job_id: str, *, user_id: Optional[str] = None, dependencies: List[Dict[str, str]]
    ) -> None:
        self._update(job_id=job_id, data={"dependencies": dependencies})

    def remove_dependencies(self, job_id: str, *, user_id: Optional[str] = None) -> None:
        self._update(job_id=job_id, data={"dependencies": None, "dependency_status": None})

    def set_dependency_status(self, job_id: str, *, user_id: Optional[str] = None, dependency_status: str) -> None:
        self._update(job_id=job_id, data={"dependency_status": dependency_status})

    def set_dependency_usage(self, job_id: str, *, user_id: Optional[str] = None, dependency_usage: Decimal) -> None:
        self._update(job_id=job_id, data={"dependency_usage": str(dependency_usage)})

    def set_proxy_user(self, job_id: str, *, user_id: Optional[str] = None, proxy_user: str) -> None:
        # TODO #275 this "proxy_user" is a pretty implementation (YARN/VITO) specific field. Generalize this in some way?
        self._update(job_id=job_id, data={"proxy_user": proxy_user})

    def set_application_id(self, job_id: str, *, user_id: Optional[str] = None, application_id: str) -> None:
        self._update(job_id=job_id, data={"application_id": application_id})

    def set_results_metadata_uri(
        self, job_id: str, *, user_id: Optional[str] = None, results_metadata_uri: str
    ) -> None:
        self._update(job_id=job_id, data={"results_metadata_uri": results_metadata_uri})

    def _search(self, query: dict, fields: Optional[List[str]] = None) -> List[JobDict]:
        # TODO: sorting, pagination?
        fields = set(fields or [])
        # Make sure to include some basic fields by default
        fields.update(["job_id", "user_id", "created", "status", "updated"])
        body = {
            "query": query,
            "_source": list(fields),
        }
        _log.debug(f"Doing search with query {json.dumps(body)}")
        return self._do_request("POST", self._jobs_path() + "/search", json=body, retry=True)

    def _search_paginated(
        self,
        query: dict,
        *,
        fields: Optional[List[str]] = None,
        page_size: Optional[int] = None,
        page_number: Optional[int] = None,
    ) -> _PaginatedSearchResult:
        fields = set(fields or [])
        # Make sure to include some basic fields by default
        # TODO #332 avoid duplication of this default field set
        fields.update(["job_id", "user_id", "created", "status", "updated"])
        params = {}
        if page_size:
            params["size"] = page_size
        if page_number is not None and page_number >= 0:
            params["page"] = page_number
        body = {
            "query": query,
            "_source": list(fields),
        }
        _log.debug(f"Doing search with query {json.dumps(body)} and {params=}")
        response = self._do_request(
            "POST", self._jobs_path() + "/search/paginated", params=params, json=body, retry=True
        )
        # Response structure:
        #   {
        #       "jobs": [list of job docs],
        #       "pagination": {"previous": {"size": 5, "page": 6}, "next": {"size": 5, "page": 8}}}
        #    }
        next_page_number = self._parse_response_pagination(
            pagination=response.get("pagination"),
            expected_size=page_size,
        )
        return _PaginatedSearchResult(
            jobs=response.get("jobs", []),
            next_page=next_page_number,
        )

    def _parse_response_pagination(self, pagination: Union[dict, None], expected_size: int) -> Union[int, None]:
        """Extract page number from pagination construct"""
        next_page_params = (pagination or {}).get("next")
        if (
            isinstance(next_page_params, dict)
            and "size" in next_page_params
            and next_page_params["size"] == expected_size
            and "page" in next_page_params
        ):
            next_page_number = next_page_params["page"]
        else:
            next_page_number = None
        _log.debug(f"_search_paginated: parsed {next_page_number=} from {pagination=}")
        return next_page_number

    def list_user_jobs(
        self,
        user_id: str,
        *,
        fields: Optional[List[str]] = None,
        limit: Optional[int] = None,
        request_parameters: Optional[dict] = None,
        # TODO #332 settle on returning just `JobListing` and eliminate other options/code paths.
    ) -> Union[JobListing, List[JobDict]]:
        query = {
            "bool": {
                "filter": [
                    {"term": {"backend_id": self.backend_id}},
                    {"term": {"user_id": user_id}},
                ]
            }
        }

        if limit:
            # Do paginated search
            # TODO #332 make this the one and only code path
            page_number = (request_parameters or {}).get(self.PAGINATION_URL_PARAM)
            if page_number is not None:
                page_number = int(page_number)

            data = self._search_paginated(query=query, fields=fields, page_size=limit, page_number=page_number)

            jobs = [ejr_job_info_to_metadata(j, full=False) for j in data.jobs]
            if data.next_page:
                next_parameters = {"limit": limit, self.PAGINATION_URL_PARAM: data.next_page}
            else:
                next_parameters = None
            return JobListing(jobs=jobs, next_parameters=next_parameters)
        else:
            # Deprecated non-paginated search
            # TODO #332 eliminate this code path
            return self._search(query=query, fields=fields)

    def list_active_jobs(
        self,
        *,
        fields: Optional[List[str]] = None,
        max_age: Optional[int] = None,
        max_updated_ago: Optional[int] = None,
        require_application_id: bool = False,
        infra_id: Optional[str] = None,
    ) -> List[JobDict]:
        active = [JOB_STATUS.CREATED, JOB_STATUS.QUEUED, JOB_STATUS.RUNNING]
        query = {
            "bool": {
                "filter": [
                    {"term": {"backend_id": self.backend_id}},
                    {"terms": {"status": active}},
                ]
            },
        }
        if infra_id:
            query["bool"]["filter"].append({"term": {"infra_id": infra_id}})
        if max_age:
            query["bool"]["filter"].append({"range": {"created": {"gte": f"now-{max_age}d"}}})
        if max_updated_ago:
            query["bool"]["filter"].append({"range": {"updated": {"gte": f"now-{max_updated_ago}d"}}})
        if require_application_id:
            query["bool"]["must"] = {
                # excludes null values as well as property missing altogether
                "exists": {"field": "application_id"}
            }
        return self._search(query=query, fields=fields)

    def set_results_metadata(
        self,
        job_id: str,
        *,
        user_id: Optional[str] = None,
        costs: Optional[float],
        usage: dict,
        results_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        input_pixel = usage.get("input_pixel", {}).get("value", 0.0)
        self._update(
            job_id=job_id,
            data=dict_no_none(
                {
                    "costs": costs,
                    "usage": usage,
                    "input_pixel": input_pixel,
                    "results_metadata": results_metadata,
                }
            ),
        )

    def get_all_started_jobs_before(
        self,
        upper: datetime.datetime,
        user_ids: Optional[List[str]] = None,
        field_whitelist: Optional[List[str]] = None,
        max_count: int = 1000,
    ) -> List[Dict]:
        # Note: this method retrieves all the 'non-deleted' jobs before given upper datetime.
        page_size = min(max_count, 1000)
        query = {
            "bool": {
                "filter": [
                    {"term": {"backend_id": self.backend_id}},
                    {
                        "terms": {
                            "status": [
                                JOB_STATUS.FINISHED,
                                JOB_STATUS.ERROR,
                                JOB_STATUS.CANCELED,
                                JOB_STATUS.RUNNING,
                                JOB_STATUS.QUEUED,
                            ]
                        }
                    },
                    {"bool": {"must_not": [{"term": {"deleted": True}}]}},
                ]
            },
        }
        query["bool"]["filter"].append({"range": {"updated": {"lte": f"{rfc3339._format_datetime(upper)}"}}})
        if user_ids:
            query["bool"]["filter"].append({"terms": {"user_id": user_ids}})
        all_jobs: List[Dict] = []
        page_number = 0
        while len(all_jobs) < max_count:
            page_result: _PaginatedSearchResult = self._search_paginated(
                query=query, fields=field_whitelist, page_size=page_size, page_number=page_number
            )
            all_jobs.extend(page_result.jobs)
            page_number = page_result.next_page
            if not page_number:
                break
        return all_jobs[:max_count]
