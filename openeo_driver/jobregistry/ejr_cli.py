"""Simple CLI to the Elastic Job Registry (EJR) API."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pprint
import shlex
import textwrap
import urllib.parse
from typing import Optional

from openeo_driver.backend import JobListing
from openeo_driver.jobregistry.ejr import build_elastic_job_registry
from openeo_driver.jobregistry.ejr_api_v1 import ElasticJobRegistry
from openeo_driver.util.auth import ClientCredentials

_log = logging.getLogger(__name__)


class CliApp:
    """
    Simple CLI to Elastic Job Registry API for testing, development and debugging

    Example usage:

        # First: log in to vault to get a vault token (for obtaining EJR credentials)
        vault login -method=ldap username=john

        # Dummy usage:
        # Create a dummy job for user
        python -m openeo_driver.jobregistry.ejr_cli create john
        # List jobs from user
        python -m openeo_driver.jobregistry.ejr_cli list-user john
        # Get job metadata
        python -m openeo_driver.jobregistry.ejr_cli get j-231208662fa3450da54e1987394f7ed0

        # Real usage, e.g. with backend id 'mep-dev', specified through `--backend-id` option
        # List jobs from a user
        python -m openeo_driver.jobregistry.ejr_cli list-user --backend-id mep-dev abc123@egi.eu
        # Get all metadata from a job
        python -m openeo_driver.jobregistry.ejr_cli get --backend-id mep-dev j-231206cbc43a4ae6a3fe58173c0f45f6

        # Debug tools:
        # deeper log level, e.g. DEBUG level:
        python -m openeo_driver.jobregistry.ejr_cli -vv ...
        # Show equivalent curl commands to query EJR API:
        python -m openeo_driver.jobregistry.ejr_cli --show-curl ...
    """

    _DEFAULT_BACKEND_ID = "test_cli"

    def __init__(self, environ: Optional[dict] = None):
        self.environ = environ or os.environ

    def main(self):
        cli_args = self._parse_cli()
        log_level = {0: logging.WARNING, 1: logging.INFO}.get(cli_args.verbose, logging.DEBUG)
        if cli_args.show_curl:
            log_level = logging.DEBUG
        logging.basicConfig(level=log_level)
        cli_args.func(cli_args)

    def _parse_cli(self) -> argparse.Namespace:
        cli = argparse.ArgumentParser(
            prog="python -m openeo_driver.jobregistry.ejr_cli",
            description=textwrap.dedent(self.__doc__),
            formatter_class=argparse.RawTextHelpFormatter,
        )

        cli.add_argument("-v", "--verbose", action="count", default=0)
        cli.add_argument("--show-curl", action="store_true")

        # Sub-commands
        subparsers = cli.add_subparsers(required=True)

        health_check = subparsers.add_parser("health", help="Do health check request.")
        health_check.add_argument("--no-auth", dest="do_auth", action="store_false", default=True)
        health_check.set_defaults(func=self.health_check)

        cli_list_user = subparsers.add_parser("list-user", help="List jobs for given user.")
        cli_list_user.add_argument("--backend-id", help="Backend id to filter on.")
        cli_list_user.add_argument("user_id", help="User id to filter on.")
        cli_list_user.add_argument("--limit", type=int, default=None, help="Page size of job listing")
        cli_list_user.add_argument("--page", help="Page number, requires --limit (EJR API v1 only).")
        cli_list_user.add_argument(
            "--cursor",
            help="Cursor of the page to list, as printed by a previous listing. Requires --limit (EJR API v2 only).",
        )
        cli_list_user.set_defaults(func=self.list_user_jobs)

        cli_create = subparsers.add_parser("create", help="Create a new job.")
        cli_create.add_argument("--backend-id", help="Backend-id to create the job for.")
        cli_create.add_argument("user_id", help="User id to create the job for.")
        cli_create.add_argument("--process-graph", help="JSON representation of process graph")
        cli_create.set_defaults(func=self.create_dummy_job)

        cli_set_status = subparsers.add_parser("set-status", help="Set status of a job")
        cli_set_status.add_argument("job_id", help="Job id")
        cli_set_status.add_argument("status", help="New status (queued, running, ...)")
        cli_set_status.set_defaults(func=self.set_status)

        cli_list_active = subparsers.add_parser("list-active", help="List active jobs.")
        cli_list_active.add_argument("--backend-id", help="Backend id to filter on.")
        cli_list_active.add_argument(
            "--max-age", default=30, help="Maximum age (in days) of job. (default: %(default)s)"
        )
        cli_list_active.add_argument(
            "--max-updated-ago",
            default=7,
            help="Only return jobs 'updated' at most this number of days ago. (default: %(default)s)",
        )
        cli_list_active.add_argument(
            "--require-application-id", action="store_true", help="Toggle to only list jobs with an application_id"
        )
        cli_list_active.set_defaults(func=self.list_active_jobs)

        cli_get_job = subparsers.add_parser("get", help="Get job metadata of a single job")
        cli_get_job.add_argument("--backend-id", help="Backend id to filter on.")
        cli_get_job.add_argument("job_id")
        cli_get_job.set_defaults(func=self.get_job)

        cli_delete = subparsers.add_parser("delete", help="Mark job as deleted")
        cli_delete.add_argument("--backend-id", help="Backend id to filter on.")
        cli_delete.add_argument("job_id", help="Job id")
        cli_delete.set_defaults(func=self.delete_job)

        return cli.parse_args()

    def _get_job_registry(self, setup_auth=True, cli_args: Optional[argparse.Namespace] = None) -> ElasticJobRegistry:
        # TODO #275 avoid hardcoded VITO reference, instead require env var or cli option?
        api_url = self.environ.get("OPENEO_EJR_API", "https://jobregistry.vgt.vito.be")
        if "backend_id" in cli_args and cli_args.backend_id:
            backend_id = cli_args.backend_id
        else:
            _log.warning("No backend id specified, using default %r", self._DEFAULT_BACKEND_ID)
            backend_id = self._DEFAULT_BACKEND_ID
        # EJR API version: legacy "v1" unless "v2" is explicitly opted in.
        api_version = self.environ.get("OPENEO_EJR_API_VERSION") or "v1"
        ejr = build_elastic_job_registry(
            api_url=api_url,
            backend_id=backend_id,
            api_version=api_version,
            _debug_show_curl=cli_args.show_curl if cli_args else False,
        )

        if setup_auth:
            _log.info("Trying to get EJR credentials from Vault")
            try:
                import hvac
                import hvac.exceptions
            except ImportError as e:
                raise RuntimeError("Package `hvac` (HashiCorp Vault client) is required for this functionality") from e

            try:
                # Note: this flow assumes the default token resolution of vault client,
                # (using `VAULT_TOKEN` env variable or local `~/.vault-token` file)
                vault_client = hvac.Client(url=self.environ.get("VAULT_ADDR"))
                ejr_vault_path = self.environ.get(
                    "OPENEO_EJR_CREDENTIALS_VAULT_PATH",
                    # TODO #275 eliminate this hardcoded VITO specific default value
                    "TAP/big_data_services/openeo/openeo-job-registry-elastic-api",
                )
                secret = vault_client.secrets.kv.v2.read_secret_version(
                    ejr_vault_path,
                    mount_point="kv",
                )
            except hvac.exceptions.Forbidden as e:
                raise RuntimeError(
                    f"No permissions to read EJR credentials from vault: {e}."
                    " Make sure `hvac.Client` can find a valid vault token"
                    " through environment variable `VAULT_TOKEN`"
                    " or local file `~/.vault-token` (e.g. created with `vault login -method=ldap username=john`)."
                )
            credentials = ClientCredentials.from_mapping(secret["data"]["data"])
            ejr.setup_auth_oidc_client_credentials(credentials=credentials)
        return ejr

    def health_check(self, args: argparse.Namespace):
        ejr = self._get_job_registry(setup_auth=args.do_auth, cli_args=args)
        print(ejr.health_check(use_auth=args.do_auth))

    def list_user_jobs(self, args: argparse.Namespace):
        user_id = args.user_id
        ejr = self._get_job_registry(cli_args=args)
        pagination_param = ejr.PAGINATION_URL_PARAM
        # Each EJR API version supports only one of these pagination options (named like its URL parameter).
        options = {"page": args.page, "cursor": args.cursor}
        value = options.pop(pagination_param)
        for name, unsupported in options.items():
            if unsupported is not None:
                raise ValueError(f"--{name} is not supported by this EJR API version, use --{pagination_param}.")
        request_parameters = {}
        if value is not None:
            if not args.limit:
                raise ValueError(f"--{pagination_param} requires --limit.")
            request_parameters[pagination_param] = value
        jobs = ejr.list_user_jobs(
            user_id=user_id,
            # TODO: option to return more fields?
            fields=["started", "finished", "title"],
            limit=args.limit,
            request_parameters=request_parameters,
        )
        print(f"Found {len(jobs)} jobs for user {user_id!r}:")
        if isinstance(jobs, JobListing):
            response = jobs.to_response_dict(build_url=lambda d: "/jobs?" + urllib.parse.urlencode(d))
            pprint.pp(response)
            for link in response["links"]:
                # Show the decoded value, ready to be used as command line argument.
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(link["href"]).query)
                print(f"Next page: --limit {args.limit} --{pagination_param} {shlex.quote(query[pagination_param][0])}")
        elif isinstance(jobs, list):
            pprint.pp(jobs)
        else:
            raise ValueError(jobs)

    def list_active_jobs(self, args: argparse.Namespace):
        ejr = self._get_job_registry(cli_args=args)
        # TODO: option to return more fields?
        jobs = ejr.list_active_jobs(
            max_age=args.max_age,
            max_updated_ago=args.max_updated_ago,
            require_application_id=args.require_application_id,
        )
        print(f"Found {len(jobs)} active jobs (backend {ejr.backend_id!r}):")
        pprint.pp(jobs)

    def create_dummy_job(self, args: argparse.Namespace):
        user_id = args.user_id
        ejr = self._get_job_registry(cli_args=args)
        if args.process_graph:
            process = json.loads(args.process_graph)
            if "process_graph" not in process:
                process = {"process_graph": process}
        else:
            # Default process graph
            process = {
                "summary": "calculate 3+5, please",
                "process_graph": {
                    "add": {
                        "process_id": "add",
                        "arguments": {"x": 3, "y": 5},
                        "result": True,
                    },
                },
            }
        result = ejr.create_job(process=process, user_id=user_id)
        print("Created job:")
        pprint.pprint(result)

    def get_job(self, args: argparse.Namespace):
        job_id = args.job_id
        ejr = self._get_job_registry(cli_args=args)
        job = ejr.get_job(job_id=job_id)
        pprint.pprint(job)

    def set_status(self, args: argparse.Namespace):
        ejr = self._get_job_registry(cli_args=args)
        result = ejr.set_status(job_id=args.job_id, status=args.status)
        pprint.pprint(result)

    def delete_job(self, args: argparse.Namespace):
        job_id = args.job_id
        ejr = self._get_job_registry(cli_args=args)
        ejr.delete_job(job_id=job_id)
        print(f"Deleted {job_id}")


if __name__ == "__main__":
    CliApp().main()
