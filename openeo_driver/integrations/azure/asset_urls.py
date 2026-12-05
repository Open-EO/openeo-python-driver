"""
Asset URLs for batch job results stored in Azure Blob Storage.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple
from urllib.parse import quote, unquote, urlparse

from openeo_driver.asset_urls import AssetUrl

_log = logging.getLogger(__name__)

# Azure accepts user delegation keys that are valid for at most 7 days.
_MAX_USER_DELEGATION_KEY_VALIDITY = dt.timedelta(days=7)
# Tolerance for clock skew between this host and Azure.
_CLOCK_SKEW = dt.timedelta(minutes=5)


class _Container(NamedTuple):
    url: str
    """Container URL without trailing slash, e.g. "https://<account>.blob.core.windows.net/<container>"."""
    account_url: str
    account_name: str
    container_name: str


def _parse_container_url(container_url: str) -> _Container:
    parsed = urlparse(container_url)
    container_name = parsed.path.strip("/")
    if parsed.scheme != "https" or not parsed.hostname or not container_name or "/" in container_name:
        raise ValueError(
            f"Expected an Azure Blob container URL like 'https://<account>.blob.core.windows.net/<container>',"
            f" got {container_url!r}"
        )
    account_url = f"https://{parsed.netloc}"
    return _Container(
        url=f"{account_url}/{container_name}",
        account_url=account_url,
        account_name=parsed.hostname.split(".")[0],
        container_name=container_name,
    )


class AzureBlobSasAssetUrls(AssetUrl):
    """
    Asset URLs that point directly to Azure Blob Storage, with a read-only SAS token,
    for assets stored in one of the given containers:
    clients download from Azure itself instead of through the web app.

    Other assets get the default URLs of :py:class:`AssetUrl`.

    Usage in the backend config::

        asset_url=AzureBlobSasAssetUrls(containers=["https://<account>.blob.core.windows.net/<container>"])

    By default the SAS tokens are user delegation SAS tokens, signed with a user delegation key
    obtained with the credentials from the environment (``DefaultAzureCredential``,
    e.g. AKS workload identity or a managed identity).
    That identity needs permission to get user delegation keys on the storage account
    (included in e.g. the "Storage Blob Data Reader" role).
    Alternatively, give the storage account keys in ``account_keys`` (keyed on account name).

    :param containers: container URLs like "https://<account>.blob.core.windows.net/<container>".
        Only assets with an href in these containers get a SAS URL.
    :param expiration: validity of the SAS URLs, in seconds.
    :param account_keys: optional storage account keys, keyed on account name, to sign the SAS tokens with.
    :param credential: optional Azure credential to get user delegation keys with,
        instead of ``DefaultAzureCredential``.
    """

    def __init__(
        self,
        containers: Iterable[str],
        *,
        expiration: int = 24 * 3600,
        account_keys: Optional[Dict[str, str]] = None,
        credential: Any = None,
    ):
        self._containers: List[_Container] = [_parse_container_url(c) for c in containers]
        self._expiration = dt.timedelta(seconds=expiration)
        if self._expiration + _CLOCK_SKEW > _MAX_USER_DELEGATION_KEY_VALIDITY:
            raise ValueError(f"SAS expiration should be less than {_MAX_USER_DELEGATION_KEY_VALIDITY - _CLOCK_SKEW}")
        self._account_keys = account_keys or {}
        self._credential = credential
        # User delegation keys, per account URL.
        self._user_delegation_keys: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def build_url(self, *, asset_metadata: dict, asset_name: str, job_id: str, user_id: str) -> str:
        href = asset_metadata.get("href")
        match = self._match(href) if isinstance(href, str) else None
        if match:
            container, blob_name = match
            return self._sas_url(container, blob_name)
        return super().build_url(asset_metadata=asset_metadata, asset_name=asset_name, job_id=job_id, user_id=user_id)

    def _match(self, href: str) -> Optional[Tuple[_Container, str]]:
        """Container and (unquoted) blob name of an href in one of the configured containers."""
        parsed = urlparse(href)
        if parsed.scheme != "https" or parsed.query or parsed.fragment:
            return None
        for container in self._containers:
            prefix = f"https://{parsed.netloc}/{container.container_name}/"
            if f"https://{parsed.netloc}" == container.account_url and href.startswith(prefix):
                blob_name = unquote(href[len(prefix) :])
                # No ".." segments: those could resolve to another container.
                if blob_name and ".." not in blob_name.split("/"):
                    return container, blob_name
        return None

    def _sas_url(self, container: _Container, blob_name: str) -> str:
        from azure.storage.blob import BlobSasPermissions, generate_blob_sas

        now = dt.datetime.now(dt.timezone.utc)
        expiry = now + self._expiration
        account_key = self._account_keys.get(container.account_name)
        sas_token = generate_blob_sas(
            account_name=container.account_name,
            container_name=container.container_name,
            blob_name=blob_name,
            account_key=account_key,
            user_delegation_key=None if account_key else self._user_delegation_key(container, valid_until=expiry),
            permission=BlobSasPermissions(read=True),
            start=now - _CLOCK_SKEW,
            expiry=expiry,
            protocol="https",
        )
        return f"{container.url}/{quote(blob_name, safe='/')}?{sas_token}"

    def _user_delegation_key(self, container: _Container, valid_until: dt.datetime):
        """
        User delegation key of the container's storage account that is valid until at least `valid_until`,
        cached so that not every asset URL needs a request to Azure.
        """
        with self._lock:
            key = self._user_delegation_keys.get(container.account_url)
            if key is None or _parse_azure_time(key.signed_expiry) < valid_until:
                from azure.storage.blob import BlobServiceClient

                now = dt.datetime.now(dt.timezone.utc)
                _log.info(f"Getting user delegation key for {container.account_url}")
                with BlobServiceClient(account_url=container.account_url, credential=self._get_credential()) as client:
                    key = client.get_user_delegation_key(
                        key_start_time=now - _CLOCK_SKEW,
                        key_expiry_time=now + _MAX_USER_DELEGATION_KEY_VALIDITY - _CLOCK_SKEW,
                    )
                self._user_delegation_keys[container.account_url] = key
            return key

    def _get_credential(self):
        if self._credential is None:
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential()
        return self._credential


def _parse_azure_time(value: str) -> dt.datetime:
    """Parse a time like "2026-12-09T14:55:00Z", as in a user delegation key."""
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
