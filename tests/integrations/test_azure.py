import base64
import datetime as dt
from unittest import mock
from urllib.parse import parse_qs, urlparse

import pytest
import time_machine
from azure.storage.blob import BlobSasPermissions, UserDelegationKey, generate_blob_sas

from openeo_driver.asset_urls import AssetUrl
from openeo_driver.integrations.azure.asset_urls import AzureBlobSasAssetUrls

CONTAINER = "https://acc.blob.core.windows.net/cont"
BLOB_NAME = "batch_jobs/j-123/openEO.tif"
ACCOUNT_KEY = base64.b64encode(b"account-key").decode()
NOW = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc)


@pytest.fixture(autouse=True)
def frozen_time():
    with time_machine.travel(NOW, tick=False) as traveller:
        yield traveller


def _user_delegation_key(expiry: dt.datetime) -> UserDelegationKey:
    key = UserDelegationKey()
    key.signed_oid = "oid"
    key.signed_tid = "tid"
    key.signed_start = "2026-12-02T11:55:00Z"
    key.signed_expiry = expiry.strftime("%Y-%m-%dT%H:%M:%SZ")
    key.signed_service = "b"
    key.signed_version = "2025-01-05"
    key.value = base64.b64encode(b"user-delegation-key").decode()
    return key


@pytest.fixture
def blob_service_client():
    with mock.patch("azure.storage.blob.BlobServiceClient") as BlobServiceClient:
        client = BlobServiceClient.return_value.__enter__.return_value
        client.get_user_delegation_key.side_effect = lambda key_start_time, key_expiry_time: _user_delegation_key(
            key_expiry_time
        )
        yield BlobServiceClient


def _build_url(asset_urls: AzureBlobSasAssetUrls, href: str) -> str:
    return asset_urls.build_url(
        asset_metadata={"href": href}, asset_name="openEO.tif", job_id="j-123", user_id="john"
    )


def test_sas_url_with_account_key():
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], account_keys={"acc": ACCOUNT_KEY}, expiration=3600)
    url = _build_url(asset_urls, f"{CONTAINER}/{BLOB_NAME}")

    expected_sas = generate_blob_sas(
        account_name="acc",
        container_name="cont",
        blob_name=BLOB_NAME,
        account_key=ACCOUNT_KEY,
        permission=BlobSasPermissions(read=True),
        start=NOW - dt.timedelta(minutes=5),
        expiry=NOW + dt.timedelta(hours=1),
        protocol="https",
    )
    assert url == f"{CONTAINER}/{BLOB_NAME}?{expected_sas}"
    query = parse_qs(urlparse(url).query)
    assert query["sp"] == ["r"]
    assert query["spr"] == ["https"]
    assert query["se"] == ["2026-12-02T13:00:00Z"]


def test_sas_url_with_user_delegation_key(blob_service_client):
    credential = object()
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], credential=credential)
    url = _build_url(asset_urls, f"{CONTAINER}/{BLOB_NAME}")

    blob_service_client.assert_called_once_with(account_url="https://acc.blob.core.windows.net", credential=credential)
    blob_service_client.return_value.__enter__.return_value.get_user_delegation_key.assert_called_once_with(
        key_start_time=NOW - dt.timedelta(minutes=5),
        key_expiry_time=NOW + dt.timedelta(days=7, minutes=-5),
    )
    assert url.startswith(f"{CONTAINER}/{BLOB_NAME}?")
    query = parse_qs(urlparse(url).query)
    assert query["sp"] == ["r"]
    assert query["spr"] == ["https"]
    assert query["se"] == ["2026-12-03T12:00:00Z"]
    # User delegation SAS: signed with the key of this object id.
    assert query["skoid"] == ["oid"]
    assert "sig" in query


def test_user_delegation_key_is_cached_and_refreshed(blob_service_client, frozen_time):
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], credential=object())
    get_user_delegation_key = blob_service_client.return_value.__enter__.return_value.get_user_delegation_key

    _build_url(asset_urls, f"{CONTAINER}/a.tif")
    _build_url(asset_urls, f"{CONTAINER}/b.tif")
    assert get_user_delegation_key.call_count == 1

    # Key still valid long enough for new SAS URLs.
    frozen_time.shift(dt.timedelta(days=5))
    _build_url(asset_urls, f"{CONTAINER}/c.tif")
    assert get_user_delegation_key.call_count == 1

    # Key would expire before new SAS URLs.
    frozen_time.shift(dt.timedelta(days=1, hours=1))
    _build_url(asset_urls, f"{CONTAINER}/d.tif")
    assert get_user_delegation_key.call_count == 2


def test_default_azure_credential(blob_service_client):
    with mock.patch("azure.identity.DefaultAzureCredential", return_value="default-credential"):
        asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER])
        _build_url(asset_urls, f"{CONTAINER}/{BLOB_NAME}")
    blob_service_client.assert_called_once_with(
        account_url="https://acc.blob.core.windows.net", credential="default-credential"
    )


@pytest.mark.parametrize(
    ["href", "expected_path"],
    [
        (f"{CONTAINER}/dir/my file.tif", "/cont/dir/my%20file.tif"),
        (f"{CONTAINER}/dir/my%20file.tif", "/cont/dir/my%20file.tif"),
    ],
)
def test_sas_url_quotes_blob_name(href, expected_path):
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], account_keys={"acc": ACCOUNT_KEY})
    assert urlparse(_build_url(asset_urls, href)).path == expected_path


def test_multiple_containers():
    asset_urls = AzureBlobSasAssetUrls(
        containers=["https://other.blob.core.windows.net/x/", CONTAINER],
        account_keys={"acc": ACCOUNT_KEY, "other": ACCOUNT_KEY},
    )
    assert _build_url(asset_urls, f"{CONTAINER}/a.tif").startswith(f"{CONTAINER}/a.tif?")
    assert _build_url(asset_urls, "https://other.blob.core.windows.net/x/b.tif").startswith(
        "https://other.blob.core.windows.net/x/b.tif?"
    )


@pytest.mark.parametrize(
    "href",
    [
        # Other container, other storage account, escaping the container, no blob, not Azure Blob Storage, ...
        "https://acc.blob.core.windows.net/cont2/batch_jobs/openEO.tif",
        "https://evil.blob.core.windows.net/cont/batch_jobs/openEO.tif",
        "https://acc.blob.core.windows.net.evil.test/cont/batch_jobs/openEO.tif",
        "https://acc.blob.core.windows.net/cont/../other/openEO.tif",
        "https://acc.blob.core.windows.net/cont/%2E%2E/other/openEO.tif",
        "https://acc.blob.core.windows.net/cont/",
        "https://acc.blob.core.windows.net/cont/openEO.tif?sv=already-signed",
        "http://acc.blob.core.windows.net/cont/openEO.tif",
        "https://example.test/openEO.tif",
        "s3://bucket/openEO.tif",
        "/data/projects/OpenEO/j-123/openEO.tif",
    ],
)
def test_other_hrefs_get_default_url(href):
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], account_keys={"acc": ACCOUNT_KEY})
    with mock.patch.object(AssetUrl, "build_url", return_value="default-url") as default_build_url:
        assert _build_url(asset_urls, href) == "default-url"
    default_build_url.assert_called_once_with(
        asset_metadata={"href": href}, asset_name="openEO.tif", job_id="j-123", user_id="john"
    )


def test_no_href_gets_default_url():
    asset_urls = AzureBlobSasAssetUrls(containers=[CONTAINER], account_keys={"acc": ACCOUNT_KEY})
    with mock.patch.object(AssetUrl, "build_url", return_value="default-url"):
        url = asset_urls.build_url(asset_metadata={}, asset_name="openEO.tif", job_id="j-123", user_id="john")
    assert url == "default-url"


@pytest.mark.parametrize(
    "container",
    [
        "http://acc.blob.core.windows.net/cont",
        "https://acc.blob.core.windows.net",
        "https://acc.blob.core.windows.net/cont/sub",
        "acc/cont",
    ],
)
def test_invalid_container(container):
    with pytest.raises(ValueError, match="Expected an Azure Blob container URL"):
        AzureBlobSasAssetUrls(containers=[container])


def test_expiration_too_long():
    with pytest.raises(ValueError, match="SAS expiration should be less than"):
        AzureBlobSasAssetUrls(containers=[CONTAINER], expiration=7 * 24 * 3600)
