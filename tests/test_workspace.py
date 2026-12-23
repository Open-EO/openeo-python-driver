import datetime as dt
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Set

from pystac import Asset, Catalog, Collection, Extent, Item, SpatialExtent, TemporalExtent, CatalogType, Link, RelType
import pytest

from openeo_driver.util.date_math import now_utc
from openeo_driver.workspace import DiskWorkspace, MergeOptions, _merge_derived_from_links


@pytest.mark.parametrize("merge", [
    "subdirectory",
    "/subdirectory",
    "path/to/subdirectory",
    "/path/to/subdirectory",
    ".",
])
def test_disk_workspace(tmp_path, merge):
    source_directory = tmp_path / "src"
    source_directory.mkdir()
    source_file = source_directory / "file"
    source_file.touch()

    subdirectory = merge[1:] if merge.startswith("/") else merge
    target_directory = tmp_path / subdirectory

    workspace = DiskWorkspace(root_directory=tmp_path)
    workspace.import_file(common_path=source_directory, file=source_file, merge=merge)

    assert (target_directory / source_file.name).exists()
    assert source_file.exists()


def test_disk_workspace_relative(tmp_path):
    merge = "subdirectory"
    source_directory = tmp_path / "src"
    source_directory.mkdir()
    source_file_relative = Path("file")
    source_file_absolute = source_directory / "file"
    source_file_absolute.touch()

    subdirectory = merge[1:] if merge.startswith("/") else merge
    target_directory = tmp_path / subdirectory

    workspace = DiskWorkspace(root_directory=tmp_path)
    workspace.import_file(common_path=source_directory, file=source_file_relative, merge=merge)

    assert (target_directory / source_file_absolute.name).exists()
    assert source_file_absolute.exists()


@pytest.mark.parametrize("remove_original", [False, True])
def test_disk_workspace_remove_original(tmp_path, remove_original):
    source_directory = tmp_path / "src"
    source_directory.mkdir()
    source_file = source_directory / "file"
    source_file.touch()

    merge = "."
    target_directory = tmp_path / merge

    workspace = DiskWorkspace(root_directory=tmp_path)
    workspace.import_file(common_path=source_directory, file=source_file, merge=merge, remove_original=remove_original)

    assert (target_directory / source_file.name).exists()
    assert source_file.exists() != remove_original


def test_merge_from_disk_new(tmp_path):
    new_collection = _collection(
        root_path=tmp_path / "src" / "collection", collection_id="collection", asset_filename="asset.tif"
    )

    target = Path("path") / "to" / "collection.json"

    workspace = DiskWorkspace(root_directory=tmp_path)
    imported_collection = workspace.merge(stac_resource=new_collection, target=target)

    workspace_dir = (workspace.root_directory / target).parent

    assert _paths_relative_to(workspace_dir) == {
        Path("collection.json"),
        Path("collection.json_items") / "ASSET.TIF.json",
        Path("collection.json_items") / "asset.tif",
    }

    assert isinstance(imported_collection, Collection)
    asset_workspace_uris = {
        asset_key: asset.extra_fields["alternate"]["file"]
        for item in imported_collection.get_items()
        for asset_key, asset in item.get_assets().items()
    }
    assert asset_workspace_uris == {
        "asset.tif": f"file:{workspace.root_directory / 'path' / 'to' / 'collection.json_items' / 'asset.tif'}"
    }

    # load it again
    exported_collection = Collection.from_file(str(workspace_dir / "collection.json"))
    assert exported_collection.validate_all() == 1
    assert _downloadable_assets(exported_collection) == 1

    assert exported_collection.extent.spatial.bboxes == [[-180, -90, 180, 90]]
    assert exported_collection.extent.temporal.intervals == [[None, None]]

    for item in exported_collection.get_items():
        for asset in item.get_assets().values():
            assert Path(item.get_self_href()).parent == Path(asset.get_absolute_href()).parent


def test_merge_catalog_from_disk_new(tmp_path):
    root_path = tmp_path / "src" / "catalog"
    asset_filename = "asset.tif"

    new_catalog = Catalog(id="catalog", description="catalog")
    item = Item(id=asset_filename.upper(), geometry=None, bbox=None, datetime=now_utc(), properties={})
    asset_path = root_path / asset_filename
    item.add_asset(key=asset_filename, asset=Asset(href=str(asset_path.absolute())))
    new_catalog.add_item(item)
    new_catalog.normalize_and_save(root_href=str(root_path), catalog_type=CatalogType.SELF_CONTAINED)
    with open(asset_path, "w") as f:
        f.write("catalog-asset\n")

    target = Path("path") / "to" / "catalog.json"
    workspace = DiskWorkspace(root_directory=tmp_path)
    workspace_dir = (workspace.root_directory / target).parent
    assert not (workspace.root_directory / target).exists()

    imported_catalog = workspace.merge(stac_resource=new_catalog, target=target)

    assert _paths_relative_to(workspace_dir) == {
        Path("catalog.json"),
        Path("catalog.json_items") / "ASSET.TIF.json",
        Path("catalog.json_items") / "asset.tif",
    }

    assert isinstance(imported_catalog, Catalog)
    assert not isinstance(imported_catalog, Collection)
    asset_workspace_uris = {
        asset_key: asset.extra_fields["alternate"]["file"]
        for item in imported_catalog.get_items()
        for asset_key, asset in item.get_assets().items()
    }
    assert asset_workspace_uris == {
        "asset.tif": f"file:{workspace.root_directory / 'path' / 'to' / 'catalog.json_items' / 'asset.tif'}"
    }

    exported_catalog = Catalog.from_file(str(workspace_dir / "catalog.json"))
    assert not Collection.matches_object_type(exported_catalog.to_dict())
    assert exported_catalog.validate_all() == 1
    assert _downloadable_assets(exported_catalog) == 1

    for item in exported_catalog.get_items():
        for asset in item.get_assets().values():
            assert Path(item.get_self_href()).parent == Path(asset.get_absolute_href()).parent
            with open(asset.get_absolute_href()) as f:
                assert f.read() == "catalog-asset\n"


@pytest.mark.parametrize("merge_derived_from_links", [True, False])
def test_merge_from_disk_into_existing(tmp_path, merge_derived_from_links: bool):
    existing_collection = _collection(
        root_path=tmp_path / "src" / "existing_collection",
        collection_id="existing_collection",
        asset_filename="asset1.tif",
        spatial_extent=SpatialExtent([[0, 50, 2, 52]]),
        temporal_extent=TemporalExtent(
            [
                [
                    dt.datetime.fromisoformat("2024-11-01T00:00:00+00:00"),
                    dt.datetime.fromisoformat("2024-11-03T00:00:00+00:00"),
                ]
            ]
        ),
        extra_fields={
            "item_assets": {
                "B02": {
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data"],
                    "bands": [{"name": "B02", "statistics": {"min": 0, "max": 5}}],
                },
                "B03": {
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data"],
                    "bands": [{"name": "B03"}],
                },
            }
        },
    )
    new_collection = _collection(
        root_path=tmp_path / "src" / "new_collection",
        collection_id="new_collection",
        asset_filename="asset2.tif",
        spatial_extent=SpatialExtent([[1, 51, 3, 53]]),
        temporal_extent=TemporalExtent(
            [
                [
                    dt.datetime.fromisoformat("2024-11-02T00:00:00+00:00"),
                    dt.datetime.fromisoformat("2024-11-04T00:00:00+00:00"),
                ]
            ]
        ),
        extra_fields={
            "item_assets": {
                "B02": {
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data"],
                    "bands": [{"name": "B02"}],
                },
                "B08": {
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data"],
                    "bands": [{"name": "B08"}],
                },
            }
        },
    )

    target = Path("path") / "to" / "collection.json"
    merge_options = MergeOptions(merge_derived_from_links=merge_derived_from_links)

    workspace = DiskWorkspace(root_directory=tmp_path)
    workspace.merge(
        stac_resource=existing_collection,
        target=target,
        merge_options=merge_options,
    )
    imported_collection = workspace.merge(
        stac_resource=new_collection,
        target=target,
        merge_options=merge_options,
    )

    workspace_dir = (workspace.root_directory / target).parent
    assert _paths_relative_to(workspace_dir) == {
        Path("collection.json"),
        Path("collection.json_items") / "asset1.tif",
        Path("collection.json_items") / "ASSET1.TIF.json",
        Path("collection.json_items") / "asset2.tif",
        Path("collection.json_items") / "ASSET2.TIF.json",
    }

    assert isinstance(imported_collection, Collection)
    asset_workspace_uris = {
        asset_key: asset.extra_fields["alternate"]["file"]
        for item in imported_collection.get_items()
        for asset_key, asset in item.get_assets().items()
    }
    assert asset_workspace_uris == {
        "asset2.tif": f"file:{workspace.root_directory / 'path' / 'to' / 'collection.json_items' / 'asset2.tif'}",
    }

    # load it again
    exported_collection = Collection.from_file(str(workspace_dir / "collection.json"))
    item_assets = exported_collection.extra_fields.get("item_assets")
    assert item_assets == {
        "B02": {"roles": ["data"], "type": "image/tiff; application=geotiff", "bands": [{"name": "B02"}]},
        "B03": {"roles": ["data"], "type": "image/tiff; application=geotiff", "bands": [{"name": "B03"}]},
        "B08": {"roles": ["data"], "type": "image/tiff; application=geotiff", "bands": [{"name": "B08"}]},
    }
    assert exported_collection.validate_all() == 2
    assert _downloadable_assets(exported_collection) == 2

    assert exported_collection.extent.spatial.bboxes == [[0, 50, 3, 53]]
    assert exported_collection.extent.temporal.intervals == [
        [dt.datetime.fromisoformat("2024-11-01T00:00:00+00:00"),
         dt.datetime.fromisoformat("2024-11-04T00:00:00+00:00")]
    ]

    assert [link.to_dict() for link in exported_collection.get_links(rel=RelType.DERIVED_FROM)] == (
        [
            {
                "rel": "derived_from",
                "href": "https://src.test/asset1.tif",
            },
            {
                "rel": "derived_from",
                "href": "https://src.test/asset2.tif",
            },
        ]
        if merge_derived_from_links
        else []
    )

    for item in exported_collection.get_items():
        for asset in item.get_assets().values():
            assert Path(item.get_self_href()).parent == Path(asset.get_absolute_href()).parent


def test_adjacent_collections_do_not_have_interfering_items_and_assets(tmp_path):
    workspace = DiskWorkspace(root_directory=tmp_path)

    collection1 = _collection(
        root_path=tmp_path / "src" / "collection1",
        collection_id="collection1",
        asset_filename="asset1.tif",
    )

    collection2 = _collection(
        root_path=tmp_path / "src" / "collection2",
        collection_id="collection2",
        asset_filename="asset1.tif",  # 2 distinct collections can have the same item IDs and assets
    )

    def asset_contents(collection_filename: str):
        assets = [
            asset
            for item in Collection.from_file(str(workspace.root_directory / collection_filename)).get_items()
            for asset in item.get_assets().values()
        ]

        assert len(assets) == 1

        with open(assets[0].get_absolute_href()) as f:
            return f.read()

    workspace.merge(collection1, target=Path("collection1.json"))
    assert asset_contents(collection_filename="collection1.json") == "collection1-ASSET1.TIF-asset1.tif\n"

    # put collection2 next to collection1
    workspace.merge(collection2, target=Path("collection2.json"))
    assert asset_contents(collection_filename="collection2.json") == "collection2-ASSET1.TIF-asset1.tif\n"

    # separate collection files
    assert (workspace.root_directory / "collection1.json").exists()
    assert (workspace.root_directory / "collection2.json").exists()

    # collection2 should not overwrite collection1's items/assets
    assert asset_contents(collection_filename="collection1.json") == "collection1-ASSET1.TIF-asset1.tif\n"


def _collection_with_derived_from_links(
    tmp_path: Path, collection_id: str, derived_from_hrefs: List[str]
) -> Collection:
    collection = Collection(
        id=collection_id,
        description=collection_id,
        extent=Extent(SpatialExtent([[-180, -90, 180, 90]]), TemporalExtent([[None, None]])),
    )
    for i in range(3):
        collection.add_item(Item(id=f"item{i}", geometry=None, bbox=None, datetime=now_utc(), properties={}))
    for href in derived_from_hrefs:
        collection.add_link(Link(rel=RelType.DERIVED_FROM, target=href))

    collection_dir = tmp_path / collection_id
    collection.normalize_and_save(root_href=str(collection_dir), catalog_type=CatalogType.SELF_CONTAINED)
    return Collection.from_file(str(collection_dir / "collection.json"))


def _derived_from_hrefs(collection: Collection) -> List[str]:
    return [link.href for link in collection.get_links(rel=RelType.DERIVED_FROM)]


@pytest.mark.timeout(60)
def test_merge_derived_from_links_is_fast_for_large_collection():
    # Link.href (transform_href=True) checks the link target against the whole link hierarchy of the collection
    # (all items and derived_from links); comparing every new derived_from link with every existing one that way
    # made the merge prohibitively slow for real-world collections (thousands of items and derived_from links).
    def collection(collection_id: str, item_count: int, derived_from_hrefs: List[str]) -> Collection:
        collection = Collection(
            id=collection_id,
            description=collection_id,
            extent=Extent(SpatialExtent([[-180, -90, 180, 90]]), TemporalExtent([[None, None]])),
            catalog_type=CatalogType.SELF_CONTAINED,  # relative hrefs: this is what triggers the hierarchy check
        )
        collection.set_self_href(f"/workspace/{collection_id}/collection.json")
        for i in range(item_count):
            # Model the unresolved item links in a collection loaded from disk.
            # The hierarchy traversal still has to examine all these links.
            collection.add_link(Link(rel=RelType.ITEM, target=f"/workspace/{collection_id}/item{i}.json"))
        for href in derived_from_hrefs:
            collection.add_link(Link(rel=RelType.DERIVED_FROM, target=href))
        return collection

    existing_collection = collection(
        "existing",
        item_count=8000,
        derived_from_hrefs=[f"s3://bucket/j-{i}/stac-item-collection.json" for i in range(8000)],
    )
    new_collection = collection(
        "new",
        item_count=0,
        derived_from_hrefs=[f"s3://bucket/j-new/stac-item-collection-{i}.json" for i in range(8)],
    )

    start = time.perf_counter()
    _merge_derived_from_links(existing_collection, new_collection)
    elapsed = time.perf_counter() - start

    assert elapsed < 1
    assert len(existing_collection.get_links(rel=RelType.DERIVED_FROM)) == 8008


def test_merge_derived_from_links_deduplicates_and_preserves_order(tmp_path):
    existing_collection = _collection_with_derived_from_links(
        tmp_path, "existing", ["https://src.test/a", "https://src.test/b"]
    )
    new_collection = _collection_with_derived_from_links(
        tmp_path,
        "new",
        ["https://src.test/d", "https://src.test/b", "https://src.test/c", "https://src.test/d"],
    )

    _merge_derived_from_links(existing_collection, new_collection)

    assert _derived_from_hrefs(existing_collection) == [
        "https://src.test/a",
        "https://src.test/b",
        "https://src.test/d",
        "https://src.test/c",
    ]


def test_merge_derived_from_links_without_href_raises(tmp_path):
    # This test is just added to not change functionaly when changing how merging
    # of derived from links work for optimizing performance. It was never validated
    # that this is an actual requirement if it is OK to skip such links this test can be removed.
    existing_collection = _collection_with_derived_from_links(tmp_path, "existing", ["https://src.test/a"])
    new_collection = _collection_with_derived_from_links(tmp_path, "new", [])
    target_without_self_href = Item(id="no-href", geometry=None, bbox=None, datetime=now_utc(), properties={})
    new_collection.add_link(Link(rel=RelType.DERIVED_FROM, target=target_without_self_href))

    with pytest.raises(ValueError, match="does not have an HREF set"):
        _merge_derived_from_links(existing_collection, new_collection)


def _collection(
    root_path: Path,
    collection_id: str,
    asset_filename: str,
    spatial_extent: SpatialExtent = SpatialExtent([[-180, -90, 180, 90]]),
    temporal_extent: TemporalExtent = TemporalExtent([[None, None]]),
    extra_fields=None,
) -> Collection:
    collection = Collection(
        id=collection_id,
        description=collection_id,
        extent=Extent(spatial_extent, temporal_extent),
        extra_fields=extra_fields,
    )

    # note: filepath_per_band behavior is tested in e.g. openeo-geopyspark-driver's
    # test_batch_result.test_export_workspace_merge_filepath_per_band

    item_id = asset_filename.upper()  # different from asset_filename: unique yet predictable for the tests
    item = Item(id=item_id, geometry=None, bbox=None, datetime=now_utc(), properties={})

    # TODO: implementation assumes that relative asset path is a sibling of the collection file so this setup mirrors
    #  that; is it possible to assert this or even avoid entirely?
    asset_path = root_path / asset_filename
    asset = Asset(href=str(asset_path.absolute()))

    item.add_asset(key=asset_filename, asset=asset)
    collection.add_item(item)

    collection.add_link(Link(rel=RelType.DERIVED_FROM, target=f"https://src.test/{asset_filename}"))

    collection.normalize_and_save(root_href=str(root_path), catalog_type=CatalogType.SELF_CONTAINED)

    with open(asset_path, "w") as f:
        f.write(f"{collection_id}-{item.id}-{asset_filename}\n")

    assert collection.validate_all() == 1
    assert _downloadable_assets(collection) == 1

    return collection


def _downloadable_assets(collection: Catalog) -> int:
    assets = [asset for item in collection.get_items(recursive=True) for asset in item.get_assets().values()]

    for asset in assets:
        with tempfile.NamedTemporaryFile(mode="wb") as temp_file:
            shutil.copy(asset.get_absolute_href(), temp_file.name)  # "download" the asset without altering its href

    return len(assets)


def _paths_relative_to(base: Path) -> Set[Path]:
    return {
        (Path(dirpath) / filename).relative_to(base)
        for dirpath, dirnames, filenames in os.walk(base)
        for filename in filenames
    }
