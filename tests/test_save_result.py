import copy
import datetime
import json
from pathlib import Path
from unittest import mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import GeometryCollection, Polygon
import dirty_equals

from openeo.metadata import CollectionMetadata
from openeo_driver.datacube import DriverVectorCube
from openeo_driver.errors import OpenEOApiException
from openeo_driver.save_result import AggregatePolygonResult, SaveResult, AggregatePolygonSpatialResult, \
    AggregatePolygonResultCSV, JSONResult
from openeo_driver.workspacerepository import WorkspaceRepository
from .data import load_json, json_normalize, get_path


regions = GeometryCollection([
        Polygon([(0, 0), (5, 1), (1, 4)]),
        Polygon([(6, 1), (1, 7), (9, 9)])
    ])


def test_is_format():
    r = SaveResult("GTiff")
    assert r.is_format("gtiff")
    assert r.is_format("gtiff", "geotiff")
    assert not r.is_format("geotiff")


def test_with_format():
    g = SaveResult("GTiff", options={"ZLEVEL": 9})
    n = g.with_format("netCDF", options={})

    assert (g.format, g.options) == ("GTiff", {"ZLEVEL": 9})
    assert (n.format, n.options) == ("netCDF", {})


@pytest.mark.parametrize(["merge", "expected_workspace_path"], [
    ("some/path", "some/path"),
    ("", "."),
    (None, "/some/unique/path")
])
@pytest.mark.parametrize("remove_original", [False, True])
def test_export_workspace(merge, expected_workspace_path, remove_original):
    mock_workspace_repository = mock.Mock(spec=WorkspaceRepository)
    mock_workspace = mock_workspace_repository.get_by_id.return_value

    r = SaveResult()
    r.add_workspace_export(workspace_id="some-workspace", merge=merge)
    r.export_workspace(
        workspace_repository=mock_workspace_repository,
        hrefs=["/some/file"],
        default_merge="/some/unique/path",
        remove_original=remove_original,
    )

    assert list(r.workspace_exports) == [SaveResult.WorkspaceExport(workspace_id="some-workspace", merge=merge)]

    mock_workspace.import_file.assert_called_with(Path("/some/file"), expected_workspace_path, remove_original)


@pytest.mark.parametrize(
    ["merge", "expected_workspace_path"], [("some/path", "some/path"), ("", "."), (None, "/some/unique/path")]
)
@pytest.mark.parametrize("remove_original", [False, True])
def test_export_workspace_s3(merge, expected_workspace_path, remove_original):
    mock_workspace_repository = mock.Mock(spec=WorkspaceRepository)
    mock_workspace = mock_workspace_repository.get_by_id.return_value

    r = SaveResult()
    r.add_workspace_export(workspace_id="some-workspace", merge=merge)
    r.export_workspace(
        workspace_repository=mock_workspace_repository,
        hrefs=["s3://some_bucket/some/key"],
        default_merge="/some/unique/path",
        remove_original=remove_original,
    )

    assert list(r.workspace_exports) == [SaveResult.WorkspaceExport(workspace_id="some-workspace", merge=merge)]

    mock_workspace.import_object.assert_called_with(
        "s3://some_bucket/some/key", expected_workspace_path, remove_original
    )


def test_aggregate_polygon_result_basic():
    timeseries = {
        "2019-10-15T08:15:45Z": [[1, 2, 3], [4, 5, 6]],
        "2019-11-11T01:11:11Z": [[7, 8, 9], [10, 11, 12]],
    }


    result = AggregatePolygonResult(timeseries, regions=regions)
    result.set_format("covjson")

    data = result.get_data()
    assert json_normalize(data) == load_json("aggregate_polygon_result_basic_covjson.json")


def test_aggregate_polygon_covjson_result_vector_cube():
    timeseries = {
        "2019-10-15T08:15:45Z": [[1, 2, 3], [4, 5, 6]],
        "2019-11-11T01:11:11Z": [[7, 8, 9], [10, 11, 12]],
    }

    gdf = gpd.read_file(str(get_path("geojson/FeatureCollection02.json")))
    regions = DriverVectorCube(gdf)

    result = AggregatePolygonResult(timeseries, regions=regions)
    result.set_format("covjson")

    data = result.get_data()

    assert json_normalize(data) == load_json("aggregate_polygon_covjson_result_vector_cube.json")


def test_aggregate_polygon_result_nan_values():
    timeseries = {
        "2019-10-15T08:15:45Z": [[1, 2, 3], [4, np.nan, 6]],
        "2019-11-11T01:11:11Z": [[7, 8, 9], [np.nan, np.nan, np.nan]],
    }


    result = AggregatePolygonResult(timeseries, regions=regions)
    result.set_format("covjson")

    data = json_normalize(result.prepare_for_json())
    assert data["ranges"]["band0"]["values"] == [1, 4, 7, None]
    assert data["ranges"]["band1"]["values"] == [2, None, 8, None]
    assert data["ranges"]["band2"]["values"] == [3, 6, 9, None]


def test_aggregate_polygon_result_empty_ts_data():
    timeseries = {
        "2019-01-01T12:34:56Z": [[1, 2], [3, 4]],
        "2019-02-01T12:34:56Z": [[5, 6], []],
        "2019-03-01T12:34:56Z": [[], []],
        "2019-04-01T12:34:56Z": [[], [7, 8]],
        "2019-05-01T12:34:56Z": [[9, 10], [11, 12]],
    }


    result = AggregatePolygonResult(timeseries, regions=regions)
    result.set_format("covjson")

    data = json_normalize(result.prepare_for_json())
    assert data["domain"]["axes"]["t"]["values"] == [
        "2019-01-01T12:34:56Z",
        "2019-02-01T12:34:56Z",
        "2019-04-01T12:34:56Z",
        "2019-05-01T12:34:56Z",
    ]
    assert data["ranges"] == {
        "band0": {
            "type": "NdArray", "dataType": "float", "axisNames": ["t", "composite"], "shape": [4, 2],
            "values": [1, 3, 5, None, None, 7, 9, 11],
        },
        "band1": {
            "type": "NdArray", "dataType": "float", "axisNames": ["t", "composite"], "shape": [4, 2],
            "values": [2, 4, 6, None, None, 8, 10, 12],
        },
    }




def test_aggregate_polygon_result_inconsistent_bands():
    timeseries = {
        "2019-01-01T12:34:56Z": [[1, 2], [3, 4, 5]],
        "2019-02-01T12:34:56Z": [[6], []],
    }


    result = AggregatePolygonResult(timeseries, regions=regions)
    result.set_format("covjson")

    with pytest.raises(ValueError):
        result.prepare_for_json()


def test_aggregate_polygon_result_CSV(tmp_path):
    metadata = CollectionMetadata({
        "cube:dimensions": {
            "x": {"type": "spatial"},
            "b": {"type": "bands", "values": ["red", "green","blue"]}
        }
    })

    regions_with_nonexistant = GeometryCollection([
        Polygon([(0, 0), (5, 1), (1, 4)]),
        Polygon([(6, 1), (1, 7), (9, 9)]),
        Polygon([(6, 1), (1, 7), (9, 9)])
    ])

    result = AggregatePolygonResultCSV(csv_dir=Path(__file__).parent / "data" /"aggregate_spatial_spacetime_cube", regions=regions_with_nonexistant, metadata=metadata)
    result.set_format("json")

    assets = result.write_assets(tmp_path / "ignored")
    [(_, asset_metadata)] = assets.items()

    assert "application/json" == asset_metadata["type"]
    assert asset_metadata["bands"] == [
        dirty_equals.IsPartialDict(name="red"),
        dirty_equals.IsPartialDict(name="green"),
        dirty_equals.IsPartialDict(name="blue"),
    ]
    assert asset_metadata["raster:bands"] == [
        {
            "statistics": {
                "minimum": pytest.approx(4646, rel=0.1),
                "mean": pytest.approx(4646, rel=0.1),
                "maximum": pytest.approx(4646, rel=0.1),
                "stddev": pytest.approx(0.31, rel=0.1),
                "valid_percent": 100.0,
            }
        },
        {
            "statistics": {
                "minimum": pytest.approx(4865, rel=0.1),
                "mean": pytest.approx(4865, rel=0.1),
                "maximum": pytest.approx(4865, rel=0.1),
                "stddev": pytest.approx(0.265, rel=0.1),
                "valid_percent": 100.0,
            }
        },
        {
            "statistics": {
                "minimum": pytest.approx(5178, rel=0.1),
                "mean": pytest.approx(5178, rel=0.1),
                "maximum": pytest.approx(5178, rel=0.1),
                "stddev": pytest.approx(0.41, rel=0.1),
                "valid_percent": 100.0,
            }
        },
    ]

    assert "file:size" in asset_metadata

    filename = asset_metadata["href"]
    expected = {
        "2017-09-05T00:00:00Z": [
            [4646.262612301313, 4865.926572218383, 5178.517363510712],
            [None, None, None],
            [4645.719597475695, 4865.467252259935, 5177.803342998465],
        ],
        "2017-09-06T00:00:00Z": [
            [None, None, None],
            [None, None, None],
            [4645.719597475695, 4865.467252259935, 5177.803342998465],
        ],
    }
    with open(filename) as f:
        timeseries_ds = json.load(f)
    assert timeseries_ds == expected


class _InMemoryAggregatePolygonResult(AggregatePolygonResultCSV):
    """Statistics from a dataframe instead of CSV files."""

    def __init__(self, df, regions, metadata=None):
        super().__init__(csv_dir="/nonexistent/csv_dir", regions=regions, metadata=metadata)
        self._df = df

    def _stats_dataframe(self):
        return self._df


@pytest.mark.parametrize("index_dtype", ["int64", "int32"])
def test_aggregate_polygon_result_CSV_stats_dataframe_hook(index_dtype):
    csv_dir = get_path("aggregate_spatial_spacetime_cube")
    regions_with_nonexistant = GeometryCollection(
        [
            Polygon([(0, 0), (5, 1), (1, 4)]),
            Polygon([(6, 1), (1, 7), (9, 9)]),
            Polygon([(6, 1), (1, 7), (9, 9)]),
        ]
    )
    from_csv = AggregatePolygonResultCSV(csv_dir=csv_dir, regions=regions_with_nonexistant)
    df = from_csv._stats_dataframe().astype({"feature_index": index_dtype})
    assert df.feature_index.dtype == index_dtype

    from_df = _InMemoryAggregatePolygonResult(df, regions=regions_with_nonexistant)

    data = from_df.get_data()
    assert json.dumps(data, sort_keys=True) == json.dumps(from_csv.get_data(), sort_keys=True)
    # feature 1 has no data, but it is still part of the result
    first_timestamp_values = next(iter(data.values()))
    assert len(first_timestamp_values) == 3
    assert np.isnan(first_timestamp_values[1]).all()
    assert from_df.raster_bands == from_csv.raster_bands


@pytest.mark.parametrize("group_size", [2, 4, 100])
@pytest.mark.parametrize("source", ["csv", "dataframe"])
def test_temporal_geoparquet_row_groups(tmp_path, monkeypatch, group_size, source):
    import pyarrow.parquet as pq
    from geopandas.testing import assert_geodataframe_equal

    # The first date is complete, the second is missing a feature. Rows for each
    # date can occur out of order and across multiple intermediate files.
    df = pd.DataFrame(
        {
            "date": [
                "2025-01-03T00:00:00Z",
                "2025-01-02T00:00:00Z",
                "2025-01-03T00:00:00Z",
                "2025-01-01T00:00:00Z",
                "2025-01-01T00:00:00Z",
            ],
            "feature_index": np.array([1, 0, 0, 0, 1], dtype="int32"),
            "mean": [1, 2, 3, 4, 5],
        }
    )
    gdf = gpd.GeoDataFrame({"crop/type": ["wheat", "oats"]}, geometry=list(regions.geoms), crs=4326)
    vector = DriverVectorCube(gdf)
    metadata = CollectionMetadata({"cube:dimensions": {"b": {"type": "bands", "values": ["red(1)"]}}})
    if source == "csv":
        df.iloc[:2].to_csv(tmp_path / "part1.csv", index=False)
        df.iloc[2:].to_csv(tmp_path / "part2.csv", index=False)
        result = AggregatePolygonResultCSV(tmp_path, regions=vector, metadata=metadata)
    else:
        df["date"] = pd.to_datetime(df.date)
        result = _InMemoryAggregatePolygonResult(df, regions=vector, metadata=metadata)

    reference = copy.copy(result)
    reference.get_data()
    reference.to_geoparquet(str(tmp_path / "reference.parquet"))
    monkeypatch.setattr(result, "_PARQUET_ROW_GROUP_SIZE", group_size)
    result.set_format("Parquet")
    assets = result.write_assets(tmp_path / "out")
    assert result.data is None
    assert assets["timeseries.parquet"]["raster:bands"] == reference.raster_bands
    path = tmp_path / "timeseries.parquet"
    assert pq.ParquetFile(path).num_row_groups == {2: 3, 4: 2, 100: 1}[group_size]
    actual = gpd.read_parquet(path)
    assert_geodataframe_equal(actual, gpd.read_parquet(tmp_path / "reference.parquet"))
    assert actual["crop_type"].tolist() == ["wheat", "oats"] * 3
    assert actual["red_1_"].isna().sum() == 1
    assert "crop/type" in gdf.columns


def test_aggregate_polygon_result_unsorted_dates_and_labels():
    df = pd.DataFrame(
        {
            "date": ["2024-06-02T03:00:00+02:00", "2024-06-01T00:00:00Z", "2024-06-02T03:00:00+02:00"],
            "feature_index": ["z", "z", "a"],
            "red": [3, 5, 7],
        },
        index=[1, 1, 0],
    )
    original = df.copy()
    data = _InMemoryAggregatePolygonResult(df, regions=None).get_data()
    assert list(data) == ["2024-06-02T01:00:00Z", "2024-06-01T00:00:00Z"]
    np.testing.assert_equal(list(data.values()), [[[7], [3]], [[np.nan], [5]]])
    pd.testing.assert_frame_equal(df, original)


def test_aggregate_polygon_result_CSV_without_csv_files(tmp_path):
    result = AggregatePolygonResultCSV(csv_dir=tmp_path, regions=regions)
    with pytest.raises(OpenEOApiException, match="did not generate any output"):
        result.get_data()


class TestAggregatePolygonSpatialResult:

    def test_load_csv(self):
        csv_dir = get_path("aggregate_spatial_spatial_cube")
        regions = GeometryCollection([
            Polygon([(0, 0), (5, 1), (1, 4)]),
            Polygon([(6, 1), (1, 7), (9, 9)])
        ])
        res = AggregatePolygonSpatialResult(csv_dir=csv_dir, regions=regions)
        assert res.prepare_for_json() == [
            [4646.262612301313, 4865.926572218383, 5178.517363510712],
            [4645.719597475695, 4865.467252259935, 5177.803342998465],
        ]

    def test_stats_dataframe_hook(self, tmp_path):
        csv_dir = get_path("aggregate_spatial_spatial_cube")
        vector_cube = DriverVectorCube(gpd.read_file(str(get_path("geojson/FeatureCollection02.json"))))
        expected = AggregatePolygonSpatialResult(csv_dir=csv_dir, regions=vector_cube)

        class FromDataFrame(AggregatePolygonSpatialResult):
            def _csv_path(self):
                raise AssertionError("no CSV file should be needed")

            def _stats_dataframe(self):
                return expected._stats_dataframe()

        actual = FromDataFrame(csv_dir=tmp_path / "nonexistent", regions=vector_cube)

        assert actual.prepare_for_json() == expected.prepare_for_json()
        assert actual.to_geoparquet(str(tmp_path / "actual.parquet")) == str(tmp_path / "actual.parquet")
        expected.to_geoparquet(str(tmp_path / "expected.parquet"))
        pd.testing.assert_frame_equal(
            gpd.read_parquet(tmp_path / "actual.parquet"), gpd.read_parquet(tmp_path / "expected.parquet")
        )
        pd.testing.assert_frame_equal(actual._get_geodataframe(), expected._get_geodataframe())
        assert actual.to_driver_vector_cube().get_geometries().equals(expected.to_driver_vector_cube().get_geometries())

    def test_to_geoparquet_does_not_modify_the_regions(self, tmp_path):
        vector_cube = DriverVectorCube(gpd.read_file(str(get_path("geojson/FeatureCollection02.json"))))
        columns = list(vector_cube._geometries.columns)

        AggregatePolygonSpatialResult(get_path("aggregate_spatial_spatial_cube"), regions=vector_cube).to_geoparquet(
            str(tmp_path / "out.parquet")
        )

        assert list(vector_cube._geometries.columns) == columns

def test_jsonresult(tmp_path):

    the_data = {
        "bla":"bla",
        "bla2":np.nan,
        "bla3":{'bla':'bla'},
        "bla4":datetime.datetime.fromisocalendar(2020,3,1)
    }
    JSONResult(the_data).write_assets(tmp_path/"bla")

    the_path = tmp_path.joinpath("result.json")
    actual_data = json.load(the_path.open())
    assert { 'bla': 'bla',
             'bla2': None,
             'bla3': {'bla': 'bla'},
             'bla4': '2020-01-13T00:00:00'} == actual_data
