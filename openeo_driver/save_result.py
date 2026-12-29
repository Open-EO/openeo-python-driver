import copy
import csv
import glob
import os
import re
import tempfile
import logging
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
import shutil
from tempfile import mkstemp
from typing import Union, Dict, List, Optional, Any, Iterable
from urllib.parse import urlparse, urljoin
from zipfile import ZipFile

import numpy as np
import pandas as pd
import typing

from deprecated import deprecated
from flask import send_from_directory, jsonify, Response
import shapely.geometry
from shapely.geometry import GeometryCollection
from shapely.geometry.base import BaseGeometry
import geopandas as gpd
import xarray

from openeo.metadata import CollectionMetadata
from openeo_driver.datacube import DriverDataCube, DriverVectorCube, DriverMlModel
from openeo_driver.datastructs import StacAsset, SaveResultHints
from openeo_driver.errors import OpenEOApiException, FeatureUnsupportedException, InternalException
from openeo_driver.util.compat import filter_supported_kwargs
from openeo_driver.util.ioformats import IOFORMATS
from openeo_driver.utils import replace_nan_values
from openeo_driver.workspacerepository import WorkspaceRepository

_log = logging.getLogger(__name__)


class SaveResult:
    """
    Encapsulation of a processing result (raster data cube, vector cube, array, ...)
    and how it should be saved (format and additional options).

    To be delivered to the user through a Flask response (synchronous mode) or
    assets download URLs (batch mode).
    """

    DEFAULT_FORMAT = None

    def __init__(
        self, format: Optional[str] = None, *, options: Optional[dict] = None, pg_node_id: Optional[str] = None
    ):
        """
        :param pg_node_id: node id of the active `save_result` process graph node
        """
        self.format = format or self.DEFAULT_FORMAT
        self.options = options or {}
        self._workspace_exports: List["SaveResult.WorkspaceExport"] = []
        self._pg_node_id = pg_node_id

    def is_format(self, *args):
        return self.format.lower() in {f.lower() for f in args}

    def set_format(self, format: str, options: dict = None):
        self.format = format
        self.options = options or {}

    def with_format(self, format: str, options: dict = None) -> 'SaveResult':
        shallow_copy = copy.copy(self)
        shallow_copy.format = format
        shallow_copy.options = options or {}
        return shallow_copy

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        raise NotImplementedError

    def create_flask_response(self) -> Response:
        """
        Returns a Flask compatible response. The view is unaware of the output format; rather, it is derived from the
        process graph.

        :return: A response that can be handled by Flask
        """
        raise NotImplementedError

    def flask_response_from_write_assets(self) -> Response:
        """Helper to generate a Flask response from `write_assets` result."""
        with tempfile.TemporaryDirectory(prefix="openeo-pydrvr-") as tmp_dir:
            assets = self.write_assets(directory=tmp_dir)
            if len(assets) == 0:
                raise InternalException("No assets written")
            if len(assets) > 1:
                # TODO support zipping multiple assets
                raise FeatureUnsupportedException("Multi-file responses not yet supported")
            asset = assets.popitem()[1]
            if "assets" in asset:
                _log.info("Got item instead of asset.")
                if len(asset["assets"]) > 1:
                    raise FeatureUnsupportedException("Multi-file responses not yet supported")
                asset = asset["assets"].popitem()[1]
            path = Path(asset["href"])
            path = Path(urljoin(tmp_dir + "/", asset["href"])) if not path.is_absolute() else path
            mimetype = asset.get("type")
            return send_from_directory(path.parent, path.name, mimetype=mimetype)

    def get_mimetype(self, default="application/octet-stream"):
        return IOFORMATS.get_mimetype(self.format, default=default)

    def add_workspace_export(self, workspace_id: str, merge: Optional[str]):
        # TODO: should probably return a copy (like with_format) but does not work well with evaluate() returning
        #  results stored in env[ENV_SAVE_RESULT] instead of what ultimately comes out of the process graph.
        self._workspace_exports.append(self.WorkspaceExport(workspace_id, merge))

    @property
    def workspace_exports(self) -> Iterable["SaveResult.WorkspaceExport"]:
        return self._workspace_exports

    @deprecated(reason="use workspace_exports instead", version="0.115.0")
    def export_workspace(
        self,
        workspace_repository: WorkspaceRepository,
        hrefs: List[str],
        default_merge: str,
        remove_original: bool = False,
    ):
        for export in self._workspace_exports:
            workspace = workspace_repository.get_by_id(export.workspace_id)

            merge = export.merge

            if merge is None:
                merge = default_merge
            elif merge == "":
                merge = "."

            for href in hrefs:
                uri_parts = urlparse(href)

                if not uri_parts.scheme or uri_parts.scheme.lower() == "file":
                    workspace.import_file(Path(uri_parts.path), merge, remove_original)
                elif uri_parts.scheme == "s3":
                    workspace.import_object(href, merge, remove_original)
                else:
                    raise ValueError(f"unsupported scheme {uri_parts.scheme} for {href}; supported are: file, s3")

    @dataclass
    class WorkspaceExport:
        workspace_id: str
        merge: Optional[str]

    def get_save_result_hints(self) -> SaveResultHints:
        return SaveResultHints(node_id=self._pg_node_id)


def clean_parquet_column_name(name: str):
    # Could not find official spec for this, but cleaning just for consistency
    # https://geoparquet.org/releases/v1.0.0/#column-metadata
    return re.sub(r"[()/\\]", "_", name)


def get_temp_file(suffix="", prefix="openeo-pydrvr-"):
    # TODO: make sure temp files are cleaned up when read
    fd, filename = tempfile.mkstemp(suffix=suffix, prefix=prefix)
    os.close(fd)
    return filename

class RasterCubeResult(SaveResult):

    DEFAULT_FORMAT = "GTiff"

    def __init__(
        self,
        cube: DriverDataCube,
        format: Optional[str] = None,
        *,
        options: Optional[dict] = None,
        pg_node_id: Optional[str] = None,
    ):
        """
        :param pg_node_id: node id of the active `save_result` process graph node
        """
        super().__init__(format=format, options=options, pg_node_id=pg_node_id)
        self.cube = cube

    # TODO: simplify the back and forth between save_result and write_assets?

    def save_result(self, filename: str) -> str:
        # TODO: port to write_assets
        return self.cube.save_result(filename=filename, format=self.format, format_options=self.options)

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        """
        Save generated assets into a directory, return asset metadata.
        TODO: can an asset also be a full STAC item? In principle, one openEO job can either generate a full STAC collection, or one STAC item with multiple assets...

        :return: STAC assets dictionary: https://github.com/radiantearth/stac-spec/blob/master/item-spec/item-spec.md#assets
        """
        # TODO: eliminate geopyspark-driver specific hasattr sniffing and make this a proper interface in some way
        if hasattr(self.cube, "write_assets"):
            return self.cube.write_assets(
                # TODO: code smell: filename=directory?
                filename=directory,
                format=self.format,
                format_options=self.options,
                **filter_supported_kwargs(
                    callable=self.cube.write_assets, save_result_hints=self.get_save_result_hints()
                ),
            )
        else:
            filename = self.cube.save_result(filename=directory, format=self.format, format_options=self.options)
            return {filename:{"href":filename}}

    def create_flask_response(self) -> Response:
        # TODO: clean up temp file
        # TODO: port to write_assets
        suffix = ".save_result"
        if (save_result_hints := self.get_save_result_hints()) and save_result_hints.node_id:
            suffix += f".{save_result_hints.safe_node_id()}"
        if self.format in IOFORMATS and (extension := IOFORMATS.get(self.format).extension):
            suffix += f".{extension}"
        else:
            suffix += f".{self.format.lower()}"
        filename = get_temp_file(suffix=suffix)
        filename = self.save_result(filename)
        mimetype = self.get_mimetype()
        return send_from_directory(os.path.dirname(filename), os.path.basename(filename), mimetype=mimetype)


# Legacy alias ("image collection" is an outdated concept from very early openEO times)
ImageCollectionResult = RasterCubeResult


class VectorCubeResult(SaveResult):
    # TODO merge implementation with RasterCubeResult?

    DEFAULT_FORMAT = "GeoJSON"

    def __init__(
        self,
        cube: DriverVectorCube,
        format: Optional[str],
        *,
        options: Optional[dict] = None,
        pg_node_id: Optional[str] = None,
    ):
        """
        :param pg_node_id: node id of the active `save_result` process graph node
        """
        super().__init__(format=format, options=options, pg_node_id=pg_node_id)
        self.cube = cube

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        return self.cube.write_assets(
            directory=directory,
            format=self.format,
            options=self.options,
            save_result_hints=self.get_save_result_hints(),
        )

    def create_flask_response(self) -> Response:
        with tempfile.TemporaryDirectory(prefix="openeo-pydrvr-") as tmp_dir:
            # TODO: We should treat the directory parameter as an actual directory. (Open-EO/openeo-geopyspark-driver#888)
            assets = self.write_assets(directory=tmp_dir + "/out")
            if len(assets) == 0:
                raise InternalException("No assets written")
            if len(assets) > 1:
                # TODO support zipping multiple assets
                raise FeatureUnsupportedException("Multi-file responses not yet supported")
            asset = assets.popitem()[1]
            path = Path(asset["href"])
            mimetype = asset.get("type")
            assert path.relative_to(tmp_dir)
            return send_from_directory(path.parent, path.name, mimetype=mimetype)


class MlModelResult(SaveResult):
    # TODO merge implementation with RasterCubeResult?

    def __init__(self, ml_model: DriverMlModel, *, options: Optional[dict] = None, pg_node_id: Optional[str] = None):
        """
        :param pg_node_id: node id of the active `save_result` process graph node
        """
        super().__init__(options=options, pg_node_id=pg_node_id)
        self.ml_model = ml_model

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        return self.ml_model.write_assets(
            directory=directory,
            **filter_supported_kwargs(
                callable=self.ml_model.write_assets, save_result_hints=self.get_save_result_hints()
            ),
        )

    def get_model_metadata(self, directory: Union[str, Path]) -> Dict[str, typing.Any]:
        return self.ml_model.get_model_metadata(directory=directory)

    def create_flask_response(self) -> Response:
        return self.flask_response_from_write_assets()


class JSONResult(SaveResult):
    def __init__(self, data, *, format: str = "json", options: Optional[dict] = None, pg_node_id: Optional[str] = None):
        """
        :param pg_node_id: node id of the active `save_result` process graph node
        """
        super().__init__(format=format, options=options, pg_node_id=pg_node_id)
        self.data = data

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        """
        Save generated assets into a directory, return asset metadata.
        TODO: can an asset also be a full STAC item? In principle, one openEO job can either generate a full STAC collection, or one STAC item with multiple assets...

        :return: STAC assets dictionary: https://github.com/radiantearth/stac-spec/blob/master/item-spec/item-spec.md#assets
        """

        def json_serial(obj):
            """JSON serializer for objects not serializable by default json code"""

            if isinstance(obj, (datetime, date)):
                return obj.isoformat()
            else:
                return str(obj)



        # TODO: There is something wrong here: arg is called `directory`,
        #       but implementation and actual usage handles it as a file path (take parent to get directory)
        output_dir = Path(directory).parent
        output_file = output_dir / "result.json"
        with open(output_file, 'w') as f:
            import json
            json.dump(self.prepare_for_json(), f,default=json_serial)
        return {"result.json":{
            "href":str(output_file),
            "roles": ["data"],
            "type": "application/json",
            "description": "json result generated by openEO"
            }}

    def get_data(self):
        return self.data

    def prepare_for_json(self):
        return replace_nan_values(self.get_data())

    def create_flask_response(self) -> Response:
        return jsonify(self.prepare_for_json())


class AggregatePolygonResult(JSONResult):  # TODO: if it supports NetCDF and CSV, it's not a JSONResult
    """
    Container for timeseries result of `aggregate_polygon` process (aka "zonal stats")

    Expects internal representation of timeseries as nested structure:

        dict mapping timestamp (str) to:
            a list, one item per polygon:
                a list, one float per band

    """

    # TODO #71 #114 EP-3981 port this to proper vector cube support

    def __init__(
        self,
        timeseries: Dict[int, List[List[Any]]],
        regions: Union[GeometryCollection, DriverVectorCube],
        metadata: CollectionMetadata = None,
    ):
        """
        :param timeseries: {timestamp: [geometries, bands]}
            Where geometries are in the same order as the geometries in 'regions'.
        :param regions: GeometryCollection or DriverVectorCube
        :param metadata: CollectionMetadata
        """
        super().__init__(data=timeseries)
        if not isinstance(regions, (GeometryCollection, DriverVectorCube)):
            # TODO: raise exception instead of warning? Emile: 'regions' could be str in geopyspark unit tests.
            _log.warning(
                f"AggregatePolygonResult: GeometryCollection or DriverVectorCube expected but got {type(regions)}"
            )
        self._regions = regions
        self._metadata = metadata
        # TODO #298 this "raster:bands" helper is old-style
        #      and just used for "statistics" which moved to the common metadata in v2
        self.raster_bands = None

    def get_data(self):
        if self.is_format('covjson', 'coveragejson'):
            return self.to_covjson()
        # By default, keep original (proprietary) result format
        return self.data

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        """
        Save generated assets into a directory, return asset metadata.
        TODO: can an asset also be a full STAC item? In principle, one openEO job can either generate a full STAC collection, or one STAC item with multiple assets...

        :return: STAC assets dictionary: https://github.com/radiantearth/stac-spec/blob/master/item-spec/item-spec.md#assets
        """
        # TODO: There is something wrong here: arg is called `directory`,
        #       but implementation and actual usage handles it as a file path (take parent to get directory)
        directory = Path(directory).parent
        filename = str(directory / "timeseries.json")
        asset = {
            "roles": ["data"],
            "type": "application/json"
        }
        if self.is_format('netcdf', 'ncdf'):
            filename = str(directory / "timeseries.nc")
            self.to_netcdf(filename)
            asset["type"] = IOFORMATS.get_mimetype(self.format)
        elif self.is_format('csv'):
            filename = str(directory / "timeseries.csv")
            self.to_csv(filename)
            asset["type"] = IOFORMATS.get_mimetype(self.format)
        elif self.is_format('parquet'):
            filename = str(directory / "timeseries.parquet")
            self.to_geoparquet(filename)
            asset["type"] = IOFORMATS.get_mimetype(self.format)
        else:
            import json
            with open(filename, 'w') as f:
                json.dump(self.prepare_for_json(), f)
        asset["href"] = filename

        if self._metadata is not None:
            if self._metadata.has_band_dimension():
                bands = [b._asdict() for b in self._metadata.bands]
                asset["bands"] = bands
            if self._metadata.has_temporal_dimension():
                start_datetime, end_datetime = self._metadata.temporal_dimension.extent
                asset["start_datetime"] = start_datetime
                asset["end_datetime"] = end_datetime

        the_file = Path(filename)
        if the_file.exists():
            size_in_bytes = the_file.stat().st_size
            asset["file:size"] = size_in_bytes

        if self.raster_bands is not None:
            asset["raster:bands"] = self.raster_bands

        return {str(Path(filename).name): asset}

    def create_flask_response(self) -> Response:
        if self.is_format('netcdf', 'ncdf'):
            filename = self.to_netcdf()
            return send_from_directory(
                os.path.dirname(filename),
                os.path.basename(filename),
                mimetype=IOFORMATS.get_mimetype(self.format),
            )

        if self.is_format('csv'):
            filename = self.to_csv()
            return send_from_directory(
                os.path.dirname(filename),
                os.path.basename(filename),
                mimetype=IOFORMATS.get_mimetype(self.format),
            )

        if self.is_format('parquet'):
            filename = self.to_geoparquet()
            return send_from_directory(
                os.path.dirname(filename),
                os.path.basename(filename),
                mimetype=IOFORMATS.get_mimetype(self.format),
            )

        return super().create_flask_response()

    def _create_point_timeseries_xarray(self, feature_ids, timestamps, lats, lons, averages_by_feature):
        #xarray breaks with timezone aware dates: https://github.com/pydata/xarray/issues/1490
        band_names = [f"band_{band}" for band in range(averages_by_feature.shape[2])] if len(averages_by_feature.shape) > 2 else ["band_0"]

        if self._metadata is not None and self._metadata.has_band_dimension():
            band_names = self._metadata.band_names

        time_index = pd.to_datetime(timestamps,utc=False).tz_convert(None)
        if len(averages_by_feature.shape) == 3:
            array_definition = {'t': time_index}
            for band in range(averages_by_feature.shape[2]):
                data = averages_by_feature[:, :, band]
                array_definition[band_names[band]] =  (('feature', 't'), data)
            the_array = xarray.Dataset(array_definition)
        else:
            the_array = xarray.Dataset({
                'avg': (('feature', 't'), averages_by_feature),
                't': time_index})

        the_array = the_array.dropna(dim='t',how='all')
        the_array = the_array.sortby('t')

        the_array.coords['lat'] = (('feature'),lats)
        the_array.coords['lon'] = (('feature'), lons)
        the_array.coords['feature_names'] = (('feature'), feature_ids)

        the_array.variables['lat'].attrs['units'] = 'degrees_north'
        the_array.variables['lat'].attrs['standard_name'] = 'latitude'
        the_array.variables['lon'].attrs['units'] = 'degrees_east'
        the_array.variables['lon'].attrs['standard_name'] = 'longitude'
        the_array.variables['t'].attrs['standard_name'] = 'time'
        the_array.attrs['Conventions'] = 'CF-1.8'
        the_array.attrs['source'] = 'Aggregated timeseries generated by openEO GeoPySpark backend.'
        return the_array

    def to_netcdf(self, destination: Optional[str] = None) -> str:
        if isinstance(self._regions, GeometryCollection):
            points = [r.representative_point() for r in self._regions.geoms]
            feature_ids = ["feature_%d" % i for i in range(len(self._regions.geoms))]
        elif isinstance(self._regions, DriverVectorCube):
            points = [r.representative_point() for r in self._regions.get_geometries()]
            feature_ids = self._regions.get_ids()
            feature_ids = (
                list(feature_ids)
                if feature_ids is not None
                else ["feature_%d" % i for i in range(self._regions.geometry_count())]
            )
        else:
            raise ValueError(
                f"AggregatePolygonResult: GeometryCollection or DriverVectorCube expected but got {type(self._regions)}"
            )

        lats = [p.y for p in points]
        lons = [p.x for p in points]

        values = self.get_data().values()
        if self._metadata is not None and self._metadata.has_band_dimension():
            bandcount = len(self._metadata.bands)
        else:
            bandcount = max([max([len(bands)  for bands in feature_bands]) for feature_bands in values])
            if bandcount == 0:
                bandcount = 1
        fill_value = np.full((bandcount),fill_value=np.nan)

        cleaned_values =  [[bands if len(bands)>0 else fill_value for bands in feature_bands ] for feature_bands in values]
        time_feature_bands_array = np.array(list(cleaned_values))
        #time_feature_bands_array[time_feature_bands_array == []] = [np.nan, np.nan]
        assert len(feature_ids) == time_feature_bands_array.shape[1]
        #if len(time_feature_bands_array.shape) == 3:
        #    nb_bands = time_feature_bands_array.shape[2]
        feature_time_bands_array = np.swapaxes(time_feature_bands_array,0,1)
        array = self._create_point_timeseries_xarray(feature_ids, list(self.get_data().keys()), lats, lons, feature_time_bands_array)
        comp = dict(zlib=True, complevel=5)
        encoding = {var: comp for var in array.data_vars}
        if destination is None:
            filename = get_temp_file(suffix=".netcdf")
        else:
            filename = destination
        try:
            array.to_netcdf(filename,encoding=encoding)
        except Exception as e:
            _log.error(f"Writing failed for this array: {array}", exc_info=True)
            raise OpenEOApiException(f"Failed to write aggregated timeseries to netCDF file at {destination} due to {e}. Check the logging for more info.")
        return filename

    def to_csv(self, destination=None):
        nb_bands = max([len(item) for sublist in self.get_data().values() for item in sublist])

        date_band_dict = {}

        for date, polygon_results in self.get_data().items():
            if nb_bands > 1:
                for i in range(0, nb_bands):
                    date_band = date + '__' + str(i + 1).zfill(2)
                    date_band_dict[date_band] = [(p[i] if p else None) for p in polygon_results]
            else:
                date_band_dict[date] = [(p[0] if p else None) for p in polygon_results]

        if destination is None:
            filename = get_temp_file(suffix=".csv")
        else:
            filename = destination

        pd.DataFrame(date_band_dict).to_csv(filename, index=False)

        return filename

    def to_covjson(self) -> dict:
        """
        Convert internal timeseries structure to Coverage JSON structured dict
        """
        if self.data is None:
            return {}

        if isinstance(self._regions, GeometryCollection):
            # Convert GeometryCollection to list of GeoJSON Polygon coordinate arrays
            polygons = [p["coordinates"] for p in shapely.geometry.mapping(self._regions)["geometries"]]
        else:
            polygons = [shapely.geometry.mapping(g)["coordinates"] for g in self._regions.get_geometries()]

        # TODO make sure timestamps are ISO8601 (https://covjson.org/spec/#temporal-reference-systems)
        timestamps = sorted(self.data.keys())

        # Count bands in timestamp data
        # TODO get band count and names from metadata
        band_counts = set(len(polygon_data) for ts_data in self.data.values() for polygon_data in ts_data)
        band_counts.discard(0)
        if len(band_counts) != 1:
            raise ValueError("Multiple band counts in data: {c}".format(c=band_counts))
        band_count = band_counts.pop()

        # build parameter value array (one for each band)
        actual_timestamps = []
        param_values = [[] for _ in range(band_count)]
        for ts in timestamps:
            ts_data = self.data[ts]
            if len(ts_data) != len(polygons):
                _log.warning("Expected {e} polygon results, but got {g}".format(e=len(polygons), g=len(ts_data)))
                continue
            if all(len(polygon_data) != band_count for polygon_data in ts_data):
                # Skip timestamps without any complete data
                # TODO: also skip timestamps with only NaNs?
                continue
            actual_timestamps.append(ts)
            for polygon_data in ts_data:
                if len(polygon_data) == band_count:
                    for b, v in enumerate(polygon_data):
                        param_values[b].append(v)
                else:
                    for b in range(band_count):
                        param_values[b].append(np.nan)

        domain = {
            "type": "Domain",
            "domainType": "MultiPolygonSeries",
            "axes": {
                "t": {"values": actual_timestamps},
                "composite": {
                    "dataType": "polygon",
                    "coordinates": ["x", "y"],
                    "values": polygons,
                },
            },
            "referencing": [
                {
                    "coordinates": ["x", "y"],
                    "system": {
                        "type": "GeographicCRS",
                        "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",  # TODO check CRS
                    }
                },
                {
                    "coordinates": ["t"],
                    "system": {"type": "TemporalRS", "calendar": "Gregorian"}
                }
            ]
        }
        parameters = {
            "band{b}".format(b=band): {
                "type": "Parameter",
                "observedProperty": {"label": {"en": "Band {b}".format(b=band)}},
                # TODO: also add unit properties?
            }
            for band in range(band_count)
        }
        shape = (len(actual_timestamps), len(polygons))
        ranges = {
            "band{b}".format(b=band): {
                "type": "NdArray",
                "dataType": "float",
                "axisNames": ["t", "composite"],
                "shape": shape,
                "values": param_values[band],
            }
            for band in range(band_count)
        }
        return {
            "type": "Coverage",
            "domain": domain,
            "parameters": parameters,
            "ranges": ranges
        }

    def _parquet_band_names(self, count: Optional[int]) -> List[str]:
        if (
            self._metadata is not None
            and self._metadata.has_band_dimension()
            and (count is None or len(self._metadata.bands) == count)
        ):
            return self._metadata.band_names
        return [f"band_{i}" for i in range(count or 0)]

    def to_geoparquet(self, destination: Optional[str] = None) -> str:
        filename = destination or get_temp_file(suffix=".parquet")

        flattened = []
        n_band_values = None
        for timestamp, features in self.get_data().items():
            for feature_index, band_values in enumerate(features):
                n_band_values = len(band_values)
                flattened.append((timestamp, feature_index, *band_values))

        band_names = self._parquet_band_names(n_band_values)
        stats = pd.DataFrame.from_records(flattened,
                                          columns=['date', 'feature_index'] + band_names)

        # TODO: support other geometry types?
        if not isinstance(self._regions, DriverVectorCube):
            raise NotImplementedError(type(self._regions))

        # TODO: avoid accessing _geometries to combine _regions and CSV
        gdf = self._regions._geometries

        (gpd.GeoDataFrame(stats.join(gdf, on='feature_index'))
         .rename(columns=clean_parquet_column_name)
         .to_parquet(filename))
        return filename

    def to_driver_vector_cube(self) -> DriverVectorCube:
        if isinstance(self._regions, GeometryCollection):
            shapely_geometries: typing.Sequence[BaseGeometry] = [g for g in self._regions]
            geometries: gpd.GeoDataFrame = gpd.GeoDataFrame(geometry=shapely_geometries)
        elif isinstance(self._regions, DriverVectorCube):
            shapely_geometries: typing.Sequence[BaseGeometry] = self._regions.get_geometries()
            geometries = gpd.GeoDataFrame(geometry=shapely_geometries)
        elif self._regions is None:
            return DriverVectorCube(geometries=gpd.GeoDataFrame(geometry=[]), cube=None)
        else:
            raise ValueError(f"Unsupported regions type: {type(self._regions)}, value: {self._regions}")
        # self._data is {timestamp: [geometries, bands]}
        # Convert to np.array with dimensions (geometries, timestamps, bands)
        cube: Optional[xarray.DataArray] = None
        data = self.get_data()
        if data:
            timestamps = sorted(self.data.keys())
            band_count = len(self.data[timestamps[0]][0])
            data = np.full((len(shapely_geometries), len(timestamps), band_count), np.nan)
            for t, ts in enumerate(timestamps):
                for g, polygon_data in enumerate(self.data[ts]):
                    data[g, t, :] = polygon_data
            coords = {
                DriverVectorCube.DIM_GEOMETRY: list(range(len(shapely_geometries))),
                DriverVectorCube.DIM_TIME: timestamps,
            }
            dims = [DriverVectorCube.DIM_GEOMETRY, DriverVectorCube.DIM_TIME, DriverVectorCube.DIM_BANDS]
            cube = xarray.DataArray(data=data, coords=coords, dims=dims)
        return DriverVectorCube(geometries=geometries, cube=cube)


class AggregatePolygonResultCSV(AggregatePolygonResult):
    # TODO #71 #114 EP-3981 port this to proper vector cube support
    # TODO: this is a openeo-geopyspark-driver related/specific implementation, move it over there?

    def __init__(self, csv_dir, regions: Union[GeometryCollection, DriverVectorCube, BaseGeometry], metadata: CollectionMetadata = None):
        super().__init__(timeseries=None, regions=regions, metadata=metadata)
        self._csv_dir = csv_dir

    def _stats_dataframe(self) -> pd.DataFrame:
        """
        The aggregated statistics, with the columns `date`, `feature_index` and one column per band.

        Reads the CSV files in `csv_dir`. Subclasses that get their statistics from somewhere else
        (e.g. Parquet files or memory) can override this, so that `get_data` and everything built on it
        does not need CSV files. The result must not be modified by the caller.
        """
        paths = list(glob.glob(os.path.join(self._csv_dir, "*.csv")))
        _log.info(f"Parsing intermediate timeseries results: {paths}")
        if len(paths) == 0:
            raise OpenEOApiException(
                status_code=500,
                code="EmptyResult",
                message=f"aggregate_spatial did not generate any output, intermediate output path on the server: {self._csv_dir}",
            )
        return pd.concat(map(pd.read_csv, paths))

    def get_data(self):
        if self.data is None:
            df = self._stats_dataframe()
            features = df.feature_index.unique()
            # Integer indices: int64 when read from CSV, but possibly another integer type from another source (e.g. int32 in Parquet)
            if pd.api.types.is_integer_dtype(features.dtype):
                # TODO: This logic might get cleaned up when one kind ove vector cube is used everywhere
                if isinstance(self._regions, DriverVectorCube):
                    amount_of_regions = len(self._regions.get_geometries())
                elif isinstance(self._regions, str):
                    # TODO: DelayedVector support was removed: find out if/when regions can still be a str
                    raise ValueError(
                        f"AggregatePolygonResultCSV: regions as str (path) is no longer supported: {self._regions!r}"
                    )
                elif isinstance(self._regions, GeometryCollection):
                    amount_of_regions = len(self._regions.geoms)
                else:
                    _log.warning("Using polygon with largest index to estimate how many input polygons there where.")
                    amount_of_regions = features.max() + 1
                features = np.arange(0, amount_of_regions)
            else:
                features.sort()

            # Group once instead of scanning the complete time series for each date.
            # Keep the first-seen date order and align missing features with NaN.
            self.data = {
                pd.to_datetime(date)
                .tz_convert("UTC")
                .strftime("%Y-%m-%dT%XZ"): self._rows_for_date(df, indices, features)
                .values.tolist()
                for date, indices in df.groupby("date", sort=False, observed=True, dropna=False).indices.items()
            }

            self._set_raster_band_statistics(df)

        if self.is_format('covjson', 'coveragejson'):
            return self.to_covjson()
        return self.data

    @staticmethod
    def _rows_for_date(df: pd.DataFrame, indices, features) -> pd.DataFrame:
        # Select rows before copying columns so only one date's data is materialized.
        return df.iloc[indices].drop(columns="date").set_index("feature_index").reindex(features)

    def _set_raster_band_statistics(self, df: pd.DataFrame) -> None:
        def stats(series: pd.Series) -> dict:
            return {
                "statistics": {
                    "mean": series.mean(),
                    "minimum": series.min(),
                    "maximum": series.max(),
                    "stddev": series.std(),
                    "valid_percent": 100.0 * series.count() / len(series) if len(series) else None,
                }
            }

        self.raster_bands = [stats(df[band]) for band in df.columns[2:]]

    # Group dates to reuse Parquet dictionaries for repeated feature columns.
    # Limit the number of Arrow tables too, for time series with very few features.
    _PARQUET_ROW_GROUP_SIZE = 500_000
    _PARQUET_MAX_DATES_PER_GROUP = 128

    def to_geoparquet(self, destination: Optional[str] = None) -> str:
        """Write time series in row groups without constructing Python lists of all observations."""
        if self.data is not None or not isinstance(self._regions, DriverVectorCube):
            return super().to_geoparquet(destination)

        import pyarrow as pa
        from pyarrow.parquet import ParquetWriter

        try:
            # GeoDataFrame.to_arrow does not include file-level GeoParquet metadata.
            from geopandas.io.arrow import _geopandas_to_arrow
        except ImportError:
            return super().to_geoparquet(destination)

        df = self._stats_dataframe()
        self._set_raster_band_statistics(df)
        regions = self._regions._geometries
        features = (
            pd.RangeIndex(len(regions))
            if pd.api.types.is_integer_dtype(df.feature_index)
            else pd.Index(df.feature_index.unique()).sort_values()
        )
        bands = self._parquet_band_names(len(df.columns) - 2)
        groups = df.groupby("date", sort=False).indices
        if not groups:
            raise OpenEOApiException(
                status_code=500, code="EmptyResult", message="aggregate_spatial returned no dates."
            )

        # Match the numeric types inferred from Python records. Missing features introduce NaNs
        # even if the first date contains only integers. All groups must have the same schema.
        dtype = np.result_type(*df.dtypes.iloc[2:])
        if dtype.kind == "f" or any(len(indices) != len(features) for indices in groups.values()):
            dtype = np.dtype("float64")
        elif dtype.kind == "i":
            dtype = np.dtype("int64")

        def observations():
            for date, indices in groups.items():
                values = self._rows_for_date(df, indices, features)
                stats = pd.DataFrame(values.to_numpy(dtype=dtype), columns=bands)
                stats.insert(0, "feature_index", np.arange(len(features)))
                stats.insert(0, "date", pd.to_datetime(date).tz_convert("UTC").strftime("%Y-%m-%dT%XZ"))
                yield stats

        # The first date includes every region. Use GeoPandas' Parquet encoder once for
        # the file metadata, WKB and feature properties, then reuse those Arrow arrays.
        dates = observations()
        first = next(dates)
        frame = gpd.GeoDataFrame(first.join(regions, on="feature_index")).rename(columns=clean_parquet_column_name)
        table = _geopandas_to_arrow(frame, index=False)
        attributes = table.columns[len(first.columns) :]
        filename = destination or get_temp_file(suffix=".parquet")
        with ParquetWriter(filename, table.schema, compression="zstd") as writer:
            pending = [table]
            for stats in dates:
                if (
                    len(pending) * len(features) >= self._PARQUET_ROW_GROUP_SIZE
                    or len(pending) >= self._PARQUET_MAX_DATES_PER_GROUP
                ):
                    writer.write_table(pa.concat_tables(pending))
                    pending.clear()
                columns = pa.Table.from_pandas(stats, preserve_index=False).columns
                pending.append(pa.Table.from_arrays(columns + attributes, schema=table.schema))
            writer.write_table(pa.concat_tables(pending))
        return filename

    def _feature_id_mapping(self) -> Optional[dict]:
        feature_id_property = self._feature_id_column_name()
        if not feature_id_property:
            # Use this by default to not change anything to existing CSV outputs.
            return None
        if not isinstance(self._regions, DriverVectorCube):
            _log.warning(
                f"save_result: 'feature_id_property' was specified, but regions are not a DriverVectorCube ({type(self._regions)})."
            )
            return None
        values = self._regions.get_band_values(feature_id_property)
        if values is None:
            _log.warning(
                f"save_result: a feature_id_property '{feature_id_property}' was specified,"
                f" but could not find it in the vector cube: {self._regions}."
            )
            return None
        return {
            str(i): None if pd.api.types.is_scalar(value) and pd.isna(value) else value
            for i, value in enumerate(values)
        }

    def _feature_id_column_name(self) -> Optional[str]:
        # default would be "id" if the feature needs to be enabled by default
        return self.options.get("feature_id_property")

    def to_csv(self, destination: Union[str, Path, None] = None) -> Union[str, Path, None]:
        csv_paths = glob.glob(os.path.join(self._csv_dir, "*.csv"))
        if not csv_paths:
            _log.warning(f"save_result: no csv files found at expected location: {self._csv_dir}")
            return

        id_mapping = self._feature_id_mapping()
        if len(csv_paths) == 1 and id_mapping is None:
            if destination is None:
                return csv_paths[0]
            shutil.copy(csv_paths[0], destination)
            return destination

        if destination is None:
            destination = get_temp_file(suffix=".csv")
        with open(destination, "w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            for filename in csv_paths:
                with open(filename, encoding="utf-8", newline="") as source:
                    if id_mapping is None:
                        if output.tell():
                            next(source, None)  # Skip repeated header.
                        shutil.copyfileobj(source, output)
                        continue

                    # Attach feature IDs while merging, without re-reading the output
                    # or parsing and reformatting the numeric observation columns.
                    reader = csv.reader(source)
                    header = next(reader, None)
                    if not header:
                        continue
                    index = header.index("feature_index")
                    name = self._feature_id_column_name()
                    if name not in header:
                        header.append(name)
                    target = header.index(name)
                    if not output.tell():
                        writer.writerow(header)
                    for row in reader:
                        if not row:
                            continue
                        value = id_mapping.get(row[index])
                        if target == len(row):
                            row.append(value)
                        else:
                            row[target] = value
                        writer.writerow(row)
        return destination


class AggregatePolygonSpatialResult(SaveResult):
    """
    Container for result of `aggregate_polygon` process (aka "zonal stats") for a spatial layer.
    """
    # TODO #71 #114 EP-3981 replace with proper VectorCube implementation

    DEFAULT_FORMAT = "JSON"

    def __init__(
        self,
        csv_dir: Union[str, Path],
        regions: Union[GeometryCollection, DriverVectorCube],
        metadata: Optional[CollectionMetadata] = None,
        *,
        format: Optional[str] = None,
        options: Optional[dict] = None,
        pg_node_id: Optional[str] = None,
    ):
        super().__init__(format=format, options=options, pg_node_id=pg_node_id)
        self._csv_dir = Path(csv_dir)
        self._regions = regions
        self._metadata = metadata

    @staticmethod
    def _band_values_by_geometry(df: pd.DataFrame) -> List[List[float]]:
        df.index = df.feature_index
        df.sort_index(inplace=True)
        return df.drop(columns="feature_index").values.tolist()

    def _stats_dataframe(self) -> pd.DataFrame:
        """
        The aggregated statistics: one row per feature, identified by the `feature_index` column.

        Reads the CSV file. Subclasses that get their statistics from somewhere else
        (e.g. Parquet files or memory) can override this, so that JSON, GeoParquet and vector cube conversions
        do not need a CSV file. Callers may modify the result, so it should not be shared.
        """
        return pd.read_csv(self._csv_path())

    def prepare_for_json(self) -> List[List[float]]:
        return self._band_values_by_geometry(self._stats_dataframe())

    def _csv_path(self) -> str:
        csv_paths = glob.glob(f"{self._csv_dir}/*.csv")
        # could support multiple files but currently assumes coalesce(1)
        assert len(csv_paths) == 1, f"expected exactly one CSV file at {self._csv_dir}"
        return csv_paths[0]

    def create_flask_response(self) -> Response:
        if self.is_format("json"):
            return jsonify(self.prepare_for_json())
        elif self.is_format("csv"):
            csv_path = self._csv_path()
            return send_from_directory(
                os.path.dirname(csv_path),
                os.path.basename(csv_path),
                mimetype=IOFORMATS.get_mimetype(self.format),
            )
        elif self.is_format("parquet"):
            filename = self.to_geoparquet()
            return send_from_directory(
                os.path.dirname(filename),
                os.path.basename(filename),
                mimetype=IOFORMATS.get_mimetype(self.format),
            )
        else:
            raise FeatureUnsupportedException(f"Unsupported output format {self.format};"
                                              f" supported are: JSON, CSV and Parquet")

    def to_geoparquet(self, destination: Optional[str] = None) -> str:
        filename = destination or get_temp_file(suffix=".parquet")

        # TODO: support other geometry types?
        if not isinstance(self._regions, DriverVectorCube):
            raise NotImplementedError(type(self._regions))

        # TODO: avoid accessing _geometries to combine _regions and CSV
        gdf = self._regions._geometries.copy()
        gdf['feature_index'] = gdf.index

        stats = self._stats_dataframe()

        (gdf
         .join(stats.set_index('feature_index'), on='feature_index')
         .rename(columns=clean_parquet_column_name)
         .to_parquet(filename))
        # TODO: Is naming restriction required for parquet files?

        return filename

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        # TODO: There is something wrong here: arg is called `directory`,
        #       but implementation and actual usage handles it as a file path (take parent to get directory)
        directory = Path(directory).parent

        asset = {
            "roles": ["data"]
        }

        if self.is_format("json"):
            filename = str(directory / "timeseries.json")
            asset["type"] = IOFORMATS.get_mimetype(self.format)

            import json
            with open(filename, 'w') as f:
                json.dump(self.prepare_for_json(), f)
        elif self.is_format("csv"):
            filename = str(directory / "timeseries.csv")
            asset["type"] = IOFORMATS.get_mimetype(self.format)

            if self.options.get("use_s3proxy"):
                # S3 proxy is active: upload directly via S3 client instead of via a mounted bucket.
                s3_client = self.options.get("s3_client")
                bucket = self.options.get("s3_bucket")
                if s3_client is None:
                    raise ValueError("use_s3proxy is set but no s3_client was provided in options")
                if not bucket:
                    raise ValueError("use_s3proxy is set but no s3_bucket was provided in options")
                s3_key = filename.strip("/")
                _log.info(f"use_s3proxy active: uploading {self._csv_path()!r} to s3://{bucket}/{s3_key}")
                s3_client.upload_file(self._csv_path(), bucket, s3_key)
                filename = f"s3://{bucket}/{s3_key}"
            else:
                shutil.copy(self._csv_path(), filename)
        elif self.is_format("parquet"):
            filename = str(directory / "timeseries.parquet")
            asset["type"] = IOFORMATS.get_mimetype(self.format)

            self.to_geoparquet(destination=filename)
        else:
            raise FeatureUnsupportedException(f"Unsupported output format {self.format};"
                                              f" supported are: JSON, CSV and Parquet")

        asset["href"] = filename

        if self._metadata is not None and self._metadata.has_band_dimension():
            bands = [b._asdict() for b in self._metadata.bands]
            asset["bands"] = bands

        return {str(Path(filename).name): asset}

    def fit_class_random_forest(
        self,
        target: dict,
        num_trees: int = 100,
        max_variables: Optional[Union[int, str]] = None,
        seed: Optional[int] = None,
    ) -> DriverMlModel:
        # TODO: this method belongs eventually under DriverVectorCube
        raise NotImplementedError

    def fit_class_catboost(
        self,
        target: dict,
        iterations: int = 5,
        depth=5,
        border_count=254,
        seed=0,
    ) -> DriverMlModel:
        # TODO: this method belongs eventually under DriverVectorCube
        raise NotImplementedError

    def _get_geodataframe(self) -> gpd.GeoDataFrame:
        if isinstance(self._regions, DriverVectorCube):
            gdf = gpd.GeoDataFrame(geometry=self._regions.get_geometries())
        elif isinstance(self._regions, GeometryCollection):
            gdf = gpd.GeoDataFrame(geometry=list(self._regions.geoms))
        elif isinstance(self._regions, BaseGeometry):
            gdf = gpd.GeoDataFrame(geometry=[self._regions])
        else:
            raise NotImplementedError
        gdf["feature_index"] = gdf.index
        stats: pd.DataFrame = self._stats_dataframe()
        gdf = gdf.join(stats.set_index("feature_index"), on="feature_index")
        return gdf.drop(columns=["feature_index"])

    def to_driver_vector_cube(self) -> DriverVectorCube:
        gdf = self._get_geodataframe()
        return DriverVectorCube.from_geodataframe(gdf, dimension_name="bands")


class MultipleFilesResult(SaveResult):
    def __init__(self, format: str, *files: Path):
        super().__init__(format=format)
        self.files = list(files)

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        """
        Save generated assets into a directory, return asset metadata.
        TODO: can an asset also be a full STAC item? In principle, one openEO job can either generate a full STAC collection, or one STAC item with multiple assets...

        :return: STAC assets dictionary: https://github.com/radiantearth/stac-spec/blob/master/item-spec/item-spec.md#assets
        """
        # TODO: There is something wrong here: arg is called `directory`,
        #       but implementation and actual usage handles it as a file path (take parent to get directory)
        output_dir = Path(directory).parent
        output_file = output_dir / "result.zip"

        #TODO: this creates a zip, but we can perhaps also support multiple assets?
        self.reduce(output_file,delete_originals=True)

        return {"result.json":{
            "href":str(output_file),
            "roles": ["data"],
            "type": "application/zip",
            "description": "zip result generated by openEO"
            }}

    def reduce(self, output_file: Union[str, Path], delete_originals: bool):
        with ZipFile(output_file, "w") as zip_file:
            for file in self.files:
                zip_file.write(filename=file, arcname=file.name)

        if delete_originals:
            for file in self.files:
                file.unlink()

    def create_flask_response(self) -> Response:
        from flask import current_app

        _, temp_file_name = mkstemp(suffix=".zip", dir=Path.cwd())
        temp_file = Path(temp_file_name)

        def stream_and_remove():
            self.reduce(temp_file, delete_originals=True)

            with open(temp_file, "rb") as f:
                yield from f

            temp_file.unlink()

        resp = current_app.response_class(stream_and_remove(), mimetype="application/zip")
        resp.headers.set('Content-Disposition', 'attachment', filename=temp_file.name)

        return resp


class NullResult(SaveResult):

    def write_assets(self, directory: Union[str, Path]) -> Dict[str, StacAsset]:
        return {}

    def create_flask_response(self) -> Response:
        return jsonify(None)


def to_save_result(
    data: Any,
    *,
    format: Optional[str] = None,
    options: Optional[dict] = None,
    pg_node_id: Optional[str] = None,
) -> SaveResult:
    """
    Convert a process graph result to a SaveResult object

    :param pg_node_id: node id of the current `save_result` process graph node
    """
    options = options or {}
    if isinstance(data, SaveResult):
        return data
    elif isinstance(data, DriverDataCube):
        return RasterCubeResult(cube=data, format=format, options=options, pg_node_id=pg_node_id)
    elif isinstance(data, DriverVectorCube):
        return VectorCubeResult(cube=data, format=format, options=options, pg_node_id=pg_node_id)
    elif isinstance(data, DriverMlModel):
        return MlModelResult(ml_model = data)
    elif isinstance(data, np.ndarray):
        return JSONResult(data.tolist(), pg_node_id=pg_node_id)
    elif isinstance(data, np.generic):
        # Convert numpy datatype to native Python datatype first
        return JSONResult(data.item(), pg_node_id=pg_node_id)
    elif isinstance(data, (list, tuple, dict, str, int, float)):
        # Generic JSON result
        return JSONResult(data, pg_node_id=pg_node_id)
    elif data is None:
        return NullResult()
    else:
        raise ValueError(f"No save result support for type {type(data)} ({pg_node_id=}")
