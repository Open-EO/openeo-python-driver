"""

Dry-run evaluation of a process graph.

When evaluating a process graph we first do a "dry run" evaluation
of the process graph to detect various aspect of the input data
and processing (like temporal extent, bbox, bands, projection).
Knowing this in advance helps when doing the real evaluation
more efficiently.

The goal is to use as much of the real process graph processing mechanisms,
but pushing around dummy data cubes.

The architecture consists of these classes:
- DataTrace: starts from a `load_collection`, `load_stac` or other source process
    and records what happens to this single data source (filter_temporal, filter_bbox, ...)
- DryRunDataTracer: observer that keeps track of all data traces during a dry run
- DryRunDataCube: dummy data cube that is passed around during (dry-run) processing
- DryRunVectorCube: lazy vector cube (e.g. from `load_url`) that answers metadata queries
    without loading the actual vector data, and also keeps track of data traces
- PropagationRule: declarative rule describing how a constraint propagates from leaf
    operations back to the source (inspired by rule-based query optimizers like Catalyst/Calcite).
    A set of PROPAGATION_RULES drives the constraint extraction in
    DryRunDataTracer.get_source_constraints().

Their relationship is as follows:
- There is a single DryRunDataTracer for a dry-run, keeping track of all relevant operations on all sources
- A DryRunDataCube links to one or more DataTraces, describing the operations that happened
    on the sources that lead to the state of the DryRunDataCube. Often there is just one DataTrace
    in a DryRunDataCube, but when the DryRunDataCube is result of mask or merge_cubes operations,
    there will be multiple DataTraces.
    A DryRunDataCube also has a reference to the DryRunDataTracer in play,
    so that this tracer can be informed when processes are applied to the DryRunDataCube.

When the dry-run phase is done, the DryRunDataTracer knows about all relevant operations
on each data source. It provides methods to extract source constraints (bbox/bands/date ranges)
which are used to bootstrap the EvalEnv that is used for the real process graph processing phase.
These source constraints can then be fetched from the EvalEnv at `load_collection` time.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Callable, List, Optional, Tuple, Union, Iterator
import typing

import numpy
import shapely.geometry.base
import xarray
from geopandas import GeoDataFrame
from openeo.metadata import (
    Band,
    BandDimension,
    CollectionMetadata,
    DimensionAlreadyExistsException,
    SpatialDimension,
    GeometryDimension,
    TemporalDimension,
    CubeMetadata,
)
from pyproj import CRS
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
import shapely.ops

from openeo.utils.normalize import normalize_resample_resolution
from openeo_driver import filter_properties
from openeo_driver.constants import RESAMPLE_SPATIAL_ALIGN_DEFAULT
from openeo_driver.datacube import DriverDataCube, DriverVectorCube, read_geoparquet_info
from openeo_driver.datastructs import ResolutionMergeArgs, SarBackscatterArgs
from openeo_driver.errors import FeatureUnsupportedException, OpenEOApiException
from openeo_driver.util.geometry import (
    BoundingBox,
    GeometryBufferer,
    is_auto_utm_crs,
    geojson_to_geometry, reproject_geometry,
    spatial_extent_union,
)
import openeo_driver.stac.datacube
from openeo_driver.utils import EvalEnv, to_hashable

_log = logging.getLogger(__name__)

@dataclass
class PropagationRule:
    """
    Declarative rule describing how a constraint propagates from leaf operations back to the source,
    inspired by rule-based query optimizers (Catalyst, Calcite).

    Fields:
    - constraint_key: the key under which the extracted value is stored in the constraints dict
    - operations: operation names whose arguments are collected (in parent→child order)
    - blockers: operations that block pushdown — when a blocker is found closest to source,
                only the subgraph up to (and including) that blocker node is searched for the
                constraint operation. If the constraint operation does not appear in that
                pre-blocker subgraph, the constraint is excluded.
    - extractor: optional callable (operation_name, args) -> value; when None, args are used as-is
    """

    constraint_key: str
    operations: List[str]
    blockers: List[str] = field(default_factory=list)
    extractor: Optional[Callable[[str, Union[dict, tuple]], Optional[dict]]] = None


def _extract_resample_constraint(operation_name: str, args: Union[dict, tuple]) -> Optional[dict]:
    """Extractor for resample_cube_spatial and resample_spatial constraints."""
    if operation_name == "resample_cube_spatial":
        target = args["target"]
        method = args["method"]
        metadata: CollectionMetadata = target.metadata
        spatial_dim = metadata.spatial_dimensions[0]
        resolutions = tuple(dim.step for dim in metadata.spatial_dimensions if dim.step is not None)
        if len(resolutions) > 0 and spatial_dim.crs is not None:
            return {"target_crs": spatial_dim.crs, "resolution": resolutions, "method": method}
        return None
    elif operation_name == "resample_spatial":
        resolution = normalize_resample_resolution(args["resolution"])
        projection = args["projection"]
        method = args.get("method", "near")
        align = args.get("align", RESAMPLE_SPATIAL_ALIGN_DEFAULT)
        if method != "geocode":
            return {
                "target_crs": projection,
                "resolution": resolution,
                "method": method,
                "align": align,
            }
        return None


PROPAGATION_RULES: List[PropagationRule] = [
    PropagationRule("temporal_extent", operations=["temporal_extent"]),
    PropagationRule("spatial_extent", operations=["spatial_extent"]),
    PropagationRule("weak_spatial_extent", operations=["weak_spatial_extent"]),
    PropagationRule(
        "bands",
        operations=["bands"],
        blockers=[
            "sar_backscatter",
            "atmospheric_correction",
            "mask_scl_dilation",
            "resolution_merge",
            "custom_cloud_mask",
            "apply_neighborhood",
            "reduce_dimension",
            "merge_cubes",
        ],
    ),
    PropagationRule("aggregate_spatial", operations=["aggregate_spatial"]),
    PropagationRule("sar_backscatter", operations=["sar_backscatter"]),
    PropagationRule("process_type", operations=["process_type"]),
    PropagationRule("custom_cloud_mask", operations=["custom_cloud_mask"]),
    PropagationRule("properties", operations=["properties"]),
    PropagationRule("filter_spatial", operations=["filter_spatial"]),
    PropagationRule("filter_labels", operations=["filter_labels"]),
    PropagationRule(
        "pixel_buffer",
        operations=["pixel_buffer"],
        extractor=lambda op, args: {"buffer_size": args["buffer_size"]},
    ),
    PropagationRule(
        # TODO: rename to "resample_spatial" for clarity and alignment with the spec
        "resample",
        operations=["resample_cube_spatial", "resample_spatial"],
        blockers=[
            "apply_kernel",
            "reduce_dimension",
            "apply",
            "apply_dimension",
            "apply_neighborhood",
            "reduce_dimension_binary",
            "mask",
            "to_scl_dilation_mask",
            "corsa_compress",
            "predict_onnx",
        ],
        extractor=_extract_resample_constraint,
    ),
]


# Type annotations for source constraints
class SourceId(typing.NamedTuple):
    process_id: str
    arguments: tuple
    pg_node_id: Union[str, None] = None


# TODO encapsulate in real classes?
SourceConstraint = Tuple[SourceId, dict]

VECTOR_SOURCE_PROCESSES = frozenset({"load_url"})


class DataTraceBase:
    """Base class for data traces."""

    __slots__ = ["children"]

    def __init__(self):
        self.children: List[DataTraceBase] = []

    def __hash__(self):
        # Identity hash (e.g. memory address)
        return id(self)

    def get_source(self) -> "DataSource":
        raise NotImplementedError

    def get_arguments_by_operation(self, operation: str) -> List[Union[dict, tuple]]:
        """
         Return in parent->child order
        Args:
            operation:

        Returns:

        """
        return []

    def get_operation_closest_to_source(self, operations: Union[str, List[str]]) -> Union["DataTraceBase", None]:
        raise NotImplementedError

    def describe(self) -> str:
        return "_base"

    def add_child(self, child: "DataTrace"):
        self.children.append(child)

    def __repr__(self):
        return "<{c}#{i}({d})>".format(c=self.__class__.__name__, i=id(self), d=self.describe())


class DataSource(DataTraceBase):
    """Data source: a data (cube) generating process like `load_collection`, `load_stac`, ..."""

    __slots__ = ["_process", "_arguments", "_pg_node_id"]

    def __init__(
        self, process: str = "load_collection", arguments: Union[dict, tuple] = (), pg_node_id: Optional[str] = None
    ):
        super().__init__()
        self._process = process
        # TODO: still necessary to track `arguments` now that we have pg_node_id?
        self._arguments = arguments
        self._pg_node_id = pg_node_id

    def get_source(self) -> "DataSource":
        return self

    def get_source_id(self) -> SourceId:
        """Identifier for source (hashable tuple, to be used as dict key for example)."""
        # TODO: still necessary to have `arguments` in source id now that we have pg_node_id?
        return SourceId(
            process_id=self._process,
            arguments=to_hashable(self._arguments),
            pg_node_id=self._pg_node_id,
        )

    def get_operation_closest_to_source(self, operations: Union[str, List[str]]) -> Union["DataTraceBase", None]:
        if not isinstance(operations, list):
            operations = [operations]
        if self._process in operations:
            return self

    def __repr__(self):
        return f"<{self.__class__.__name__}#{self._pg_node_id}({self._process!r}, {self._arguments!r})>"

    def describe(self) -> str:
        return self._process

    @classmethod
    def load_collection(
        cls, collection_id, *, properties={}, bands=[], env=EvalEnv(), pg_node_id: Optional[str] = None
    ) -> "DataSource":
        """Factory for a `load_collection` DataSource."""
        exact_property_matches = {
            property_name: filter_properties.extract_literal_match(condition, env)
            for property_name, condition in properties.items()
        }
        # TODO: still need for properties/bands hacks for caching reasons now that there is pg_node_id?
        args = (
            (collection_id, exact_property_matches, bands)
            if len(bands) > 0
            else (collection_id, exact_property_matches)
        )
        return cls(process="load_collection", arguments=args, pg_node_id=pg_node_id)

    @classmethod
    def load_uploaded_files(cls, paths: List[str], format: str, options: dict) -> "DataSource":
        """Factory for a `load_uploaded_files` DataSource."""
        return cls(process="load_uploaded_files", arguments=(paths, format, options))

    @classmethod
    def load_result(cls, job_id: str) -> "DataSource":
        """Factory for a `load_result` DataSource."""
        return cls(process="load_result", arguments=(job_id,))

    @classmethod
    def load_url(cls, url: str, format: str, options: dict, pg_node_id: Optional[str] = None) -> "DataSource":
        """Factory for a `load_url` DataSource."""
        return cls(process="load_url", arguments=(url, format, options), pg_node_id=pg_node_id)

    @classmethod
    def load_stac(
        cls, url: str, *, properties={}, bands=[], env=EvalEnv(), pg_node_id: Optional[str] = None
    ) -> "DataSource":
        """Factory for a `load_stac` DataSource."""
        exact_property_matches = {
            property_name: filter_properties.extract_literal_match(condition, env)
            for property_name, condition in properties.items()
        }

        return cls(process="load_stac", arguments=(url, exact_property_matches, bands), pg_node_id=pg_node_id)


class DataTrace(DataTraceBase):
    """
    Processed data: chain of processes/operations (with arguments),
    linked together through parent-child relations,
    originating from a source node `DataSource` (final parent in the chain).

    Note: this is not the same as a data cube, as a data cube can be combination of multiple data
    traces (e.g. after mask or merge process).
    """

    __slots__ = ["parent", "_operation", "_arguments"]

    def __init__(self, parent: DataTraceBase, operation: str, arguments: Union[dict, tuple]):
        super().__init__()
        self.parent = parent
        parent.add_child(self)
        self._operation = operation
        self._arguments = arguments

    def get_source(self) -> DataSource:
        return self.parent if isinstance(self.parent, DataSource) else self.parent.get_source()

    def get_arguments_by_operation(self, operation: str) -> List[Union[dict, tuple]]:
        # Return in parent->child order
        res = self.parent.get_arguments_by_operation(operation)
        if self._operation == operation:
            res.append(self._arguments)
        return res

    def get_operation_closest_to_source(self, operations: Union[str, List[str]]) -> Union["DataTraceBase", None]:
        if not isinstance(operations, list):
            operations = [operations]
        # First look up in parent (because we want the one closest to source)
        parent_op = self.parent.get_operation_closest_to_source(operations)
        if parent_op:
            return parent_op
        elif self._operation in operations:
            return self

    def __repr__(self):
        return "<{c}#{i}(#{p}, {o}, {a})>".format(
            c=self.__class__.__name__, i=id(self), p=id(self.parent), o=self._operation, a=self._arguments
        )

    def describe(self) -> str:
        return self.parent.describe() + "<-" + self._operation


class DryRunDataTracer:
    """
    Observer that keeps track of data traces in various DryRunDataCubes
    """

    def __init__(self):
        self._traces: List[DataTraceBase] = []

    def __repr__(self):
        return "<{c} (traces: {n!r})>".format(c=self.__class__.__name__, n=self._traces)

    def add_trace(self, trace: DataTraceBase) -> DataTraceBase:
        """Keep track of given trace"""
        self._traces.append(trace)
        return trace

    def process_traces(self, traces: List[DataTraceBase], operation: str, arguments: dict) -> List[DataTraceBase]:
        """Process given traces with an operation (and keep track of the results)."""
        return [self.add_trace(DataTrace(parent=t, operation=operation, arguments=arguments)) for t in traces]

    def load_collection(
        self,
        collection_id: str,
        *,
        arguments: dict,
        metadata: dict = None,
        env: EvalEnv = EvalEnv(),
        pg_node_id: Optional[str] = None,
    ) -> "DryRunDataCube":
        """Create a DryRunDataCube from a `load_collection` process."""
        metadata = CollectionMetadata(metadata=metadata)
        properties = {
            # TODO #275 avoid VITO/Terrascope specific handling here?
            **metadata.get("_vito", "properties", default={}),
            **arguments.get("properties", {}),
        }

        trace = DataSource.load_collection(
            collection_id=collection_id,
            properties=properties,
            bands=arguments.get("bands", []),
            env=env,
            pg_node_id=pg_node_id,
        )
        self.add_trace(trace)

        cube = DryRunDataCube(traces=[trace], data_tracer=self, metadata=metadata)
        if "temporal_extent" in arguments:
            cube = cube.filter_temporal(*arguments["temporal_extent"])
        if "spatial_extent" in arguments:
            cube = cube.filter_bbox(**arguments["spatial_extent"])
        if "bands" in arguments:
            cube = cube.filter_bands(arguments["bands"])

        if properties:
            cube = cube.filter_properties(properties)

        return cube

    def load_uploaded_files(self, paths: List[str], format: str, options: dict) -> "DryRunDataCube":
        """Create a DryRunDataCube from a `load_uploaded_files` process."""
        trace = DataSource.load_uploaded_files(paths=paths, format=format, options=options)
        self.add_trace(trace)
        # Note: naive assumptions about the actual data cube dimensions here.
        metadata = CollectionMetadata(
            {},
            dimensions=[
                SpatialDimension(name="x", extent=[]),
                SpatialDimension(name="y", extent=[]),
                TemporalDimension(name="t", extent=[]),
                BandDimension(name="bands", bands=[Band("unknown")]),
            ],
        )
        return DryRunDataCube(traces=[trace], data_tracer=self, metadata=metadata)

    def load_url(
        self, url: str, format: str, options: Optional[dict] = None, pg_node_id: Optional[str] = None
    ) -> "DryRunVectorCube":
        """Create a (lazy) DryRunVectorCube from a `load_url` process (vector formats)."""
        options = options or {}
        trace = DataSource.load_url(url=url, format=format, options=options, pg_node_id=pg_node_id)
        self.add_trace(trace)
        return DryRunVectorCube(
            source=LazyVectorSource(url=url, format=format, options=options), traces=[trace], data_tracer=self
        )

    def load_result(self, job_id: str, arguments: dict) -> "DryRunDataCube":
        trace = DataSource.load_result(job_id=job_id)
        self.add_trace(trace)

        cube = DryRunDataCube(traces=[trace], data_tracer=self)
        if "temporal_extent" in arguments:
            cube = cube.filter_temporal(*arguments["temporal_extent"])
        if "spatial_extent" in arguments:
            cube = cube.filter_bbox(**arguments["spatial_extent"])
        if "bands" in arguments:
            cube = cube.filter_bands(arguments["bands"])

        return cube


    @staticmethod
    @lru_cache(maxsize=20)
    def _stac_metadata(stac_ref) -> CubeMetadata:
        try:
            return openeo_driver.stac.datacube.stac_to_cube_metadata(stac_ref=stac_ref)
        except Exception as e:
            _log.warning(
                f"Dry-run load_stac: failed to parse cube metadata from {stac_ref!r} ({e!r}). Falling back on generic metadata."
            )
            return CubeMetadata(
                dimensions=[
                    SpatialDimension(name="x", extent=[]),
                    SpatialDimension(name="y", extent=[]),
                    TemporalDimension(name="t", extent=[]),
                    BandDimension(name="bands", bands=[Band("unknown")]),
                ]
            )

    def load_stac(
        self, url: str, *, arguments: dict, env: EvalEnv = EvalEnv(), pg_node_id: Optional[str] = None
    ) -> "DryRunDataCube":
        properties = arguments.get("properties", {})

        trace = DataSource.load_stac(
            url=url, properties=properties, bands=arguments.get("bands", []), env=env, pg_node_id=pg_node_id
        )
        self.add_trace(trace)

        metadata = DryRunDataTracer._stac_metadata(stac_ref=url)

        if arguments.get("bands") and not metadata.has_band_dimension():
            _log.warning(
                "No band dimension detected in dry-run `load_stac` metadata extraction, but bands were requested. Forcing 'bands' dimension in metadata."
            )
            band_dimension = BandDimension(name="bands", bands=[Band(name=b) for b in arguments["bands"]])
            # TODO: possible to avoid usage of `_dimensions` internal?
            metadata = CubeMetadata(dimensions=metadata._dimensions + [band_dimension])

        cube = DryRunDataCube(traces=[trace], data_tracer=self, metadata=metadata)
        if "temporal_extent" in arguments:
            cube = cube.filter_temporal(*arguments["temporal_extent"])
        if "spatial_extent" in arguments:
            cube = cube.filter_bbox(**arguments["spatial_extent"])
        if "bands" in arguments:
            cube = cube.filter_bands(arguments["bands"])
        if properties:
            cube = cube.filter_properties(properties)

        return cube

    def get_trace_leaves(self) -> List[DataTraceBase]:
        """
        Get all nodes in the tree of traces that are not parent of another trace.
        In openEO this could be for instance a save_result process that ends the workflow.
        """
        visited = set()

        def get_leaves(trace: DataTraceBase) -> Iterator[DataTraceBase]:
            nonlocal visited
            if trace not in visited:
                visited.add(trace)
                if trace.children:
                    for child in trace.children:
                        yield from get_leaves(child)
                else:
                    yield trace

        return [leave for trace in self._traces for leave in get_leaves(trace)]

    def get_metadata_links(self):
        result = {}
        for leaf in self.get_trace_leaves():
            source_id = leaf.get_source().get_source_id()
            result[source_id] = leaf.get_arguments_by_operation("log_metadata_link")
        return result

    def get_source_constraints(self, merge=True) -> List[SourceConstraint]:
        """
        Get the temporal/spatial constraints of all traced sources

        :param merge:
        :return: a list of constraints for sources in the same order that they appear in the process graph; the values
        consist of a source id (e.g. `("load_collection", "Sentinel2") and a dictionary with "temporal_extent",
        "spatial_extent", "bands" fields.
        """
        source_constraints = []
        for leaf in self.get_trace_leaves():
            constraints = {}

            for rule in PROPAGATION_RULES:
                # Standard pushdown: trim the leaf at the first blocker closest to source
                effective_leaf = leaf
                if rule.blockers:
                    blocker_node = leaf.get_operation_closest_to_source(rule.blockers)
                    if blocker_node is not None:
                        effective_leaf = blocker_node

                for op in rule.operations:
                    args_list = effective_leaf.get_arguments_by_operation(op)
                    if not args_list:
                        continue
                    target_args = args_list[:1] if merge else args_list
                    if rule.extractor:
                        for a in target_args:
                            value = rule.extractor(op, a)
                            if value is not None:
                                constraints[rule.constraint_key] = value
                                break
                    else:
                        constraints[rule.constraint_key] = target_args[0] if merge else target_args
                    break  # first matching operation wins (mirrors original per-op priority)

            if "weak_spatial_extent" in constraints:
                if "spatial_extent" not in constraints:
                    constraints["spatial_extent"] = constraints["weak_spatial_extent"]

            source_id = leaf.get_source().get_source_id()
            source_constraints.append((source_id, constraints))
        return source_constraints

    def get_geometries(
        self, operation="aggregate_spatial"
    ) -> List[Union[shapely.geometry.base.BaseGeometry, DriverVectorCube]]:
        """Get geometries (polygons or vector cube), as used by aggregate_spatial"""
        geometries_by_id = {}
        for leaf in self.get_trace_leaves():
            for args in leaf.get_arguments_by_operation(operation):
                if "geometries" in args:
                    geometries = args["geometries"]
                    geometries_by_id[id(geometries)] = geometries
        # TODO: we just pass all (0 or more) geometries we encountered. Do something smarter when there are multiple?
        return list(geometries_by_id.values())

    def get_last_geometry(
        self, operation="aggregate_spatial"
    ) -> Union[shapely.geometry.base.BaseGeometry, DriverVectorCube]:
        """Get geometries (polygons or vector cube), as used by aggregate_spatial"""

        for leaf in self.get_trace_leaves():
            args = leaf.get_arguments_by_operation(operation)
            args.reverse()
            for args in args:
                if "geometries" in args:
                    geometries = args["geometries"]
                    return geometries
        return None


class ProcessType(Enum):
    LOCAL = 1  # band math
    FOCAL_TIME = 2  # aggregate_temporal
    FOCAL_SPACE_TIME = 3  # apply_neighborhood
    GLOBAL_TIME = 4  # reduce_dimension
    UNKNOWN = 5
    FOCAL_SPACE = 6  # resampling, apply_kernel


class DryRunDataCube(DriverDataCube):
    """
    Data cube (mock/spy) to be used for a process graph dry-run,
    to detect data cube constraints (filter_bbox, filter_temporal, ...), resolution, tile layout,
    estimate memory/cpu usage, ...
    """

    def __init__(
        self, traces: List[DataTraceBase], data_tracer: DryRunDataTracer, metadata: Optional[CubeMetadata] = None
    ):
        super(DryRunDataCube, self).__init__(metadata=metadata)
        self._traces = traces or []
        self._data_tracer = data_tracer

    def _process(self, operation: str, arguments: dict, *, metadata: Optional[CubeMetadata] = None) -> "DryRunDataCube":
        """Helper to handle single-cube operations"""
        # New data cube with operation added to each trace
        traces = self._data_tracer.process_traces(traces=self._traces, operation=operation, arguments=arguments)
        # TODO: manipulate metadata properly?
        return DryRunDataCube(traces=traces, data_tracer=self._data_tracer, metadata=metadata or self.metadata)

    def _process_metadata(self, metadata: CubeMetadata) -> "DryRunDataCube":
        """Just process metadata (leave traces as is)"""
        return DryRunDataCube(traces=self._traces, data_tracer=self._data_tracer, metadata=metadata)

    def filter_temporal(self, start: str, end: str) -> "DryRunDataCube":
        return self._process("temporal_extent", (start, end))

    def filter_bbox(
        self, west, south, east, north, crs=None, base=None, height=None, operation="spatial_extent"
    ) -> "DryRunDataCube":
        return self._process(
            operation, {"west": west, "south": south, "east": east, "north": north, "crs": (crs or "EPSG:4326")}
        )

    def filter_spatial(self, geometries):
        crs = None
        resolution = None
        if self.metadata.has_spatial_dimensions():
            spatial_dim = self.metadata.spatial_dimensions[0]
            crs = spatial_dim.crs
            resolution = spatial_dim.step
        geometries, bbox = self._normalize_geometry(geometries, target_crs=crs, target_resolution=resolution)
        cube = self.filter_bbox(**bbox, operation="weak_spatial_extent")
        return cube._process(operation="filter_spatial", arguments={"geometries": geometries})

    def filter_bands(self, bands) -> "DryRunDataCube":
        return self._process("bands", bands)

    def filter_properties(self, properties) -> "DryRunDataCube":
        return self._process("properties", properties)

    def save_result(self, filename: str, format: str, format_options: dict = None) -> str:
        # TODO: this method should be deprecated (limited to single asset) in favor of write_assets (supports multiple assets)
        return self

    def filter_labels(
        self, condition: dict, dimension: str, context: Optional[dict] = None, env: EvalEnv = None
    ) -> "DryRunDataCube":
        return self._process("filter_labels", arguments=dict(condition=condition, dimension=dimension, context=context))

    @staticmethod
    def _spatial_crs(cube: "DryRunDataCube") -> Optional[str]:
        """Normalized CRS of the cube's spatial dimensions, or None if unknown."""
        if cube.metadata is None:
            return None
        for dim in cube.metadata.spatial_dimensions:
            if dim.crs is not None:
                try:
                    crs = BoundingBox.normalize_crs(dim.crs)
                except Exception:
                    return None
                # Auto UTM is resolved later, so it can't be compared yet
                return None if is_auto_utm_crs(crs) else crs
        return None

    def mask(self, mask: "DryRunDataCube", replacement=None) -> "DryRunDataCube":
        data_crs = self._spatial_crs(self)
        mask_crs = self._spatial_crs(mask)
        if data_crs is not None and mask_crs is not None and data_crs != mask_crs:
            _log.warning(
                f"Masking between cubes with different CRS: data cube has CRS {data_crs}, mask has CRS {mask_crs}."
                " The mask will be resampled with nearest neighbour, which may give unexpected results."
            )
        # TODO: if mask cube has no temporal or bbox extent: copy from self?
        # TODO: or add reference to the self trace to the mask trace and vice versa?
        mask_resampled = mask._process("resample_cube_spatial", arguments={"target": self, "method": "near"})
        cube = self._process("mask", {"mask": mask_resampled})
        return DryRunDataCube(
            traces=cube._traces + mask_resampled._traces, data_tracer=cube._data_tracer, metadata=cube.metadata
        )

    def merge_cubes(self, other: "DryRunDataCube", overlap_resolver) -> "DryRunDataCube":
        return DryRunDataCube(
            traces=self._traces + other._traces,
            data_tracer=self._data_tracer,
            # TODO: properly merge (other) metadata?
            metadata=self.metadata,
        )._process("merge_cubes", arguments={})

    def mask_polygon(self, mask, replacement=None, inside: bool = False) -> "DriverDataCube":
        cube = self
        if not inside and replacement is None:
            mask, bbox = cube._normalize_geometry(mask)
            cube = self.filter_bbox(**bbox, operation="weak_spatial_extent")
        return cube

    def aggregate_spatial(
        self,
        geometries: Union[BaseGeometry, str, DriverVectorCube],
        reducer: dict,
        target_dimension: Optional[str] = None,
    ) -> "DryRunDataCube":
        if target_dimension:
            raise FeatureUnsupportedException(
                f"Argument `target_dimension` with value {target_dimension} not supported in `aggregate_spatial`"
            )
        # TODO #71 #114 EP-3981 normalize to vector cube instead of GeometryCollection
        geoms_is_empty = isinstance(geometries, DriverVectorCube) and geometries.geometry_count() == 0
        cube = self
        if not geoms_is_empty:
            crs = None
            resolution = None
            if self.metadata.has_spatial_dimensions():
                spatial_dim = self.metadata.spatial_dimensions[0]
                resolution = spatial_dim.step
                crs = spatial_dim.crs
            geometries, bbox = self._normalize_geometry(geometries, target_crs=crs, target_resolution=resolution)
            cube = self.filter_bbox(**bbox, operation="weak_spatial_extent")
        return cube._process(operation="aggregate_spatial", arguments={"geometries": geometries})

    def _normalize_geometry(
        self, geometries, target_crs=None, target_resolution = None
    ) -> Tuple[Union[DriverVectorCube, BaseGeometry], dict]:
        """
        Helper to preprocess geometries (as used in aggregate_spatial and mask_polygon)
        and extract bbox (e.g. for filter_bbox)

        :param geometries: geometries as BaseGeometry, GeoJSON dict, path (str) or DriverVectorCube
        :param target_crs: target CRS to reproject geometries to
        :param target_resolution: target resolution for geometries, in units of the target CRS, None by default which will use 10m
        """
        _log.debug(f"_normalize_geometry with {type(geometries)}")
        # TODO #71 #114 EP-3981 normalize to vector cube instead of GeometryCollection
        crs = "EPSG:4326"
        if isinstance(geometries, DriverVectorCube):
            # Lazy vector cube (dry run): use bounding box from file metadata (if available), to avoid loading the data
            dry_run_bbox = None
            if isinstance(geometries, DryRunVectorCube):
                metadata = geometries._usable_metadata()
                if metadata and metadata["bounds"] is not None and metadata["count"] != 0:
                    dry_run_bbox = metadata["bounds"]
            if dry_run_bbox is not None:
                bbox, crs = self._buffered_dry_run_bbox(
                    bbox=dry_run_bbox,
                    bbox_crs=geometries.get_crs(),
                    target_crs=target_crs,
                    target_resolution=target_resolution,
                )
            # TODO: buffer distance of 10m assumes certain resolution (e.g. sentinel2 pixels)
            # TODO: use proper distance for collection resolution instead of using a default distance?
            # TODO: or eliminate need for buffering in the first place? https://github.com/Open-EO/openeo-python-driver/issues/148
            elif target_crs is not None:
                is_utm = target_crs == "AUTO:42001" or "Auto42001" in str(target_crs)
                if is_utm:
                    target_crs = f"EPSG:{BoundingBox.from_wsen_tuple(geometries.get_bounding_box(),crs=geometries.get_crs()).best_utm()}"
                else:
                    target_crs = BoundingBox.normalize_crs(target_crs)
                points = []
                other = []
                for g in geometries.get_geometries():
                    if isinstance(g, Point):
                        points.append(g)
                    else:
                        other.append(g)
                other_hull = reproject_geometry(shapely.ops.unary_union(other),geometries.get_crs(),CRS.from_user_input(target_crs))

                if len(points) > 0:
                    point_hull = reproject_geometry(shapely.geometry.MultiPoint(points).envelope,geometries.get_crs(),CRS.from_user_input(target_crs))
                    buffered_points = None
                    if target_resolution == None:
                        loi_point = point_hull.representative_point()
                        bufferer = GeometryBufferer.from_meter_for_crs(
                            distance=10, crs=target_crs, loi=(loi_point.x,loi_point.y), loi_crs=target_crs
                        )
                        buffered_points = bufferer.buffer(point_hull)
                    else:
                        buffered_points = point_hull.buffer(distance=target_resolution)
                    other_hull = other_hull.union(buffered_points)
                bbox = other_hull.bounds
                crs = target_crs
            else:
                bbox = geometries.buffer_points(distance=10).get_bounding_box()
                crs = geometries.get_crs_str()
        elif isinstance(geometries, dict):
            return self._normalize_geometry(geojson_to_geometry(geometries),target_crs, target_resolution)
        elif isinstance(geometries, str):
            return self._normalize_geometry(DriverVectorCube.from_fiona([geometries]), target_crs, target_resolution)
        elif isinstance(geometries, shapely.geometry.base.BaseGeometry):
            # TODO: buffer distance of 10m assumes certain resolution (e.g. sentinel2 pixels)
            # TODO: use proper distance for collection resolution instead of using a default distance?
            # TODO: or eliminate need for buffering in the first place? https://github.com/Open-EO/openeo-python-driver/issues/148
            bufferer = GeometryBufferer.from_meter_for_crs(distance=10, crs="EPSG:4326")
            if isinstance(geometries, Point):
                geometries = bufferer.buffer(geometries)
            elif isinstance(geometries, GeometryCollection):
                # TODO #71 deprecate using GeometryCollection as feature collections
                geometries = GeometryCollection(
                    [bufferer.buffer(g) if isinstance(g, Point) else g for g in geometries.geoms]
                )
            bbox = geometries.bounds
        else:
            raise ValueError(geometries)
        bbox = dict(west=bbox[0], south=bbox[1], east=bbox[2], north=bbox[3], crs=crs)
        return geometries, bbox

    @staticmethod
    def _buffered_dry_run_bbox(
        bbox: Tuple[float, float, float, float],
        bbox_crs: CRS,
        target_crs=None,
        target_resolution=None,
    ) -> Tuple[Tuple[float, float, float, float], str]:
        """
        Metadata-based variant of the `DriverVectorCube` handling in `_normalize_geometry`:
        reproject the bounding box to the target CRS (if any) and buffer it.
        The result is a bit larger than the result based on the actual geometries

        :return: tuple of (west, south, east, north) and CRS string
        """
        polygon = shapely.geometry.box(*bbox)
        if target_crs is not None:
            if target_crs == "AUTO:42001" or "Auto42001" in str(target_crs):
                target_crs = f"EPSG:{BoundingBox.from_wsen_tuple(bbox, crs=bbox_crs).best_utm()}"
            else:
                target_crs = BoundingBox.normalize_crs(target_crs)
            size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            if size > 0:
                # Densify, so that the bbox edges stay accurate after reprojection
                polygon = polygon.segmentize(max_segment_length=size / 64)
            polygon = reproject_geometry(polygon, from_crs=bbox_crs, to_crs=CRS.from_user_input(target_crs))
            if target_resolution is None:
                loi = polygon.representative_point()
                bufferer = GeometryBufferer.from_meter_for_crs(
                    distance=10, crs=target_crs, loi=(loi.x, loi.y), loi_crs=target_crs
                )
                polygon = bufferer.buffer(polygon)
            else:
                polygon = polygon.buffer(distance=target_resolution)
            return polygon.bounds, target_crs
        else:
            loi = polygon.representative_point()
            bufferer = GeometryBufferer.from_meter_for_crs(
                distance=10, crs=bbox_crs, loi=(loi.x, loi.y), loi_crs=bbox_crs
            )
            crs_epsg = bbox_crs.to_epsg()
            return bufferer.buffer(polygon).bounds, (f"EPSG:{crs_epsg}" if crs_epsg else bbox_crs.to_proj4())

    def raster_to_vector(self):
        dimensions = [GeometryDimension(name=DriverVectorCube.DIM_GEOMETRY)]
        if self.metadata.has_temporal_dimension():
            dimensions.append(self.metadata.temporal_dimension)
        if self.metadata.has_band_dimension():
            dimensions.append(self.metadata.band_dimension)

        return self._process(
            operation="raster_to_vector", arguments={}, metadata=CollectionMetadata(metadata={}, dimensions=dimensions)
        )

    def resample_spatial(
        self,
        resolution: Union[float, Tuple[float, float]],
        projection: Union[int, str] = None,
        method: str = "near",
        align: str = RESAMPLE_SPATIAL_ALIGN_DEFAULT,
    ):
        return self._process(
            "resample_spatial",
            arguments={"resolution": resolution, "projection": projection, "method": method, "align": align},
            metadata=(self.metadata or CubeMetadata()).resample_spatial(resolution=resolution, projection=projection),
        )

    def resample_cube_spatial(self, target: "DryRunDataCube", method: str = "near") -> "DryRunDataCube":
        cube = self._process("process_type", [ProcessType.FOCAL_SPACE])
        cube = cube._process("resample_cube_spatial", arguments={"target": target, "method": method})
        if target.metadata:
            metadata = (self.metadata or CubeMetadata()).resample_cube_spatial(target=target.metadata)
        else:
            metadata = None
        return DryRunDataCube(
            traces=cube._traces + target._traces,
            data_tracer=self._data_tracer,
            metadata=metadata,
        )

    def resample_cube_temporal(
        self, target: "DryRunDataCube", dimension: Optional[str] = None, valid_within: Optional[float] = None
    ) -> "DryRunDataCube":
        # Without `valid_within`, the nearest observation can be arbitrarily far away in time
        process_type = ProcessType.FOCAL_TIME if valid_within is not None else ProcessType.GLOBAL_TIME
        cube = self._process("process_type", [process_type])
        cube = cube._process(
            "resample_cube_temporal",
            arguments={"target": target, "dimension": dimension, "valid_within": valid_within},
        )
        return DryRunDataCube(
            traces=cube._traces + target._traces,
            data_tracer=self._data_tracer,
            metadata=self.metadata,
        )

    def reduce_dimension(
        self, reducer, *, dimension: str, context: Optional[dict] = None, env: EvalEnv
    ) -> "DryRunDataCube":
        dc = self
        if self.metadata.has_temporal_dimension() and self.metadata.temporal_dimension.name == dimension:
            # TODO: reduce is not necessarily global in call cases
            dc = self._process("process_type", [ProcessType.GLOBAL_TIME])

        return dc._process_metadata(self.metadata.reduce_dimension(dimension_name=dimension))._process(
            "reduce_dimension", arguments={}
        )

    def reduce_spatial(self, reducer: dict, *, context: Optional[dict] = None, env: EvalEnv) -> "DryRunDataCube":
        return self._process("reduce_spatial", arguments={}, metadata=self.metadata.reduce_spatial())

    def ndvi(self, nir: str = "nir", red: str = "red", target_band: Optional[str] = None) -> "DryRunDataCube":
        if target_band is None and self.metadata.has_band_dimension():
            return self._process_metadata(
                self.metadata.reduce_dimension(dimension_name=self.metadata.band_dimension.name)
            )
        elif target_band is not None and self.metadata.has_band_dimension():
            return self._process_metadata(
                self.metadata.append_band(Band(name=target_band, common_name=target_band, wavelength_um=None))
            )
        else:
            return self

    def chunk_polygon(
        # TODO #288: `chunks`: MultiPolygon should not be abused as collection of separate geometries.
        self,
        reducer,
        chunks: MultiPolygon,
        mask_value: float,
        env: EvalEnv,
        context: Optional[dict] = None,
    ) -> "DryRunDataCube":
        # TODO #229: rename/update `chunk_polygon` to `apply_polygon` (https://github.com/Open-EO/openeo-processes/pull/298)
        if isinstance(chunks, Polygon):
            polygons = [chunks]
        elif isinstance(chunks, MultiPolygon):
            polygons: List[Polygon] = chunks.geoms
        else:
            raise ValueError(f"Invalid type for `chunks`: {type(chunks)}")
        # TODO #71 #114 Deprecate/avoid usage of GeometryCollection
        geometries, bbox = self._normalize_geometry(GeometryCollection(polygons))
        cube = self.filter_bbox(**bbox, operation="weak_spatial_extent")
        return cube

    def add_dimension(self, name: str, label, type: str = "other") -> "DryRunDataCube":
        try:
            return self._process_metadata(self.metadata.add_dimension(name=name, label=label, type=type))
        except DimensionAlreadyExistsException:
            raise OpenEOApiException(
                code="DimensionExists", status_code=400, message=f"A dimension with name {name} already exists."
            )

    def drop_dimension(self, name: str) -> "DryRunDataCube":
        return self._process("drop_dimension", {"name": name}, metadata=self.metadata.drop_dimension(name=name))

    def sar_backscatter(self, args: SarBackscatterArgs) -> "DryRunDataCube":
        return self._process("sar_backscatter", args)

    def resolution_merge(self, args: ResolutionMergeArgs) -> "DryRunDataCube":
        return self._process("resolution_merge", args)


    def apply_kernel(self, kernel: numpy.ndarray, factor=1, border=0, replace_invalid=0) -> 'DriverDataCube':
        cube = self._process("process_type", [ProcessType.FOCAL_SPACE])
        cube = cube._process("pixel_buffer", arguments={"buffer_size": [x / 2.0 for x in kernel.shape]})
        return cube._process("apply_kernel", arguments={"kernel": kernel})

    def apply_dimension(
        self, process, *, dimension: str, target_dimension: Optional[str], context: Optional[dict] = None, env: EvalEnv
    ) -> "DriverDataCube":
        cube = self
        if self.metadata.has_temporal_dimension() and self.metadata.temporal_dimension.name == dimension:
            # TODO: reduce is not necessarily global in call cases
            cube = self._process("process_type", [ProcessType.GLOBAL_TIME])

        if target_dimension is not None:
            cube = cube._process_metadata(self.metadata.rename_dimension(source=dimension, target=target_dimension))

        return cube._process("apply_dimension", arguments={"dimension": dimension})

    def apply_tiles_spatiotemporal(self, process, context: Optional[dict] = None) -> "DriverDataCube":
        if self.metadata.has_temporal_dimension():
            return self._process("process_type", [ProcessType.GLOBAL_TIME])
        else:
            return self

    def apply(self, process: dict, *, context: Optional[dict] = None, env: EvalEnv) -> "DriverDataCube":
        cube = self._process("apply", {})
        return cube

    def apply_neighborhood(
        self,
        process,
        *,
        size: List[dict],
        overlap: Optional[List[dict]] = None,
        context: Optional[dict] = None,
        env: EvalEnv,
    ) -> "DriverDataCube":
        cube = self._process("apply_neighborhood", {})
        temporal_size = temporal_overlap = None
        size_dict = {e["dimension"]: e for e in size}
        overlap_dict = {e["dimension"]: e for e in (overlap or [])}
        if "x" in overlap_dict or "y" in overlap_dict:
            x_size = overlap_dict.get("x", {}).get("value", 0.0)
            y_size = overlap_dict.get("y", {}).get("value", 0.0)
            if (
                overlap_dict.get("x", {}).get("unit", "px") != "px"
                or overlap_dict.get("y", {}).get("unit", "px") != "px"
            ):
                raise OpenEOApiException(
                    f"apply_neighborhood: only pixel units are supported for overlap, but got: {overlap_dict.get('x',{}).get('unit','px')}"
                )
            cube = cube._process("pixel_buffer", arguments={"buffer_size": [float(x_size), float(y_size)]})
        if self.metadata.has_temporal_dimension():
            temporal_size = size_dict.get(self.metadata.temporal_dimension.name, None)
            temporal_overlap = overlap_dict.get(self.metadata.temporal_dimension.name, None)
            if temporal_size is None or temporal_size.get("value", None) is None:
                return cube._process("process_type", [ProcessType.GLOBAL_TIME])
        return cube

    def atmospheric_correction(
        self,
        method: Optional[str] = None,
        elevation_model: Optional[str] = None,
        options: Optional[dict] = None,
    ) -> "DriverDataCube":
        # TODO #275 does this VITO reference belong here?
        method_link = "https://remotesensing.vito.be/case/icor"
        if method == "SMAC":
            method_link = "https://doi.org/10.1080/01431169408954055"

        aot_link = "https://atmosphere.copernicus.eu/catalogue#/product/urn:x-wmo:md:int.ecmwf::copernicus:cams:prod:fc:total-aod:pid094"
        # by default GLOBE DEM is used
        dem_doi = "https://doi.org/10.7289/V52R3PMS"
        # default APDA water vapour algorithm
        wvp_doi = "https://doi.org/10.1109/LGRS.2016.2635942"

        return (
            self._process("log_metadata_link", arguments={"rel": "atmospheric-scattering", "href": method_link})
            ._process("log_metadata_link", arguments={"rel": "related", "href": aot_link})
            ._process("log_metadata_link", arguments={"rel": "elevation-model", "href": dem_doi})
            ._process("log_metadata_link", arguments={"rel": "water-vapor", "href": wvp_doi})
        )

    def mask_scl_dilation(self, **kwargs) -> "DriverDataCube":
        return self._process("custom_cloud_mask", arguments={**{"method": "mask_scl_dilation"}, **kwargs})

    def to_scl_dilation_mask(
        self,
        erosion_kernel_size: int,
        mask1_values: List[int],
        mask2_values: List[int],
        kernel1_size: int,
        kernel2_size: int,
    ) -> DryRunDataCube:
        cube = self._process("process_type", [ProcessType.FOCAL_SPACE])
        size = kernel2_size
        cube = cube._process("pixel_buffer", arguments={"buffer_size": [size / 2.0, size / 2.0]})
        cube = cube._process("to_scl_dilation_mask", arguments={})
        return cube

    def corsa_compress(self):
        # TODO: adapt metadata (bands level_0 and level_1) ?
        return self._process("corsa_compress", {})

    def mask_l1c(self) -> "DriverDataCube":
        return self._process("custom_cloud_mask", arguments={"method": "mask_l1c"})

    def _nop(self, *args, **kwargs) -> "DryRunDataCube":
        """No Operation: do nothing"""
        return self

    def predict_onnx(self, model):
        return self._process("predict_onnx", arguments={"model": model})

    # TODO: some methods need metadata manipulation?

    apply_tiles = _nop
    run_udf = _nop
    convert_data_type = _nop
    aspect = _nop
    slope = _nop
    corsa_decompress = _nop
    corsa_compress_v2 = _nop  # TODO: see remark in corsa_compress
    corsa_decompress_v2 = _nop  # TODO: see remark in corsa_compress

    reduce = _nop
    aggregate_temporal = _nop
    aggregate_temporal_period = _nop
    rename_labels = _nop
    rename_dimension = _nop
    water_vapor = _nop
    linear_scale_range = _nop
    dimension_labels = _nop


class LazyVectorSource:
    """
    Lazy handle on a vector file (e.g. from `load_url`):
    cheap metadata (CRS, bounds, feature count) is read from the file header/footer where possible,
    and the full data is only loaded (and cached) when really necessary.
    """

    def __init__(self, url: str, format: str, options: Optional[dict] = None):
        self.url = url
        self.format = format
        self.options = options or {}
        self._metadata: Optional[dict] = None
        self._metadata_read = False
        self._loaded: Optional[DriverVectorCube] = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    def check_readable(self):
        """
        Validate the options and check that the data can be read:
        based on the metadata if possible, otherwise by loading the data.
        """
        try:
            DriverVectorCube._bbox_filter_from_options(self.options)
        except ValueError as e:
            raise OpenEOApiException(
                code="load_url_reading_error",
                status_code=400,
                message=f"load_url failed for {[self.url]} with format {self.format}: {e}",
            )
        if self.get_metadata() is None:
            self.load()

    def load(self) -> DriverVectorCube:
        if self._loaded is None:
            bbox = self.options.get("bbox")
            _log.info(
                f"LazyVectorSource: loading vector data from {self.url!r} ({self.format!r})"
                + (f" filtered on bbox {bbox!r} ({self.options.get('bbox_crs', 'EPSG:4326')})" if bbox else "")
            )
            self._loaded = DriverVectorCube.from_fiona([self.url], driver=self.format, options=self.options)
        return self._loaded

    def get_metadata(self) -> Optional[dict]:
        """
        Get (cached) metadata without loading the data:
        dict with "crs" (pyproj CRS), "bounds" (tuple or None) and "count" (int or None),
        or None if not available.
        """
        if not self._metadata_read:
            self._metadata_read = True
            try:
                self._metadata = self._read_metadata()
            except Exception as e:
                _log.warning(f"LazyVectorSource: failed to read metadata from {self.url!r}: {e!r}")
                self._metadata = None
        return self._metadata

    def _read_metadata(self) -> Optional[dict]:
        if self.format and self.format.lower() == "parquet":
            info = read_geoparquet_info(self.url)
            if not info:
                return None
            crs = info["crs"]
            bounds = info["bbox"]
            if bounds and len(bounds) == 6:
                # 3D bbox: [xmin, ymin, zmin, xmax, ymax, zmax]
                bounds = [bounds[0], bounds[1], bounds[3], bounds[4]]
            count = info["num_rows"]
        else:
            import pyogrio

            info = pyogrio.read_info(
                DriverVectorCube._resolve_s3_path(self.url), force_total_bounds=True, force_feature_count=True
            )
            crs = CRS.from_user_input(info["crs"]) if info.get("crs") else None
            bounds = info.get("total_bounds")
            count = info.get("features")
        if crs is None or crs.to_epsg() is None:
            # Mimic `DriverVectorCube._convert_crs84`
            crs = DriverVectorCube.CRS_LAT_LNG
        if bounds is not None and not all(numpy.isfinite(b) for b in bounds):
            bounds = None
        if count is not None and count < 0:
            count = None
        return {
            "crs": crs,
            "bounds": tuple(float(b) for b in bounds) if bounds is not None else None,
            "count": count,
        }


class DryRunVectorCube(DriverVectorCube):
    """
    Lazy vector cube for dry-run evaluation (e.g. from `load_url`):
    - keeps track of the operations (traces) applied to it (like `DryRunDataCube`)
    - answers simple metadata queries (CRS, bounding box, geometry count) without loading the data
    - falls back to loading the full data (once) for everything else.
    """

    def __init__(self, source: LazyVectorSource, traces: List[DataTraceBase], data_tracer: DryRunDataTracer):
        # Note: intentionally not calling `super().__init__`, which requires the actual geometries.
        self._source = source
        self._traces = traces or []
        self._data_tracer = data_tracer

    @property
    def is_loaded(self) -> bool:
        return self._source.is_loaded

    def check_readable(self):
        self._source.check_readable()

    @property
    def _geometries(self) -> GeoDataFrame:
        return self._source.load()._geometries

    @property
    def _cube(self) -> Optional[xarray.DataArray]:
        return self._source.load()._cube

    def _usable_metadata(self) -> Optional[dict]:
        if "bbox" in self._source.options:
            # Metadata describes the whole file, not the bbox-filtered subset: load the (filtered) data instead.
            return None
        return self._source.get_metadata()

    def _process(self, operation: str, arguments: Union[dict, tuple]) -> "DryRunVectorCube":
        traces = self._data_tracer.process_traces(traces=self._traces, operation=operation, arguments=arguments)
        return DryRunVectorCube(source=self._source, traces=traces, data_tracer=self._data_tracer)

    def filter_bbox(self, west, south, east, north, crs=None, **kwargs) -> "DryRunVectorCube":
        return self._process(
            "spatial_extent", {"west": west, "south": south, "east": east, "north": north, "crs": (crs or "EPSG:4326")}
        )

    def get_crs(self) -> CRS:
        metadata = self._source.get_metadata()
        return metadata["crs"] if metadata else super().get_crs()

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Bounding box (based on file metadata if possible: might be slightly larger than the actual bounds)."""
        metadata = self._usable_metadata()
        if metadata and metadata["bounds"] is not None:
            if metadata["count"] == 0:
                raise ValueError("DriverVectorCube has no geometries")
            return metadata["bounds"]
        return super().get_bounding_box()

    def geometry_count(self) -> int:
        metadata = self._usable_metadata()
        if metadata and metadata["count"] is not None:
            return metadata["count"]
        return super().geometry_count()

    def with_cube(self, cube: xarray.DataArray) -> DriverVectorCube:
        return DriverVectorCube(geometries=self._geometries, cube=cube)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(url={self._source.url!r}, format={self._source.format!r},"
            f" loaded={self.is_loaded})"
        )

    __str__ = __repr__


def restrict_vector_extent_to_raster(cube: DriverDataCube, geometries) -> None:
    """
    Dry run: record that, from the given lazy vector cube, only the features within the explicit spatial extent
    of the given raster data cube are needed.

    No-op if the geometries are not a lazy vector cube or the raster data cube has no explicit spatial extent.
    """
    if isinstance(cube, DryRunDataCube) and isinstance(geometries, DryRunVectorCube):
        extents = []
        for trace in cube._traces:
            trace_extents = trace.get_arguments_by_operation("spatial_extent")
            if not trace_extents:
                return
            # Each extent covers the (intersected) area of the trace: take the most recent one.
            extents.append(trace_extents[-1])
        if extents:
            geometries.filter_bbox(**spatial_extent_union(*extents))


def deduplicate_source_constraints(source_constraints: List[SourceConstraint]) -> List[SourceConstraint]:
    # TODO: not only deduplicate, but also merge constraints for the same source_id?
    deduped = []
    seen_sids = set()
    seen_keys = set()
    for source_constraint in source_constraints:
        sid, c = source_constraint
        # TODO: better way to compare constraints iso str hack?
        key = (sid, str(c))
        if key not in seen_keys:
            seen_sids.add(sid)
            seen_keys.add(key)
            deduped.append(source_constraint)
    _log.debug(f"Deduplicated {len(source_constraints)=} to {len(deduped)=} ({len(seen_sids)=})")
    return deduped
