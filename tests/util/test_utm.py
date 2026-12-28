from unittest import mock

import pyproj
import pytest
import shapely.geometry
import shapely.ops
from openeo.utils.version import ComparableVersion

from openeo_driver.util.utm import (
    area_in_square_meters,
    auto_utm_epsg,
    auto_utm_epsg_for_geometry,
    geometry_to_crs,
    utm_zone_from_epsg,
    is_auto_utm_crs,
    is_utm_crs,
)


@pytest.mark.parametrize(["lon", "lat", "epsg"], [
    (-179, 45, 32601),
    (-179, -45, 32701),
    (179, 45, 32660),
    (179, -45, 32760),
    (0, 0, 32631),
    (3.7, 51.03, 32631),
    (270, 40, 32616),
    (-270, -40, 32746),
])
def test_auto_utm_epsg(lon, lat, epsg):
    assert auto_utm_epsg(lon, lat) == epsg


def test_is_auto_utm_crs():
    assert is_auto_utm_crs(None) is False
    assert is_auto_utm_crs(123) is False
    assert is_auto_utm_crs(42001) is False
    assert is_auto_utm_crs("EPSG:42001") is False
    assert is_auto_utm_crs("AUTO:42001") is True
    # TODO: test with other constructs/objects that represent AUTO:42001 in some way?


def test_is_utm_crs():
    assert is_utm_crs(None) is False
    assert is_utm_crs(0) is False
    assert is_utm_crs(4326) is False

    assert is_utm_crs(32632) == 32632
    assert is_utm_crs("EPSG:32632") == 32632
    assert is_utm_crs("epsg:32632") == 32632
    assert is_utm_crs(32714) == 32714
    assert is_utm_crs("epsg:32714") == 32714

    assert is_utm_crs(crs=pyproj.CRS.from_epsg(4326)) is False
    assert is_utm_crs(crs=pyproj.CRS.from_epsg(32633)) == 32633


@pytest.mark.parametrize(["geom", "crs", "epsg"], [
    (shapely.geometry.box(3, 51, 4, 52), "EPSG:4326", 32631),
    (shapely.geometry.box(-10, -20, 40, 50), "EPSG:4326", 32633),
    (shapely.geometry.box(500100, 100, 500500, 1000), "EPSG:32610", 32610),
])
def test_auto_utm_epsg_for_geometry(geom, crs, epsg):
    assert auto_utm_epsg_for_geometry(geom, crs) == epsg


@pytest.mark.parametrize(["epsg", "expected"], [
    (32601, (1, True)), (32602, (2, True)), (32660, (60, True)),
    (32701, (1, False)), (32702, (2, False)), (32760, (60, False)),
    (32600, ValueError), (32661, ValueError),
    (32700, ValueError), (32761, ValueError),
    (31, ValueError), (-32740, ValueError),
])
def test_utm_zone_from_epsg(epsg, expected):
    if isinstance(expected, type) and issubclass(expected, Exception):
        with pytest.raises(expected):
            utm_zone_from_epsg(epsg)
    else:
        assert utm_zone_from_epsg(epsg) == expected


def test_geometry_to_crs_multipolygon():
    geometry = shapely.geometry.MultiPolygon(
        [
            shapely.geometry.box(500000, 5600000, 500100, 5600100),
            shapely.geometry.box(500200, 5600200, 500300, 5600300),
        ]
    )
    transformer = pyproj.Transformer.from_crs("EPSG:32631", "EPSG:4326", always_xy=True)
    expected = shapely.ops.transform(transformer.transform, geometry)
    # CRS objects bypass the cache, so this also checks construction once per geometry.
    source = pyproj.CRS.from_epsg(32631)
    with mock.patch.object(pyproj.Transformer, "from_crs", wraps=pyproj.Transformer.from_crs) as from_crs:
        result = geometry_to_crs(geometry, source, "EPSG:4326")
    assert result.equals_exact(expected, tolerance=0)
    from_crs.assert_called_once_with(crs_from=source, crs_to="EPSG:4326", always_xy=True)


@pytest.mark.skipif(ComparableVersion(pyproj.__version__) < "3.1", reason="Transformers are not thread-safe")
def test_area_reuses_geometry_transformer():
    geometry = shapely.geometry.box(500000, 5600000, 500100, 5600100)
    projected = geometry_to_crs(geometry, "EPSG:32631", "EPSG:4326")
    expected = area_in_square_meters(projected, "EPSG:4326")
    with mock.patch.object(pyproj.Transformer, "from_crs", wraps=pyproj.Transformer.from_crs) as from_crs:
        assert area_in_square_meters(geometry, "EPSG:32631") == pytest.approx(expected)
    from_crs.assert_not_called()
