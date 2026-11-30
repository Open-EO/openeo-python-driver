import pytest

from openeo_driver.testing import TEST_USER_AUTH_HEADER, ApiTester
from openeo_driver.users.auth import HttpAuthHandler
from .data import TEST_DATA_ROOT


@pytest.fixture
def api100(client) -> ApiTester:
    data_root = TEST_DATA_ROOT / "pg" / "1.0"
    return ApiTester(api_version="1.0.0", client=client, data_root=data_root)


def test_basic_ok(api100):
    pg = {"add": {"process_id": "add", "arguments": {"x": 3, "y": 5}, "result": True}}
    res = api100.validation(pg)
    assert res.json == {"errors": []}


@pytest.mark.parametrize(["pg", "expected_code", "expected_message"], [
    ({}, "ProcessGraphInvalid", "No result node in process graph: {}"),
    (
            {"add": {"process_id": "fluxbormav", "arguments": {"x": 3, "y": 5}, "result": True}},
            "ProcessUnsupported",
            "Process with identifier 'fluxbormav' is not available in namespace 'None'.",
    ),
    (
            {"lc": {"process_id": "load_collection", "arguments": {"id": "flehmeh"}, "result": True}},
            "CollectionNotFound", "Collection 'flehmeh' does not exist."
    )
])
def test_basic_fail(api100, pg, expected_code, expected_message):
    res = api100.validation(pg)
    errors = res.json["errors"]
    assert errors == [{"code": expected_code, "message": expected_message}]


class TestUserDefinedProcessValidation:
    UDP_DEFINITION = {
        "id": "my_add",
        "description": "Add two to a number.",
        "parameters": [{"name": "x", "description": "Input number.", "schema": {"type": "number"}}],
        "returns": {"description": "Sum.", "schema": {"type": "number"}},
        "process_graph": {
            "add": {
                "process_id": "add",
                "arguments": {"x": {"from_parameter": "x"}, "y": 2},
                "result": True,
            }
        },
    }

    @pytest.mark.parametrize(
        ["namespace", "headers", "inner_process", "expected_errors"],
        [
            pytest.param("user", TEST_USER_AUTH_HEADER, "add", [], id="user-namespace"),
            pytest.param(None, TEST_USER_AUTH_HEADER, "add", [], id="null-namespace"),
            pytest.param(
                "user",
                {"Authorization": "Bearer " + "basic//" + HttpAuthHandler.build_basic_access_token("Other")},
                "add",
                [
                    {
                        "code": "ProcessUnsupported",
                        "message": "Process with identifier 'my_add' is not available in namespace 'user'.",
                    }
                ],
                id="different-user",
            ),
            pytest.param(
                "backend",
                TEST_USER_AUTH_HEADER,
                "add",
                [
                    {
                        "code": "ProcessUnsupported",
                        "message": "Process with identifier 'my_add' is not available in namespace 'backend'.",
                    }
                ],
                id="backend-namespace",
            ),
            pytest.param(
                "user",
                {},
                "add",
                [
                    {
                        "code": "ProcessUnsupported",
                        "message": "Process with identifier 'my_add' is not available in namespace 'user'.",
                    }
                ],
                id="anonymous",
            ),
            pytest.param(
                "user",
                TEST_USER_AUTH_HEADER,
                "unknown",
                [
                    {
                        "code": "ProcessUnsupported",
                        "message": "Process with identifier 'unknown' is not available in namespace 'None'.",
                    }
                ],
                id="unsupported-inner-process",
            ),
        ],
    )
    def test_validate_user_defined_process(self, api100, namespace, headers, inner_process, expected_errors):
        definition = {
            **self.UDP_DEFINITION,
            "process_graph": {
                "add": {
                    **self.UDP_DEFINITION["process_graph"]["add"],
                    "process_id": inner_process,
                }
            },
        }
        api100.put("/process_graphs/my_add", json=definition, headers=TEST_USER_AUTH_HEADER).assert_status_code(200)
        process = {
            "process_graph": {
                "udp": {"process_id": "my_add", "namespace": namespace, "arguments": {"x": 3}, "result": True}
            }
        }
        response = api100.post("/validation", json=process, headers=headers).assert_status_code(200)
        assert response.json == {"errors": expected_errors}


@pytest.mark.parametrize(
    ["headers", "expected_status", "expected_code"],
    [
        pytest.param({}, 200, None, id="anonymous"),
        pytest.param(TEST_USER_AUTH_HEADER, 200, None, id="authenticated"),
        pytest.param({"Authorization": "Bearer " + "invalid"}, 403, "TokenInvalid", id="invalid-token"),
        pytest.param(
            {"Authorization": "Bearer " + "basic//" + HttpAuthHandler.build_basic_access_token("Mark")},
            403,
            "PermissionsInsufficient",
            id="dummy-backend-rejects-mark",
        ),
    ],
)
def test_validation_authentication(api100, headers, expected_status, expected_code):
    pg = {"add": {"process_id": "add", "arguments": {"x": 3, "y": 5}, "result": True}}
    response = api100.post("/validation", json={"process_graph": pg}, headers=headers)
    if expected_code:
        response.assert_error(expected_status, expected_code)
    else:
        assert response.assert_status_code(expected_status).json == {"errors": []}


def test_load_collection_basic(api100, backend_implementation):
    pg = {
        "lc": {
            "process_id": "load_collection",
            "arguments": {
                "id": "S2_FOOBAR",
                "spatial_extent": {"west": 1, "east": 2, "south": 3, "north": 4},
                "temporal_extent": ["2021-02-01", "2021-02-20"],
            },
            "result": True,
        }
    }
    res = api100.validation(pg)
    errors = res.json["errors"]
    assert errors == [{"code": "MissingProduct", "message": "Tile 4322 not available"}]


def test_validate_zero_area(api100, backend_implementation):
    pg = {
        "lc": {
            "process_id": "load_collection",
            "arguments": {"id": "S2_FOOBAR", "spatial_extent": {"west": 1, "east": 1, "south": 1, "north": 1}},
            "result": True,
        }
    }
    res = api100.validation(pg)
    errors = res.json["errors"]
    assert errors == []


@pytest.mark.parametrize(
    ["spatial_extent", "expected_message_part"],
    [
        ([1, 2, 3, 4], "Expected dictionary/mapping but got"),
        (
            {"west": [0], "south": 60.11, "east": 25.24, "north": 60.35},
            "'west' must be a number, but got [0].",
        ),
        (
            {"west": 5, "south": 51.215, "east": 4, "north": 51.22},
            "'west' must be smaller than 'east'",
        ),
        (
            {"west": 4, "south": 51.22, "east": 5, "north": 51.215},
            "'south' must be smaller than 'north'",
        ),
        (
            {
                "west": 4329317.717132108,
                "east": 4330615.2810456185,
                "north": 3005295.0854642093,
                "south": 3003997.791438847,
            },
            "outside the valid EPSG:4326 range while no 'crs' was specified",
        ),
    ],
)
def test_validation_load_collection_invalid_spatial_extent(api100, spatial_extent, expected_message_part):
    pg = {
        "lc": {
            "process_id": "load_collection",
            "arguments": {"id": "S2_FOOBAR", "spatial_extent": spatial_extent},
            "result": True,
        }
    }
    res = api100.validation(pg)
    errors = res.json["errors"]
    assert len(errors) == 1
    assert errors[0]["code"] == "ProcessParameterInvalid"
    assert expected_message_part in errors[0]["message"]


@pytest.mark.parametrize(
    "spatial_extent",
    [
        {"west": -200, "south": 51.215, "east": -190, "north": 51.22},
        {"west": 4, "south": 95, "east": 5, "north": 96},
    ],
)
def test_validation_load_collection_spatial_extent_lenient_epsg4326_default_bounds(api100, spatial_extent):
    pg = {
        "lc": {
            "process_id": "load_collection",
            "arguments": {"id": "S2_FOOBAR", "spatial_extent": spatial_extent},
            "result": True,
        }
    }
    res = api100.validation(pg)
    errors = res.json["errors"]
    assert all(error["code"] != "ProcessParameterInvalid" for error in errors)
