"""Miscellaneous process implementations."""

import datetime
import logging
import re
import time
from typing import Union

from dateutil.relativedelta import relativedelta

from openeo_driver.datacube import DriverDataCube
from openeo_driver.dry_run import DryRunDataTracer
from openeo_driver.processes import ProcessArgs, ProcessSpec
from openeo_driver.processgraph.registry import (
    ENV_DRY_RUN_TRACER,
    NoPythonImplementationError,
    non_standard_process,
    process,
    process_registry_2xx,
    process_registry_100,
)
from openeo_driver.save_result import NullResult
from openeo_driver.specs import read_spec
from openeo_driver.utils import EvalEnv

_log = logging.getLogger(__name__)


@process
def constant(args: ProcessArgs, env: EvalEnv):
    return args.get_required("x")


@process_registry_100.add_function(spec=read_spec("openeo-processes/1.x/proposals/inspect.json"))
@process_registry_2xx.add_function(spec=read_spec("openeo-processes/2.x/proposals/inspect.json"))
def inspect(args: ProcessArgs, env: EvalEnv):
    data = args.get_required("data")
    message = args.get_optional("message", default="")
    code = args.get_optional("code", default="User")
    level = args.get_optional("level", default="info")
    if message:
        _log.log(level=logging.getLevelName(level.upper()), msg=message)
    data_message = str(data)
    if isinstance(data, DriverDataCube):
        data_message = str(data.metadata)
    _log.log(level=logging.getLevelName(level.upper()), msg=data_message)
    return data


@non_standard_process(
    ProcessSpec("sleep", description="Sleep for given amount of seconds (and just pass-through given data).")
    .param("data", description="Data to pass through.", schema={}, required=False)
    .param("seconds", description="Number of seconds to sleep.", schema={"type": "number"}, required=True)
    .returns("Original data", schema={})
)
def sleep(args: ProcessArgs, env: EvalEnv):
    data = args.get_required("data")
    seconds = args.get_required("seconds", expected_type=(int, float))
    dry_run_tracer: DryRunDataTracer = env.get(ENV_DRY_RUN_TRACER)
    if not dry_run_tracer:
        _log.info("Sleeping {s} seconds".format(s=seconds))
        time.sleep(seconds)
    return data


@non_standard_process(
    ProcessSpec("discard_result", description="Discards given data. Used for side-effecting purposes.")
    .param("data", description="Data to discard.", schema={}, required=False)
    .returns("Nothing", schema={})
)
def discard_result(args: ProcessArgs, env: EvalEnv):
    return NullResult()


@process_registry_100.add_function(spec=read_spec("openeo-processes/1.x/proposals/date_shift.json"))
@process_registry_2xx.add_function(spec=read_spec("openeo-processes/2.x/proposals/date_shift.json"))
def date_shift(args: ProcessArgs, env: EvalEnv) -> str:
    date = args.get_required("date", expected_type=str).upper()
    value = int(args.get_required("value", expected_type=int))
    unit = args.get_enum("unit", options={"year", "month", "week", "day", "hour", "minute", "second", "millisecond"})
    zone = re.search(r"(?:Z|[+-]\d{2}:\d{2})\Z", date)
    date_format = "%Y-%m-%d"
    if zone:
        date_format += "T%H:%M:%S.%f%z" if "." in date else "T%H:%M:%S%z"
    start = datetime.datetime.strptime(date, date_format)
    if unit == "millisecond":
        shifted = start + datetime.timedelta(milliseconds=value)
    else:
        shifted = start + relativedelta(**{unit + "s": value})
    if zone is None:
        return shifted.date().isoformat()

    timespec = "milliseconds" if shifted.microsecond and shifted.microsecond % 1000 == 0 else "auto"
    # Preserve the original offset, including RFC 3339's unknown local offset (-00:00).
    return shifted.replace(tzinfo=None).isoformat(timespec=timespec) + zone.group()


@process_registry_2xx.add_function(spec=read_spec("openeo-processes/2.x/proposals/date_between.json"))
def date_between(args: ProcessArgs, env: EvalEnv) -> bool:
    raise NoPythonImplementationError


@process_registry_100.add_simple_function(name="if")
@process_registry_2xx.add_simple_function(name="if")
def if_(value: Union[bool, None], accept, reject=None):
    return accept if value else reject
