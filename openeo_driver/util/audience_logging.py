"""Tag log records with an `audience` ("user" by default, or "developer"), to allow retrieving user-facing logs only."""

import contextlib
import contextvars
import logging
from typing import Optional

AUDIENCE_USER = "user"
AUDIENCE_DEVELOPER = "developer"
AUDIENCE_ALL = "all"  # non-standard `audience` request value: no audience filtering
SUPPORTED_AUDIENCES = [AUDIENCE_USER, AUDIENCE_DEVELOPER, AUDIENCE_ALL]
AUDIENCE_ATTR = "audience"
_audience_context = contextvars.ContextVar("openeo_log_audience", default=None)


def _is_external_non_error(record: logging.LogRecord) -> bool:
    """Is this a DEBUG/INFO/WARNING record from a third-party (non-openEO) logger?"""
    return record.levelno < logging.ERROR and not record.name.split(".")[0].startswith("openeo")


class AudienceLoggingFilter(logging.Filter):
    """
    Stamp `audience: "user"` on log records that don't carry an audience yet
    (use `extra={"audience": "developer"}` or `DeveloperLogger` for developer-only records).
    DEBUG, INFO and WARNING records from external dependencies are developer-only, except inside `user_facing_log_context`
    (UDF code: all logging is user-facing).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if _is_external_non_error(record) and _audience_context.get() != AUDIENCE_USER:
            setattr(record, AUDIENCE_ATTR, AUDIENCE_DEVELOPER)
        elif not getattr(record, AUDIENCE_ATTR, None):
            setattr(record, AUDIENCE_ATTR, AUDIENCE_USER)
        return True


@contextlib.contextmanager
def user_facing_log_context():
    token = _audience_context.set(AUDIENCE_USER)
    try:
        yield
    finally:
        _audience_context.reset(token)


@contextlib.contextmanager
def user_code_log_context(logger: logging.Logger, failure_message: str):
    """
    Run user-provided code (e.g. a UDF) so that everything it logs is user-facing,
    and log its failure (with traceback) as user-facing too, before re-raising.
    Spark would otherwise only report such a failure through (developer) JVM logs.
    """
    with user_facing_log_context():
        try:
            yield
        except Exception:
            logger.exception(failure_message)
            raise


class UserFacingLogger(logging.LoggerAdapter):
    """
    Logger adapter marking records as user-facing:

        user_log = UserFacingLogger(logging.getLogger(__name__))
        user_log.info("Requested extent contains no products for collection X")
    """

    def __init__(self, logger: logging.Logger, extra: Optional[dict] = None):
        super().__init__(logger, extra or {})

    def process(self, msg, kwargs):
        kwargs["extra"] = {**self.extra, **(kwargs.get("extra") or {}), AUDIENCE_ATTR: AUDIENCE_USER}
        return msg, kwargs


class DeveloperLogger(logging.LoggerAdapter):
    """
    Logger adapter marking records as developer-only:

        dev_log = DeveloperLogger(logging.getLogger(__name__))
        dev_log.info("Retrying STAC request after timeout")
    """

    def __init__(self, logger: logging.Logger, extra: Optional[dict] = None):
        super().__init__(logger, extra or {})

    def process(self, msg, kwargs):
        kwargs["extra"] = {**self.extra, **(kwargs.get("extra") or {}), AUDIENCE_ATTR: AUDIENCE_DEVELOPER}
        return msg, kwargs

