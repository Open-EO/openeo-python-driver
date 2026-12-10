from openeo_driver.constants import JOB_STATUS, PARTIAL_JOB_STATUS


def test_get_partial_job_status():
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.CREATED) == "running"
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.QUEUED) == "running"
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.RUNNING) == "running"
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.FINISHED) == "finished"
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.ERROR) == "error"
    assert PARTIAL_JOB_STATUS.for_job_status(JOB_STATUS.CANCELED) == "canceled"
