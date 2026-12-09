from collections.abc import Mapping
from contextlib import AbstractContextManager

def configure(
    *,
    application_name: str = ...,
    server_address: str = ...,
    sample_rate: int = ...,
    detect_subprocesses: bool = ...,
    oncpu: bool = ...,
    gil_only: bool = ...,
    report_pid: bool = ...,
    report_thread_id: bool = ...,
    tags: Mapping[str, str] = ...,
) -> None: ...
def shutdown() -> None: ...
def tag_wrapper(tags: Mapping[str, str]) -> AbstractContextManager[None]: ...
