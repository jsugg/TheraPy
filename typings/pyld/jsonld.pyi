from collections.abc import Callable
from typing import TypedDict

from . import ContextResolver, RemoteDocument

class ExpandOptions(TypedDict, total=False):
    documentLoader: Callable[[str, dict[str, object]], RemoteDocument]
    contextResolver: ContextResolver
    expandContext: dict[str, object]
    base: str

class JsonLdError(Exception):
    code: str | None

def expand(input_: object, options: ExpandOptions | None = ...) -> list[object]: ...
