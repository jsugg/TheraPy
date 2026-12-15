from collections.abc import Callable, MutableMapping
from typing import TypedDict

from . import jsonld as jsonld

class RemoteDocument(TypedDict):
    contextUrl: str | None
    documentUrl: str
    document: object

class ContextResolver:
    def __init__(
        self,
        shared_cache: MutableMapping[str, object],
        document_loader: Callable[[str, dict[str, object]], RemoteDocument],
    ) -> None: ...
