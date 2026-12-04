"""Immutable browser launch presets for test harnesses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Playwright

BrowserEngine = Literal["chromium", "firefox"]

_CHROMIUM_FLAGS = ("--disable-dev-shm-usage", "--no-sandbox")


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        entries = cast(Mapping[str, object], value)
        frozen: dict[str, object] = {
            key: _freeze(item) for key, item in entries.items()
        }
        return MappingProxyType(frozen)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in cast(list[object], value))
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in cast(tuple[object, ...], value))
    return value


def _empty_options() -> Mapping[str, object]:
    return {}


@dataclass(frozen=True, slots=True)
class BrowserSpec:
    """A browser engine, immutable launch flags, and context defaults."""

    engine: BrowserEngine
    launch_args: tuple[str, ...] = ()
    context_options: Mapping[str, object] = field(default_factory=_empty_options)

    def __post_init__(self) -> None:
        object.__setattr__(self, "launch_args", tuple(self.launch_args))
        object.__setattr__(self, "context_options", _freeze(self.context_options))

    @classmethod
    def chromium(cls) -> BrowserSpec:
        """Headless Linux Chromium with shared-memory and sandbox flags."""
        return cls(engine="chromium", launch_args=_CHROMIUM_FLAGS)

    @classmethod
    def firefox(cls) -> BrowserSpec:
        """Firefox with no Chromium-only command-line flags."""
        return cls(engine="firefox")

    @classmethod
    def android(cls) -> BrowserSpec:
        """Chromium configured to emulate a modern Android touch viewport."""
        return cls(
            engine="chromium",
            launch_args=_CHROMIUM_FLAGS,
            context_options={
                "viewport": {"width": 412, "height": 915},
                "device_scale_factor": 2.625,
                "is_mobile": True,
                "has_touch": True,
            },
        )


def launch(spec: BrowserSpec, playwright: Playwright) -> Browser:
    """Launch the requested engine with its immutable preset flags."""
    browser_type = getattr(playwright, spec.engine)
    return browser_type.launch(args=list(spec.launch_args))
