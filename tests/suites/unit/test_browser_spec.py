from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from tests.utils.browser import BrowserSpec


def _change_engine(spec: BrowserSpec) -> None:
    attribute = "engine"
    setattr(spec, attribute, "firefox")


def _change_nested_option(spec: BrowserSpec) -> None:
    viewport = cast(MutableMapping[str, object], spec.context_options["viewport"])
    viewport["width"] = 800


def test_chromium_spec_has_consistent_shared_and_chromium_flags() -> None:
    spec = BrowserSpec.chromium()

    assert spec.engine == "chromium"
    assert "--disable-dev-shm-usage" in spec.launch_args
    assert "--no-sandbox" in spec.launch_args


def test_firefox_spec_does_not_receive_chromium_only_flags() -> None:
    spec = BrowserSpec.firefox()

    assert spec.engine == "firefox"
    assert "--disable-dev-shm-usage" not in spec.launch_args
    assert "--no-sandbox" not in spec.launch_args


def test_android_spec_is_chromium_mobile_with_touch() -> None:
    spec = BrowserSpec.android()

    assert spec.engine == "chromium"
    assert "--disable-dev-shm-usage" in spec.launch_args
    assert spec.context_options["is_mobile"] is True
    assert spec.context_options["has_touch"] is True
    assert spec.context_options["viewport"] == {"width": 412, "height": 915}


def test_browser_spec_is_frozen_and_nested_options_are_immutable() -> None:
    spec = BrowserSpec.android()

    with pytest.raises(FrozenInstanceError):
        _change_engine(spec)
    with pytest.raises(TypeError):
        cast(MutableMapping[str, object], spec.context_options)["has_touch"] = False
    with pytest.raises(TypeError):
        _change_nested_option(spec)
