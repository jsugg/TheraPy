from typing import Any

import pytest

from tests.suites.dom import (
    test_a_re_press_while_a_turn_is_stopping_keeps_both_whole as repress,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.worklet_capture import simulate_render_device_rate

pytestmark = pytest.mark.dom


def test_completed_successor_is_still_one_publication_after_the_ack_deadline(
    app: AppHarness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulate_render_device_rate(app, 16000)
    evaluate = app.page.evaluate

    def observe_after_deadline(expression: str, *args: Any, **kwargs: Any) -> Any:
        if expression == '() => window.__beginDraftWitnesses':
            app.page.wait_for_timeout(10100)
        return evaluate(expression, *args, **kwargs)

    monkeypatch.setattr(app.page, 'evaluate', observe_after_deadline)
    repress.test_a_done_that_never_comes_does_not_hold_back_the_next_turn(app, 'worklet')
