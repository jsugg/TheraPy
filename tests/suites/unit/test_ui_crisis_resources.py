from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


def test_crisis_resources_keep_confirmed_contacts_during_country_changes() -> None:
    runner = Path(__file__).with_name("ui-crisis-resources.test.cjs")
    check_node_tests(
        runner, 7, cwd=runner.parents[3],
        required=(
            "initialization fills public contacts for a covered dialog that is already open",
            "a failed country save keeps the confirmed contacts and its error",
            "a superseded timezone result stays silent with the dialog open",
            "a superseded timezone result stays silent with the dialog closed",
            "a superseded override reset stays silent while a detection is pending",
            "an open dialog and its prompt switch together after the refreshed read",
            "reopening the dialog does not show contacts superseded while closed",
        ),
    )
