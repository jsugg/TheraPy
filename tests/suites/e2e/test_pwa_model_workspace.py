import time

from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.pwa_helpers import agent_turn as _agent_turn
from tests.suites.e2e.pwa_helpers import open_claim_editors as _open_claim_editors
from therapy.observability.interactions import require_json_object


def test_model_workspace_graph_pending_corpus_and_sovereignty(
    page: Page, e2e_server: str
) -> None:
    page_errors: list[str] = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    for index in range(3):
        _agent_turn(
            page,
            e2e_server,
            f"Late meeting {index} drains my energy.",
            finalize=True,
        )
        _agent_turn(
            page,
            e2e_server,
            f"My brother is a sensitive ongoing thread {index}.",
            finalize=True,
        )

    page.goto(f"{e2e_server}/#model")
    workspace = page.locator("#model-workspace")
    expect(workspace).to_be_visible(timeout=15_000)
    expect(page.locator(".app-header")).to_be_hidden()
    expect(page.locator("#model-nodes .model-item")).to_have_count(3, timeout=15_000)
    expect(page.locator("#model-edges .model-item")).to_have_count(1, timeout=15_000)
    assert page_errors == []

    channel_settings = {
        "enabled": True,
        "timezone": "UTC",
        "quiet_start": "00:00",
        "quiet_end": "00:00",
        "schedule_time": "12:00",
        "schedule_day": 2,
        "frequency": "weekly",
        "topic": None,
    }
    for channel in ("greeting", "digest"):
        response = page.request.put(
            f"{e2e_server}/api/proactivity/{channel}", data=channel_settings
        )
        assert response.ok, response.text()
    digest = page.request.post(
        f"{e2e_server}/api/testing/proactivity/run",
        data={
            "channel": "digest",
            "due_at": "2036-07-15T14:00:00+00:00",
            "now": "2036-07-15T14:00:00+00:00",
            "idempotency_key": "browser-digest",
        },
    )
    assert digest.ok, digest.text()
    page.reload()
    expect(page.locator("#memory-tabs [role=tab]")).to_have_count(3)
    expect(page.locator("#model-graph")).to_be_visible()
    expect(page.locator("#graph-view-toggle")).to_have_count(0)
    expect(page.get_by_role("button", name="Apply")).to_have_count(0)
    page.locator('#memory-tabs [data-memory-tab="outreach"]').click()
    expect(page.locator("#memory-panel-outreach")).to_be_visible()
    expect(page.locator("#in-app-outreach")).to_contain_text(
        "One observation is waiting for your take"
    )
    expect(page.locator("#digest-list")).to_contain_text("Late meetings recur.")
    page.locator('#memory-tabs [data-memory-tab="memories"]').click()

    page.locator('#model-graph [data-type="thread"]').first.click()
    expect(page.locator("#model-nodes .model-item")).to_have_count(1)
    expect(page.locator("#model-nodes")).to_contain_text(
        "My brother is a sensitive ongoing thread."
    )
    page.locator("#graph-type-active .active-type").click()
    page.locator('#graph-status-chips [data-value="proposed"]').click()
    expect(page.locator("#model-edges .model-item")).to_have_count(1)
    # Clearing the filter reloads the workspace, and reloading does not update
    # this list — it throws it away and builds it again. A claim opened while
    # that is in flight is opened on an article about to be replaced, and the
    # one that takes its place is closed, so the box the test just asked for is
    # hidden. Waiting for the rebuild the app already announces is waiting for
    # the list I will actually be clicking into.
    #
    # The busy flag alone does not say that, because it is only raised once the
    # reload starts: asked too early it reads "not busy" for a rebuild that has
    # not begun, which is the same green as one that has finished. Holding the
    # click until its `/api/graph` is in puts the flag past that ambiguity.
    with page.expect_response(lambda response: "/api/graph" in response.url):
        page.locator('#graph-status-chips [data-value=""]').click()
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    late_claim = page.locator("#model-nodes .model-item").filter(
        has_text="Late meetings recur."
    )
    late_claim.click()
    expect(late_claim.locator(".claim-detail")).to_be_visible()
    # Opening a claim shows its box at once and fills it from the server after,
    # and says which of those it is doing with `aria-busy`. Waiting for the box
    # to exist is therefore waiting for the wrong thing: it exists empty. The
    # attribute is removed rather than set to "false" when the answer lands, so
    # the readable form of "ready" is "no longer busy".
    expect(late_claim.locator(".claim-detail")).not_to_have_attribute(
        "aria-busy", "true"
    )
    expect(late_claim.locator(".claim-detail")).to_contain_text(
        "Evidence and provenance"
    )
    expect(late_claim.locator(".claim-detail ul li")).to_have_count(3)

    assert page_errors == []
    expect(page.locator("#model-graph")).to_be_visible()
    expect(page.locator("#model-graph .graph-cluster")).to_have_count(2)

    pending_late = page.locator("#pending-insights .model-item").filter(
        has_text="Late meetings recur."
    )
    pending_late.get_by_role("button", name="Confirm").click()
    expect(page.locator(".toast .undo")).to_be_visible()
    # The claim flips to its settled state only after the undo window expires
    # (Toast fires onExpire, then the workspace reloads) — expecting the state
    # IS the expiry wait; no blind sleep needed.
    expect(late_claim).to_contain_text("Confirmed", timeout=15_000)

    brother_pending = page.locator("#pending-insights .model-item").filter(
        has_text="My brother is a sensitive ongoing thread."
    )
    brother_pending.get_by_role("button", name="Reject").click()
    brother_claim = page.locator("#model-nodes .model-item").filter(
        has_text="My brother is a sensitive ongoing thread."
    )
    expect(brother_claim).to_contain_text("Rejected", timeout=15_000)
    brother_claim.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="delete"]').click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator(".toast .undo")).to_be_visible()
    page.locator(".toast .undo").click()
    expect(brother_claim).to_be_visible()
    brother_claim.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="delete"]').click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator("#model-nodes")).not_to_contain_text(
        "My brother is a sensitive ongoing thread.", timeout=15_000
    )

    energy_claim = page.locator("#model-nodes .model-item").filter(
        has_text="Energy drops after late meetings."
    )
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    energy_claim.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="edit"]').click()
    try:
        energy_claim.locator(".claim-inline-editor textarea").fill(
            "Energy drops after late meetings end."
        )
    except PlaywrightTimeoutError:
        # `fill` says only that a selector never resolved, and three unrelated
        # faults produce exactly that: the list was rebuilt and took the editor
        # with it, the page-global sheet opened an editor on a *different*
        # claim, or the editor was built without its textarea. Which of them it
        # is comes down to where the open editors are, so say where they are --
        # then re-raise the original error unchanged. No assertion is added and
        # none is weakened; a passing run never reaches this.
        print(f"[pwa] openEditors={_open_claim_editors(page)}")
        raise
    energy_claim.locator(".claim-inline-editor").get_by_role(
        "button", name="Save"
    ).click()
    expect(page.locator("#model-nodes")).to_contain_text(
        "Energy drops after late meetings end."
    )
    page.locator(".toast .undo").click()
    expect(page.locator("#model-nodes")).to_contain_text(
        "Energy drops after late meetings."
    )
    energy_claim = page.locator("#model-nodes .model-item").filter(
        has_text="Energy drops after late meetings."
    )
    expect(page.locator("#model-nodes")).not_to_have_attribute("aria-busy", "true")
    energy_claim.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="edit"]').click()
    try:
        energy_claim.locator(".claim-inline-editor textarea").fill(
            "Energy drops after late meetings end."
        )
    except PlaywrightTimeoutError:
        # `fill` says only that a selector never resolved, and three unrelated
        # faults produce exactly that: the list was rebuilt and took the editor
        # with it, the page-global sheet opened an editor on a *different*
        # claim, or the editor was built without its textarea. Which of them it
        # is comes down to where the open editors are, so say where they are --
        # then re-raise the original error unchanged. No assertion is added and
        # none is weakened; a passing run never reaches this.
        print(f"[pwa] openEditors={_open_claim_editors(page)}")
        raise
    energy_claim.locator(".claim-inline-editor").get_by_role(
        "button", name="Save"
    ).click()

    pending_edge = page.locator("#pending-insights .model-item").filter(
        has_text="Connection ·"
    )
    pending_edge.get_by_role("button", name="Confirm").click()
    relationship = page.locator("#model-edges .model-item").first
    expect(relationship).to_contain_text("Confirmed", timeout=15_000)
    relationship.get_by_role("button", name="More").click()
    page.locator('.sheet button[data-id="delete"]').click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator("#model-edges")).to_contain_text(
        "No matching relationships.", timeout=15_000
    )

    # A boundary is a rule about future behaviour, not something learned, so it
    # now sits under "Your data" beside the other controls over the record.
    page.locator('#memory-tabs [data-memory-tab="data"]').click()
    expect(page.locator("#memory-panel-data")).to_be_visible()
    page.locator("#boundary-kind").select_option("never_initiate")
    page.locator("#boundary-value").fill("private topic")
    page.get_by_role("button", name="Add boundary").click()
    # The row reads as a sentence, never the raw enum the kind select carries.
    expect(page.locator("#boundary-list")).to_contain_text(
        "Never reach out about private topic."
    )
    boundary = page.locator("#boundary-list .boundary-row").filter(
        has_text="Never reach out about private topic."
    )
    boundary.get_by_role("button", name="Remove").click()
    asked_at = time.monotonic()
    page.locator('.sheet button[data-id="confirm"]').click()
    confirmed_at = time.monotonic()
    expect(page.locator(".toast .undo")).to_be_visible()
    toast_seen_at = time.monotonic()
    page.locator(".toast .undo").click()
    undone_at = time.monotonic()
    try:
        expect(boundary).to_be_visible()
    except AssertionError:
        # Removing a limit carries an `onExpire` and no `onUndo`: the delete is
        # deferred, so undo means the delete never runs and the row is never
        # taken out of the page at click time. A row missing here therefore says
        # the click landed after the toast's own five-second window had closed
        # -- and the one thing the failure cannot say is where those seconds
        # went, since the wait for the toast is budgeted at exactly that window.
        # Say where they went, then re-raise the original error unchanged. No
        # assertion is added and none is weakened; a passing run never reaches
        # this.
        print(
            "[pwa] undo splits ms:"
            f" confirm={(confirmed_at - asked_at) * 1000:.0f}"
            f" toast={(toast_seen_at - confirmed_at) * 1000:.0f}"
            f" click={(undone_at - toast_seen_at) * 1000:.0f}"
        )
        raise
    boundary.get_by_role("button", name="Remove").click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator("#boundary-list")).to_contain_text(
        "No boundaries configured.", timeout=15_000
    )

    expect(page.locator("#memory-panel-data")).to_be_visible()
    page.locator("#research-file").set_input_files(
        {
            "name": "planning.md",
            "mimeType": "text/markdown",
            "buffer": b"# Planning transitions\n\nA visible checklist reduces planning load.",
        }
    )
    page.get_by_role("button", name="Import locally").click()
    research = page.locator("#research-documents .model-item").filter(
        has_text="planning"
    )
    expect(research).to_be_visible()
    research.get_by_role("button", name="Preview or correct").click()
    expect(page.locator("#model-detail-body")).to_contain_text(
        "section-planning-transitions-block-1"
    )
    page.locator("#model-detail-body").get_by_role("button", name="Correct").click()
    page.locator("[data-sheet-input]").fill(
        "A visible checklist can reduce planning load during transitions."
    )
    page.locator('.sheet button[data-id="save"]').click()
    expect(research).to_be_visible()

    research.get_by_role("button", name="Delete").click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator(".toast .undo")).to_be_visible()
    page.locator(".toast .undo").click()
    expect(research).to_be_visible()
    research.get_by_role("button", name="Delete").click()
    page.locator('.sheet button[data-id="confirm"]').click()
    expect(page.locator("#research-documents")).to_contain_text(
        "No local research imported.", timeout=15_000
    )

    expect(page.locator("#data-export")).to_be_visible()
    expect(page.locator("#data-restore-file")).to_be_visible()
    expect(page.locator("#data-restore")).to_be_visible()
    expect(page.locator("#data-delete")).to_be_visible()

    with page.expect_download() as download_info:
        page.locator("#data-export").click()
    export_path = download_info.value.path()
    assert export_path is not None

    page.locator("#data-delete").click()
    page.locator("[data-sheet-input]").fill("DELETE EVERYTHING")
    with page.expect_response(
        lambda response: response.url == f"{e2e_server}/api/data"
        and response.request.method == "DELETE"
    ) as delete_info:
        page.locator('.sheet button[data-id="save"]').click()
    deleted = delete_info.value
    assert deleted.status == 200, deleted.text()
    assert require_json_object(deleted.json(), "delete response").get("deleted") is True
    expect(page.locator("#model-nodes")).to_contain_text("No matching memories.")

    page.locator("#data-restore-file").set_input_files(export_path)
    page.locator("#data-restore").click()
    page.locator("[data-sheet-input]").fill("RESTORE")
    with page.expect_response(
        lambda response: response.url == f"{e2e_server}/api/data/restore"
        and response.request.method == "POST"
    ) as restore_info:
        page.locator('.sheet button[data-id="save"]').click()
    restored = restore_info.value
    assert restored.status == 200, restored.text()
    assert isinstance(
        require_json_object(restored.json(), "restore response").get("restored"), dict
    )
    expect(page.locator("#model-nodes")).to_contain_text("Late meetings recur.")
