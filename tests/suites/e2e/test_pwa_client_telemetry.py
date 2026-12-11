import re

from playwright.sync_api import Page, Request, expect


def test_client_telemetry_queue_is_bounded_and_flushes(
    telemetry_page: Page, e2e_server: str
) -> None:
    page = telemetry_page
    page.goto(f"{e2e_server}/")

    queue = page.evaluate(
        """() => {
          const realFetch = window.fetch;
          window.__realFetch = realFetch;
          window.fetch = (resource, options) => {
            const url = typeof resource === "string" ? resource : resource.url;
            if (url.endsWith("/api/telemetry/client")) return new Promise(() => {});
            return realFetch(resource, options);
          };
          for (let index = 0; index < 60; index += 1) {
            window.telemetry.enqueue({name: "shell_fetch", outcome: "success"});
          }
          return {
            exists: typeof window.telemetry === "object",
            size: window.telemetry.size,
          };
        }"""
    )
    assert queue == {"exists": True, "size": 50}

    page.evaluate("() => { window.fetch = window.__realFetch || window.fetch; }")
    page.reload()
    requests: list[Request] = []
    with page.expect_response(
        lambda response: (
            response.url.endswith("/api/telemetry/client")
            and response.request.method == "POST"
        )
    ) as first_response:
        status = page.evaluate(
            """async () => {
              const report = new Map([
                ["pair", {
                  type: "candidate-pair", selected: true,
                  currentRoundTripTime: 0.0125,
                  localCandidateId: "local", remoteCandidateId: "remote-secret",
                }],
                ["local", {
                  type: "local-candidate", candidateType: "relay",
                  address: "10.0.0.1", port: 4242,
                }],
                ["inbound", {
                  type: "inbound-rtp", kind: "audio", jitter: 0.003,
                  bytesReceived: 1000, packetsLost: 1, packetsReceived: 9,
                  concealedSamples: 2, ssrc: 123456, codecId: "codec-secret",
                }],
              ]);
              await sampleWebRtcStats({getStats: async () => report});
              window.telemetry.enqueue({
                name: "webrtc_sample", outcome: "success", rtt_ms: 12.5,
                packet_loss_ratio: 2, candidate_type: "prflx",
                text: "must not leave the page", url: "/private", id: "secret",
              });
              return await window.telemetry.flush();
            }"""
        )
    assert status == 200
    assert first_response.value.status == 200
    requests.append(first_response.value.request)

    with page.expect_response(
        lambda response: (
            response.url.endswith("/api/telemetry/client")
            and response.request.method == "POST"
        )
    ) as second_response:
        status = page.evaluate(
            """async () => {
              window.telemetry.enqueue({name: "shell_fetch", outcome: "fallback"});
              return await window.telemetry.flush();
            }"""
        )
    assert status == 200
    assert second_response.value.status == 200
    requests.append(second_response.value.request)

    first_payload = requests[0].post_data_json
    assert first_payload is not None
    first_events = first_payload["events"]
    assert {
        "name": "webrtc_sample",
        "outcome": "success",
        "rtt_ms": 12.5,
    } in first_events
    assert {
        "name": "webrtc_sample",
        "outcome": "success",
        "rtt_ms": 12.5,
        "jitter_ms": 3,
        "packet_loss_ratio": 0.1,
        "concealed_samples": 2,
        "candidate_type": "relay",
    } in first_events
    assert all(
        forbidden not in (requests[0].post_data or "")
        for forbidden in (
            "10.0.0.1",
            "remote-secret",
            "codec-secret",
            "must not leave the page",
            "/private",
        )
    )
    traceparents = [request.headers["traceparent"] for request in requests]
    assert all(
        re.fullmatch(r"00-[0-9a-f]{32}-[0-9a-f]{16}-01", value)
        for value in traceparents
    )
    assert len(set(traceparents)) == 1


def test_client_telemetry_records_service_worker_registration(
    telemetry_page: Page, e2e_server: str
) -> None:
    page = telemetry_page
    page.goto(f"{e2e_server}/")
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    page.wait_for_function("window.telemetry.size >= 1", timeout=10_000)

    with page.expect_response(
        lambda response: (
            response.url.endswith("/api/telemetry/client")
            and response.request.method == "POST"
        )
    ) as response_info:
        status = page.evaluate("() => window.telemetry.flush()")
    assert status == 200
    payload = response_info.value.request.post_data_json
    assert payload is not None
    events = payload["events"]
    assert {"name": "sw_lifecycle", "outcome": "success"} in events


def test_traceparent_correlates_page_telemetry_with_offer(
    trace_correlation_page: Page, e2e_server: str
) -> None:
    page = trace_correlation_page
    page.goto(f"{e2e_server}/")
    with page.expect_response(
        lambda response: (
            response.url.endswith("/api/telemetry/client")
            and response.request.method == "POST"
        )
    ) as telemetry_info:
        status = page.evaluate(
            """async () => {
              window.telemetry.enqueue({name: "shell_fetch", outcome: "success"});
              return await window.telemetry.flush();
            }"""
        )
    assert status == 200
    traceparent = telemetry_info.value.request.headers["traceparent"]

    with page.expect_request(
        lambda request: "/api/offer" in request.url and request.method == "POST"
    ) as offer_info:
        page.locator("#mic").click()
    assert offer_info.value.headers["traceparent"] == traceparent
    expect(page.locator("#status")).to_have_text("listening", timeout=60_000)
    page.evaluate("() => disconnectVoice()")
