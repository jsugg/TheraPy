"""Told in the end, Retry sends one fenced request for the recording retained by main."""

import pytest

from tests.suites.dom.harness import AppHarness


@pytest.mark.fake_clock
@pytest.mark.parametrize(
    ("locale", "copy", "status"),
    [
        ("en", "Couldn't process this recording.", "failed"),
        ("es", "No se pudo preparar el audio de esta respuesta.", "audio_failed"),
        ("pt", "Não foi possível preparar o áudio desta resposta.", "audio_failed"),
    ],
)
def test_retry_sends_my_kept_recording_for_processing_again(
    app: AppHarness, locale: str, copy: str, status: str,
) -> None:
    app.page.evaluate("""([locale, status]) => {
        I18n.setLocale(locale);
        setOpenSession('test-session');
        window.__retryPosts = [];
        window.__reading = {turns: [], voice_intakes: [{turn_id: 'recording',
            session_id: 'test-session', status: 'processing', revision: 5, ordinal: 1}]};
        api = async (path, options) => {
            if (options?.method !== 'POST') return window.__reading;
            if (!window.__serving) throw Object.assign(new Error('away'), {status: 503});
            window.__retryPosts.push([path, JSON.parse(options.body)]);
            return await new Promise((resolve) => { window.__retryAccepted = resolve; });
        };
        if (status === 'audio_failed') addMessage('user', 'My recognized words', 'en', {
            id: 71, client_turn_id: 'recording', session_id: 'test-session',
        });
        reconcileDurableVoiceIntakeHistory([{turn_id: 'recording',
            session_id: 'test-session', status, revision: 4, ordinal: 1, retryable: true}]);
    }""", [locale, status])
    app.let_attempts_run(180)
    app.page.evaluate("() => { window.__serving = true; }")
    note = app.page.locator('[data-voice-recovery="recording"]')
    # Window: the button's render through two clicks while its POST is held.
    # RED: no genuine Retry button, untranslated copy, or a second request for U.
    assert note.count() == 1, "the retained failure has no recovery control"
    assert copy in (note.text_content() or "")
    note.locator("button").evaluate("button => { button.click(); button.click(); }")
    assert app.page.evaluate("() => window.__retryPosts") == [
        ["/api/sessions/test-session/voice-retry", {"turn_id": "recording", "revision": 4}]
    ]
    app.page.evaluate("() => window.__retryAccepted({status: 'processing'})")
    app.page.evaluate("""() => { window.__reading.voice_intakes[0].status = 'completed'; }""")
    app.fast_forward(3)
    assert note.count() == 0, "completion did not clear the retry control"
    if status == "audio_failed":
        assert app.page.get_by_text("My recognized words", exact=True).count() == 1
