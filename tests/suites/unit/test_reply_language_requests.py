import pytest

from therapy.dialogue.policy import build_system_prompt, language_switch_note


@pytest.mark.parametrize(
    ("language", "turn"),
    [("en", "next message"), ("es", "próximo mensaje"), ("pt", "próxima mensagem")],
)
def test_switch_instruction_is_scoped_to_one_turn(language: str, turn: str) -> None:
    assert turn in language_switch_note(language)


def test_prompt_prioritizes_the_current_reply_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_CRISIS_CONTACTS", '[{"label":"Crisis","value":"123"}]')

    assert "Follow the reply-language instruction for the current turn" in (
        build_system_prompt()
    )
