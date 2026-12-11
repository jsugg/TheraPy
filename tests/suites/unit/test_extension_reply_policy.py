from therapy.dialogue.policy import build_system_prompt
from therapy.extensions import ReplyPolicyOverride


def test_explicit_standard_keeps_register_instructions():
    override = ReplyPolicyOverride(suppress_standard_coaching_register=True)
    baseline = build_system_prompt(style="standard")
    assert build_system_prompt(style="standard", style_user_set=True, override=override) == baseline
    assert build_system_prompt(style="standard", style_user_set=False, override=override) != baseline


def test_external_contact_clause_and_prompt_sections_are_request_scoped():
    baseline = build_system_prompt()
    override = ReplyPolicyOverride(
        external_contact_clause="follow the configured notification description.",
        extra_prompt_sections=("Use one clear example.",),
    )
    changed = build_system_prompt(override=override)
    assert "follow the configured notification description." in changed
    assert "Use one clear example." in changed
    assert "and never imply you can contact anyone." not in changed
    assert build_system_prompt() == baseline
