"""Every string the interface shows resolves to words, in every locale.

§8.15's last open item: a forgotten translation must ship as an English line,
never as the raw key. `t()` falls back `locale -> en -> key`, so the load-bearing
invariant is that English defines every key the markup names. Then the worst a
missing Spanish or Portuguese string can do is appear in English — and a
camelCase identifier like `turnNotHeard` never reaches a therapy screen.

This drives the real `i18n.js` over the shipped markup rather than a fixture:
switch the interface to each supported locale, let it re-apply to the document,
and read back what every translated node actually rendered. A key that resolved
to itself is defined in no locale at all — the one failure `t()` cannot paper
over, and the one the owner would read as gibberish where a sentence belongs.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# The interface locales `i18n.js` ships. The reply language is a separate axis
# (test_language_ui.py) and does not enter here.
_LOCALES = ["en", "es", "pt"]

# Switch locale, re-apply, and report every translated node that came back empty
# or unchanged from its key — across all four ways the markup names a string.
_COLLECT_OFFENDERS = """
(locale) => {
  window.I18n.setLocale(locale);
  const surfaces = [
    ["data-i18n", (el) => el.textContent],
    ["data-i18n-aria", (el) => el.getAttribute("aria-label")],
    ["data-i18n-title", (el) => el.getAttribute("title")],
    ["data-i18n-placeholder", (el) => el.getAttribute("placeholder")],
  ];
  const offenders = [];
  let inspected = 0;
  for (const [attr, read] of surfaces) {
    for (const el of document.querySelectorAll(`[${attr}]`)) {
      inspected += 1;
      const key = el.getAttribute(attr);
      const shown = (read(el) || "").trim();
      if (!shown || shown === key) offenders.push({ attr, key, shown });
    }
  }
  return { offenders, inspected };
}
"""

# The shipped markup names ~82 strings; a floor well below that catches a refactor
# that drops the attributes wholesale and leaves this test passing over nothing.
_MIN_TRANSLATED_NODES = 50


@pytest.mark.parametrize("locale", _LOCALES)
def test_no_interface_string_renders_as_its_raw_key(
    app: AppHarness,
    locale: str,
) -> None:
    """A key that resolved to itself is missing from every locale, English too.

    That is the only i18n failure the fallback cannot hide: `locale -> en -> key`
    ends at the identifier, and the owner reads `turnNotHeard` where a sentence
    belongs. Run per locale so a gap is attributed to the one that has it.
    """
    result = app.page.evaluate(_COLLECT_OFFENDERS, locale)
    app.screenshot(f"i18n-{locale}")

    assert result["inspected"] >= _MIN_TRANSLATED_NODES, (
        f"{locale}: only {result['inspected']} translated nodes seen — the scan "
        "found almost nothing to check and would pass over a stripped markup"
    )
    assert result["offenders"] == [], (
        f"{locale}: interface strings rendered as raw keys or blanks: "
        f"{result['offenders']!r}"
    )
