import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scripts import check_docs


def test_check_reports_missing_relative_markdown_links(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text(
        "[existing](page.md) [missing](missing.md) [web](https://example.com)\n",
        encoding="utf-8",
    )
    (tmp_path / "page.md").touch()

    problems = check_docs.check_markdown_links(tmp_path)

    assert problems == ["guide.md:1: link `missing.md` does not exist"]


def test_check_markdown_links_resolves_from_nested_document(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "page.md").touch()
    (nested / "guide.md").write_text("# Intro\n\n[up](../page.md) [section](#intro)\n", encoding="utf-8")

    assert check_docs.check_markdown_links(tmp_path) == []


def test_check_markdown_links_keeps_source_line_numbers_after_code_blocks(
    tmp_path: Path,
) -> None:
    (tmp_path / "guide.md").write_text(
        "```md\n[example](missing-in-example.md)\n```\n[missing](missing.md)\n",
        encoding="utf-8",
    )

    assert check_docs.check_markdown_links(tmp_path) == [
        "guide.md:4: link `missing.md` does not exist"
    ]


def test_tracked_docs_check_does_not_require_campaign_revision_log(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("See `src/example.py:1`.\n", encoding="utf-8")

    problems = check_docs.check(tmp_path, stale_days=30, check_revisions=False)

    assert problems == ["guide.md:1: `src/example.py` -- no such file"]


@pytest.fixture
def docs_repo(tmp_path: Path) -> Path:
    tmp_path = tmp_path / "checkout"
    script = tmp_path / "tests/scripts/check_docs.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(check_docs.__file__, script)
    shutil.copyfile(check_docs.REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "docs").mkdir()
    if shutil.which("git") is None:
        pytest.skip("requires git CLI")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def _track_doc(repo: Path, name: str, text: str) -> None:
    path = repo / "docs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", str(path)], cwd=repo, check=True)


def _run_cli(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(repo / "tests/scripts/check_docs.py"), *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("name", "text", "diagnostic"),
    [
        (
            "SPEC.md",
            "[framework-spike.md][r134-field]\n\n[r134-field]: r134-missing.md\n",
            "SPEC.md:1: link `r134-missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "`tests/scripts/check_docs.py:999999`\n",
            "nested/guide.md:1:",
        ),
        ("audit.md", "`pyproject.toml:999999`\n", "audit.md:1:"),
        (
            "guide.md",
            "`tests/not-real/check_docs.py:1`\n",
            "guide.md:1: `tests/not-real/check_docs.py` -- no such file",
        ),
        ("guide.md", "`tests/scripts/check_docs.py:0`\n", "guide.md:1:"),
        ("guide.md", "`tests/scripts/check_docs.py:-1`\n", "guide.md:1:"),
        ("guide.md", "`tests/scripts/check_docs.py:1--1`\n", "guide.md:1:"),
        ("nested/VERIFICATION.md", "`pyproject.toml:999999`\n", "nested/VERIFICATION.md:1:"),
        (
            "nested/voice-messaging-spec-revision-log.md",
            "`pyproject.toml:999999`\n",
            "nested/voice-messaging-spec-revision-log.md:1:",
        ),
        ("guide.md", "`tests/scripts/check_docs.py:999999-1`\n", "guide.md:1:"),
        ("guide.md", "`tests/scripts/check_docs.py:2-1`\n", "guide.md:1:"),
        ("guide.md", "`tests/scripts/check_docs.py:1-999999`\n", "guide.md:1:"),
        (
            "nested/guide.md",
            "[field][id]\n\n[id]:\n  missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "[field][id]\n\n[id]: </pyproject.toml extra>\n",
            "nested/guide.md:1: link `/pyproject.toml extra` does not exist",
        ),
        (
            "nested/guide.md",
            "[field](</pyproject.toml extra>)\n",
            "nested/guide.md:1: link `/pyproject.toml extra` does not exist",
        ),
        (
            "nested/guide.md",
            "See [field][id]: details.\n\n[id]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [id][]: details.\n\n[id]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [id]: details.\n\n[id]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "[field\nname][id]\n\n[id]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "[field\nname](missing.md)\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Values in [0, 10) are valid.\n\nSee [guide][id].\n\n[id]: missing.md\n",
            "nested/guide.md:3: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Range [0, 10).\n\nSee [id].\n\n[id]: missing.md\n",
            "nested/guide.md:3: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Use [WIP marker.\n\nSee [field\nname][id].\n\n[id]: missing.md\n",
            "nested/guide.md:3: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "[note]:\nSee [broken](missing.md).\n",
            "nested/guide.md:2: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "[note]:\nSee [guide][id].\n\n[id]: missing.md\n",
            "nested/guide.md:2: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            'See [guide][id].\n\n[id]: missing.md "a \\"b\\""\n',
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [guide][id].\n\n[id]: missing.md (a \\(b\\))\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            'See [guide][id].\n\n[id]: missing.md "first\nsecond"\n',
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Range [0, 10)\nsee [id].\n\n[id]: missing.md\n",
            "nested/guide.md:2: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Use [WIP\n# Heading\nSee [id].\n\n[id]: missing.md\n",
            "nested/guide.md:3: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "Range [0, 10)\nsee [guide][id].\n\n[id]: missing.md\n",
            "nested/guide.md:2: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [foo\\\nbar].\n\n[foo\\ bar]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [foo\\\nbar][].\n\n[foo\\ bar]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [x][foo\\\nbar].\n\n[foo\\ bar]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            "See [foo\\\nbar][id].\n\n[id]: missing.md\n",
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
        (
            "nested/guide.md",
            'See [g][id].\n\n[id]: missing.md "a \\\nb"\n',
            "nested/guide.md:1: link `missing.md` does not exist",
        ),
    ],
    ids=[
        "reference-link", "nested-citation", "toml", "qualified-path", "zero",
        "negative-start", "negative-end", "tracked-verification", "tracked-revision-log",
        "reversed-past-eof", "reversed", "end-past-eof",
        "next-line-reference-definition", "angle-bracket-space-reference-definition",
        "angle-bracket-space-inline-link", "full-reference-trailing-colon",
        "collapsed-reference-trailing-colon", "shortcut-reference-trailing-colon",
        "wrapped-reference-label-line", "wrapped-inline-label-line",
        "stray-bracket-before-full-reference", "stray-bracket-before-shortcut-reference",
        "stray-bracket-before-wrapped-reference", "empty-def-header-before-inline-link",
        "empty-def-header-before-reference-link",
        "escaped-quote-title-definition", "escaped-paren-title-definition",
        "wrapped-title-definition", "stray-bracket-same-paragraph-shortcut",
        "stray-bracket-before-heading-shortcut", "stray-bracket-same-paragraph-full-line",
        "backslash-eol-shortcut-reference", "backslash-eol-collapsed-reference",
        "backslash-eol-full-label-reference", "backslash-eol-full-text-line",
        "backslash-eol-quoted-title-definition",
    ],
)
def test_cli_rejects_invalid_tracked_document(
    docs_repo: Path, name: str, text: str, diagnostic: str,
) -> None:
    _track_doc(docs_repo, name, text)

    result = _run_cli(docs_repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert diagnostic in result.stdout


@pytest.mark.parametrize(
    "text",
    [
        "[framework-spike.md][field]\n\n[field]: /pyproject.toml\n",
        "[field][]\n\n[field]: ../../pyproject.toml\n",
        "[FIELD]\n\n[field]: ../../pyproject.toml\n",
        "[web][field]\n\n[field]: https://example.com\n",
        "`tests/scripts/check_docs.py:1`\n",
        "`check_docs.py:1-2`\n",
        "`pyproject.toml:67`\n",
        "`pyproject.toml:1-1`\n",
        "```md\n[missing][field]\n[field]: missing.md\n```\n",
        "`[missing][field]`\n\n[field]: missing.md\n",
        "[unused]: missing.md\n",
        "[field][id]\n\n[id]:\n  /pyproject.toml\n",
        "[field][id]\n\n[id]: </pyproject.toml>\n",
        "[field](</pyproject.toml>)\n",
        "See [field][id]: details.\n\n[id]: /pyproject.toml\n",
        "See [id][]: details.\n\n[id]: /pyproject.toml\n",
        "See [id]: details.\n\n[id]: /pyproject.toml\n",
        "[field\nname][id]\n\n[id]: /pyproject.toml\n",
        "[field\nname](/pyproject.toml)\n",
        "[unused]:\n  missing.md\n",
        "Values in [0, 10) are valid.\n\nSee [guide][id].\n\n[id]: /pyproject.toml\n",
        "Range [0, 10).\n\nSee [id].\n\n[id]: /pyproject.toml\n",
        "Use [WIP marker.\n\nSee [field\nname][id].\n\n[id]: /pyproject.toml\n",
        "[note]:\nSee [ok](/pyproject.toml).\n",
        "[note]:\nSee [guide][id].\n\n[id]: /pyproject.toml\n",
        'See [guide][id].\n\n[id]: /pyproject.toml "a \\"b\\""\n',
        "See [guide][id].\n\n[id]: /pyproject.toml (a \\(b\\))\n",
        'See [guide][id].\n\n[id]: /pyproject.toml "first\nsecond"\n',
        "Range [0, 10)\nsee [id].\n\n[id]: /pyproject.toml\n",
        "Use [WIP\n# Heading\nSee [id].\n\n[id]: /pyproject.toml\n",
        "Range [0, 10)\nsee [guide][id].\n\n[id]: /pyproject.toml\n",
        "See [foo\\\nbar].\n\n[foo\\ bar]: /pyproject.toml\n",
        "See [foo\\\nbar][].\n\n[foo\\ bar]: /pyproject.toml\n",
        "See [x][foo\\\nbar].\n\n[foo\\ bar]: /pyproject.toml\n",
        "See [foo\\\nbar][id].\n\n[id]: /pyproject.toml\n",
        'See [g][id].\n\n[id]: /pyproject.toml "a \\\nb"\n',
    ],
)
def test_cli_accepts_valid_tracked_document(docs_repo: Path, text: str) -> None:
    _track_doc(docs_repo, "nested/guide.md", text)

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "text",
    [
        "[field][id]\n\n[id]: </docs/with space.md>\n",
        "[field][id]\n\n[id]:\n  </docs/with space.md>\n",
        "[field](</docs/with space.md>)\n",
    ],
    ids=["ref-angle-space", "next-line-ref-angle-space", "inline-angle-space"],
)
def test_cli_accepts_valid_angle_bracket_destination_with_spaces(
    docs_repo: Path, text: str,
) -> None:
    _track_doc(docs_repo, "with space.md", "Target.\n")
    _track_doc(docs_repo, "nested/guide.md", text)

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr


def test_cli_checks_citation_at_eof(docs_repo: Path) -> None:
    length = len((docs_repo / "pyproject.toml").read_text(encoding="utf-8").splitlines())
    _track_doc(docs_repo, "guide.md", f"`pyproject.toml:{length}-{length}`\n")

    assert _run_cli(docs_repo).returncode == 0


def test_cli_ignores_untracked_markdown(docs_repo: Path) -> None:
    _track_doc(docs_repo, "guide.md", "Valid.\n")
    (docs_repo / "docs/scratch.md").write_text(
        "`tests/scripts/check_docs.py:999999` [broken](missing.md)\n", encoding="utf-8",
    )

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "link", ["[missing](missing.md)", "[missing][field]\n\n[field]: missing.md"],
)
def test_cli_keeps_line_numbers_after_multiline_code(docs_repo: Path, link: str) -> None:
    _track_doc(docs_repo, "SPEC.md", f"`first\nsecond`\n{link}\n")

    result = _run_cli(docs_repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "SPEC.md:3: link `missing.md` does not exist" in result.stdout


def test_cli_reports_only_checked_directories_with_explicit_docs(docs_repo: Path) -> None:
    _track_doc(docs_repo, "SPEC.md", "[broken](missing.md)\n")
    campaign = docs_repo / "campaign"
    campaign.mkdir()
    (campaign / check_docs.REVLOG).write_text("| r1 | Valid revision |\n", encoding="utf-8")
    (campaign / "guide.md").write_text("Valid r1.\n", encoding="utf-8")

    assert _run_cli(docs_repo).returncode == 1
    result = _run_cli(docs_repo, "--docs", str(campaign))

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"check_docs: clean ({campaign})" in result.stdout
    assert "tracked docs" not in result.stdout


def test_ci_runs_checker_on_checkout() -> None:
    workflow = (check_docs.REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert re.search(r"^\s+run: uv run --locked python tests/scripts/check_docs\.py$", workflow, re.M)


@pytest.mark.parametrize(
    ("text", "diagnostic"),
    [
        ("[x](../../outside.py)", "link `../../outside.py` does not exist"),
        ("`../outside.py:1`", "`../outside.py` -- no such file"),
        ("[x](../alias.py)", "link `../alias.py` does not exist"),
        ("`alias.py:1`", "`alias.py` -- no such file"),
        ("[x](../external/)", "link `../external/` does not exist"),
        ("[x](../scratch.py)", "link `../scratch.py` does not exist"),
        ("`scratch.py:1`", "`scratch.py` -- no such file"),
        ("[x](../src/)", "link `../src/` does not exist"),
        ("[x](../untracked-alias.toml)", "link `../untracked-alias.toml` does not exist"),
        ("[x](../untracked-dir/check_docs.py)", "link `../untracked-dir/check_docs.py` does not exist"),
        ("[x](../alias-dir/scratch.py)", "link `../alias-dir/scratch.py` does not exist"),
    ],
    ids=[
        "outside-link", "outside-citation", "symlink-link", "symlink-citation",
        "symlink-directory", "untracked-link", "untracked-citation",
        "untracked-directory", "untracked-file-alias", "untracked-directory-alias",
        "tracked-alias-to-untracked-file",
    ],
)
def test_cli_rejects_targets_missing_from_checkout(
    docs_repo: Path, text: str, diagnostic: str,
) -> None:
    outside = docs_repo.parent / "outside.py"
    outside.write_text("test\n", encoding="utf-8")
    (docs_repo / "alias.py").symlink_to(outside)
    (docs_repo / "external").symlink_to(docs_repo.parent, target_is_directory=True)
    (docs_repo / "untracked-alias.toml").symlink_to("pyproject.toml")
    (docs_repo / "untracked-dir").symlink_to("tests/scripts", target_is_directory=True)
    (docs_repo / "alias-dir").symlink_to("src", target_is_directory=True)
    subprocess.run(["git", "add", "alias.py", "external", "alias-dir"], cwd=docs_repo, check=True)
    (docs_repo / "scratch.py").write_text("test\n", encoding="utf-8")
    (docs_repo / "src").mkdir()
    (docs_repo / "src/scratch.py").write_text("test\n", encoding="utf-8")
    _track_doc(docs_repo, "guide.md", text + "\n")

    result = _run_cli(docs_repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"guide.md:1: {diagnostic}" in result.stdout


def test_cli_resolves_basename_among_tracked_files(docs_repo: Path) -> None:
    (docs_repo / "src").mkdir()
    (docs_repo / "src/check_docs.py").touch()
    (docs_repo / "check_docs.py").touch()
    _track_doc(docs_repo, "guide.md", "`check_docs.py:1` and [scripts](../tests/scripts/)\n")

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("text", "files", "diagnostic"),
    [
        ("[guide [v2]](missing.md)", [], "link `missing.md` does not exist"),
        ("[page](release(v2).md)", ["release(v2).md"], None),
        ("[page](release(v3).md)", ["release(v3"], "link `release(v3).md` does not exist"),
        ("    [example](missing.md)\n", [], None),
        ("~~~md\n[example](missing.md)\n", [], None),
    ],
    ids=["nested-label", "parenthesized-file", "truncated-lookalike", "indented-code", "open-fence"],
)
def test_cli_tokenizes_inline_markdown_links(
    docs_repo: Path, text: str, files: list[str], diagnostic: str | None,
) -> None:
    for name in files:
        _track_doc(docs_repo, name, "Target.\n")
    _track_doc(docs_repo, "guide.md", "Intro.\n\n" + text + "\n")

    result = _run_cli(docs_repo)

    assert result.returncode == (1 if diagnostic else 0), result.stdout + result.stderr
    if diagnostic:
        assert f"guide.md:3: {diagnostic}" in result.stdout


@pytest.mark.parametrize(
    ("target", "diagnostic"),
    [
        ("#does-not-exist", "anchor does not exist"),
        ("target.md#does-not-exist", "anchor does not exist"),
        ("target.md#in-code", "anchor does not exist"),
        ("../src/sample.py#L1-L999", "outside valid line bounds"),
        ("../src/sample.py#L3", "outside valid line bounds"),
        ("../src/sample.py#L2-L1", "outside valid line bounds"),
        ("../src/sample.py#L0", "outside valid line bounds"),
    ],
)
def test_cli_reports_invalid_local_fragments(docs_repo: Path, target: str, diagnostic: str) -> None:
    (docs_repo / "src").mkdir()
    (docs_repo / "src/sample.py").write_text("first\nsecond\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/sample.py"], cwd=docs_repo, check=True)
    _track_doc(docs_repo, "target.md", "# Existing\n\n    <a id=\"in-code\"></a>\n")
    _track_doc(docs_repo, "guide.md", f"# Intro\n\n[x]({target})\n")

    result = _run_cli(docs_repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"guide.md:3: link \x60{target}\x60" in result.stdout
    assert diagnostic in result.stdout


def test_cli_accepts_github_heading_slugs_explicit_anchors_and_source_lines(docs_repo: Path) -> None:
    (docs_repo / "src").mkdir()
    (docs_repo / "src/sample.py").write_text("first\nsecond\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/sample.py"], cwd=docs_repo, check=True)
    _track_doc(
        docs_repo, "target.md",
        "# Déjà **Vu**!\n\n# Déjà Vu!\n\nA [linked](#legacy) Heading\n===\n\n"
        '<a name="legacy"></a>\n\n<span id="Explicit"></span>\n\n<a id="L999"></a>\n',
    )
    _track_doc(
        docs_repo, "guide.md",
        "# Intro\n\n"
        "[same](#intro) [Unicode](target.md#d%C3%A9j%C3%A0-vu) "
        "[duplicate](target.md#déjà-vu-1) [Setext](target.md#a-linked-heading) "
        "[name](target.md#legacy) [id](target.md#Explicit) [numeric ID](target.md#L999) "
        "[line](../src/sample.py#L2) [range](../src/sample.py#L1-L2)\n",
    )

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("heading", "fragment", "exit_code"),
    [
        ("Voice mode", "voice-mode", 0),
        ("Voice mode", "voicemode", 1),
        ("Voice\u00a0mode", "voicemode", 0),
        ("Voice\u00a0mode", "voice-mode", 1),
        ("Voice&nbsp;mode", "voicemode", 0),
        ("Voice&nbsp;mode", "voice-mode", 1),
        ("a \u00a0 b", "a--b", 0),
        ("a \u00a0 b", "a---b", 1),
        ("a &nbsp; b", "a--b", 0),
        ("a &nbsp; b", "a---b", 1),
    ],
)
def test_cli_heading_slug_spaces(
    docs_repo: Path, heading: str, fragment: str, exit_code: int,
) -> None:
    _track_doc(docs_repo, "guide.md", f"## {heading}\n\n[Jump](#{fragment})\n")

    result = _run_cli(docs_repo)

    assert result.returncode == exit_code, result.stdout + result.stderr
    if exit_code:
        assert f"guide.md:3: link `#{fragment}` anchor does not exist" in result.stdout


@pytest.mark.parametrize(
    ("html", "line"),
    [
        ('<a href="missing.md">Guide</a>', 3),
        ('See <a href="missing.md">Guide</a>.', 3),
        ('<div>\n<img src="missing.md" alt="Guide">\n</div>', 4),
        ('This is on the first line.\n<img\n src="missing.md" alt="Guide">', 4),
    ],
    ids=["block-link", "inline-link", "block-image", "inline-image"],
)
def test_cli_reports_broken_html_destinations(docs_repo: Path, html: str, line: int) -> None:
    _track_doc(docs_repo, "guide.md", f"Intro.\n\n{html}\n")

    result = _run_cli(docs_repo)

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"guide.md:{line}: link `missing.md` does not exist" in result.stdout


def test_cli_accepts_valid_html_destinations(docs_repo: Path) -> None:
    _track_doc(docs_repo, "target.md", "# Voice mode\n")
    _track_doc(
        docs_repo, "guide.md",
        '<div>\n<a href="target.md#voice-mode">Guide</a>\n</div>\n\n'
        'See <img src="https://example.com/logo.png" alt="Logo">.\n\n'
        '<!-- <a href="missing.md">Comment</a> -->\n\n'
        "```html\n"
        '<a href="missing.md">Example</a>\n'
        "```\n",
    )

    result = _run_cli(docs_repo)

    assert result.returncode == 0, result.stdout + result.stderr
