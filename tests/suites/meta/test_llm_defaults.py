import re
from pathlib import Path

from therapy import llm_defaults


def test_provider_defaults_have_one_source(repo_root: Path) -> None:
    source = repo_root / "src" / "therapy"
    scripts = repo_root / "scripts"
    exceptions = {
        source / "llm_defaults.py": "Defines the defaults.",
        scripts / "observability/gen_interaction_fixtures.py": (
            "Records the model IDs used in fixtures."
        ),
    }
    literals = (
        llm_defaults.ANTHROPIC_MODEL.encode(),
        llm_defaults.OPENROUTER_MODEL.encode(),
        llm_defaults.OLLAMA_MODEL.encode(),
        llm_defaults.OLLAMA_BASE_URL.encode(),
    )
    duplicates: list[str] = []
    script_paths = (
        path
        for directory in (scripts, repo_root / "tests" / "scripts")
        for path in directory.rglob("*")
        if path.suffix in {".py", ".sh"}
    )
    paths = sorted([*source.rglob("*"), *script_paths])
    for path in paths:
        if path in exceptions or "__pycache__" in path.parts:
            continue
        if not path.is_file():
            continue
        duplicates.extend(
            f"{path.relative_to(repo_root)}:{number}: {literal.decode()}"
            for number, line in enumerate(path.read_bytes().splitlines(), start=1)
            for literal in literals
            if literal in line
        )

    assert not duplicates, "\n".join(duplicates)


def test_ollama_install_instructions_match_the_default(repo_root: Path) -> None:
    model = llm_defaults.OLLAMA_MODEL
    command = re.compile(rf"\bollama pull {re.escape(model)}(?=[\s`]|$)")
    files = ("README.md", "docs/dev-quick-start.md", ".env.example")
    missing = [
        file for file in files if not command.search((repo_root / file).read_text())
    ]
    assert not missing, f'Missing "ollama pull {model}" in {missing}'

    modelfile = repo_root / "deploy/ollama/Modelfile.local-capped"
    from_lines = [
        line.split()
        for line in modelfile.read_text().splitlines()
        if line.split()[:1] == ["FROM"]
    ]
    assert from_lines == [["FROM", model]]
