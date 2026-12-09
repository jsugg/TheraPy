from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/scripts/sw_precache_graph.py"


def run_graph(static_root: Path, *entries: str, check_sw: Path | None = None) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(SCRIPT), "--static-root", str(static_root)]
    for entry in entries:
        command.extend(("--entry", entry))
    if check_sw is not None:
        command.extend(("--check-sw", str(check_sw)))
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_reachable_modules_walks_static_import_and_reexport_edges(tmp_path: Path) -> None:
    (tmp_path / "entry.js").write_text(
        'import "./side.js";\nexport { value } from "./lib/value.js";\n',
        encoding="utf-8",
    )
    (tmp_path / "side.js").write_text('export * from "./lib/value.js";\n', encoding="utf-8")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/value.js").write_text("export const value = 1;\n", encoding="utf-8")

    result = run_graph(tmp_path, "entry.js")

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["entry.js", "side.js", "lib/value.js"]


def test_reachable_modules_handles_cycles(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text('import "./b.js";\n', encoding="utf-8")
    (tmp_path / "b.js").write_text('export { a } from "./a.js";\n', encoding="utf-8")

    result = run_graph(tmp_path, "a.js")

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["a.js", "b.js"]


def test_reachable_modules_rejects_missing_target(tmp_path: Path) -> None:
    (tmp_path / "entry.js").write_text('import "./missing.js";\n', encoding="utf-8")

    result = run_graph(tmp_path, "entry.js")

    assert result.returncode != 0
    assert "entry.js" in result.stderr
    assert "missing.js" in result.stderr


def test_current_service_worker_precaches_reachable_worker_imports() -> None:
    static_root = ROOT / "src/therapy/server/static"
    result = run_graph(
        static_root,
        "mic-capture-worker.js",
        "capture-v61/mic-capture-worker.js",
        check_sw=static_root / "sw.js",
    )

    assert result.returncode == 0, result.stderr


def test_current_service_worker_precache_urls_are_unique() -> None:
    service_worker = ROOT / "src/therapy/server/static/sw.js"
    source = service_worker.read_text(encoding="utf-8")
    shell = re.search(r"\bconst\s+SHELL\s*=\s*\[(.*?)\]\s*;", source, re.DOTALL)
    assert shell is not None
    urls = re.findall(r"[\"'](/[^\"']*)[\"']", shell.group(1))
    duplicates = sorted(url for url, count in Counter(urls).items() if count > 1)
    assert not duplicates, f"duplicate precache URLs in sw.js SHELL: {duplicates}"


def test_service_worker_guard_rejects_omitted_reachable_module(tmp_path: Path) -> None:
    (tmp_path / "entry.js").write_text('import "./dependency.js";\n', encoding="utf-8")
    (tmp_path / "dependency.js").write_text("export const value = 1;\n", encoding="utf-8")
    service_worker = tmp_path / "sw.js"
    service_worker.write_text('const SHELL = ["/entry.js"];\n', encoding="utf-8")

    result = run_graph(tmp_path, "entry.js", check_sw=service_worker)

    assert result.returncode != 0
    assert "dependency.js" in result.stderr


def test_module_graph_ignores_import_like_text_in_comments_and_literals(tmp_path: Path) -> None:
    (tmp_path / "entry.js").write_text(
        '''/*
import "./block-comment.js";
*/
// import "./line-comment.js";
const template = `
import "./template.js";
`;
const quoted = "continued\\
import \\\"./quoted.js\\\";";
import "./real.js";
''',
        encoding="utf-8",
    )
    (tmp_path / "real.js").write_text("export const real = true;\n", encoding="utf-8")

    result = run_graph(tmp_path, "entry.js")

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["entry.js", "real.js"]
