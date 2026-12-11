"""No new plain file I/O on the SQLite database or its sidecars under src/therapy.

POSIX locks belong to the process: closing any descriptor on the database file
drops every SQLite lock the process holds on it, and a plain copy misses committed
WAL frames. Such I/O belongs in another process or in SQLite itself.

The check is syntactic. A call is flagged when its path comes, through assignments
in the same function or module constants, from the database name, `database_path`,
`open_database_path` or a "-wal"/"-shm" suffix. Paths that arrive as parameters or
attributes are outside this guard. Of those, the behavioural child-process tests in
tests/suites/unit/test_sqlite_product_locks.py cover only the pre-migration backup.
The other parameter-derived sites are safe for these reasons:

- root_publication `capture_auxiliary`, `_copy_evidence_file`, `sync_tree`, `save_backup`, `digest`:
  only the dormant `DataOperations` calls them, and it has no production caller.
- backup_source `snapshot`: runs only in the nightly backup process, which holds no connection to the file when it reads the header.
- database `_flush_database`: fsyncs the unpublished upgrade staging file after its connections close.
- data export `read_bytes`: confined to audio/ and research/sources/, with `..` and symlinks rejected.
"""

import ast
from pathlib import Path

SEED_STRINGS = ("therapy-v2.db", "-wal", "-shm")
SEED_NAMES = {"DATABASE_NAME"}
SEED_CALLS = {"database_path", "open_database_path"}
RECEIVER_SINKS = {"open", "read_bytes", "read_text", "write_bytes", "write_text"}
SHUTIL_SINKS = {"copy", "copy2", "copyfile", "move"}

# "module:qualname" -> why that process holds no connection to the file.
ALLOWED: dict[str, str] = {}


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _seeded(node: ast.AST, tainted: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            if any(seed in child.value for seed in SEED_STRINGS):
                return True
        elif isinstance(child, ast.Name) and (child.id in tainted or child.id in SEED_NAMES):
            return True
        elif isinstance(child, ast.Attribute) and child.attr in SEED_NAMES:
            return True
        elif isinstance(child, ast.Call) and _name(child.func) in SEED_CALLS:
            return True
    return False


def _targets(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return list(node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return [node.target]
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        return [node.target]
    if isinstance(node, ast.withitem) and node.optional_vars is not None:
        return [node.optional_vars]
    return []


def _value(node: ast.AST) -> ast.AST | None:
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return node.value
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        return node.iter
    if isinstance(node, ast.withitem):
        return node.context_expr
    return None


def _scope_nodes(scope: ast.AST) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes


def _tainted(nodes: list[ast.AST], tainted: set[str]) -> set[str]:
    tainted = set(tainted)
    changed = True
    while changed:
        changed = False
        for node in nodes:
            value = _value(node)
            if value is None or not _seeded(value, tainted):
                continue
            for target in _targets(node):
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and name.id not in tainted:
                        tainted.add(name.id)
                        changed = True
    return tainted


def _flagged_calls(scope: ast.AST, module_names: set[str]) -> list[int]:
    nodes = _scope_nodes(scope)
    tainted = _tainted(nodes, module_names)
    lines: list[int] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            paths: list[ast.expr] = node.args[:1]
        elif isinstance(func, ast.Attribute) and _name(func.value) in {"os", "io"} and func.attr == "open":
            paths = node.args[:1]
        elif isinstance(func, ast.Attribute) and _name(func.value) == "shutil" and func.attr in SHUTIL_SINKS:
            paths = list(node.args)
        elif isinstance(func, ast.Attribute) and func.attr in RECEIVER_SINKS:
            paths = [func.value]
        else:
            continue
        if any(_seeded(path, tainted) for path in paths):
            lines.append(node.lineno)
    return lines


def _scopes(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    scopes: list[tuple[str, ast.AST]] = [("<module>", tree)]

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    scopes.append((name, child))
                visit(child, f"{name}.")

    visit(tree, "")
    return scopes


def test_no_new_plain_file_access_to_the_sqlite_database(repo_root: Path) -> None:
    source = repo_root / "src"
    found: dict[str, list[int]] = {}
    for path in sorted((source / "therapy").rglob("*.py")):
        module = ".".join(path.relative_to(source).with_suffix("").parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_names = _tainted(_scope_nodes(tree), set())
        for qualname, scope in _scopes(tree):
            lines = _flagged_calls(scope, module_names)
            if lines:
                found[f"{module}:{qualname}"] = lines
    new = {site: lines for site, lines in found.items() if site not in ALLOWED}
    stale = sorted(set(ALLOWED) - set(found))
    assert not new, f"plain file I/O on the SQLite database or its sidecars: {new}"
    assert not stale, f"allowlisted sites no longer found, remove them: {stale}"
