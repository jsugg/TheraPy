"""Executable dependency boundaries for framework and domain isolation."""

import ast
import subprocess
import sys
from pathlib import Path

PIPECAT_ROOT = Path("src/therapy/integrations/pipecat")
DOMAIN_PACKAGES = {"dialogue", "knowledge", "memory", "perception", "session", "speech"}

OBSERVABILITY_ROOT = Path("src/therapy/observability")

# Vendor stacks that domain modules must never import: web framework,
# realtime framework, telemetry SDK, and every observability backend SDK.
FRAMEWORK_PREFIXES = ("fastapi", "starlette", "pipecat", "opentelemetry")
BACKEND_SDK_PREFIXES = (
    "phoenix",
    "arize",
    "mlflow",
    "langfuse",
    "langsmith",
    "grafana",
)


def _module_matches(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def _imports(path: Path) -> list[tuple[int, str]]:
    """Return direct imported module names with their source lines."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append((node.lineno, node.module))
    return imports


def test_pipecat_imports_are_confined_to_integration_package(repo_root: Path) -> None:
    violations: list[str] = []
    source_root = repo_root / "src" / "therapy"
    allowed_root = repo_root / PIPECAT_ROOT
    for path in sorted(source_root.rglob("*.py")):
        for line, module in _imports(path):
            if (
                module == "pipecat" or module.startswith("pipecat.")
            ) and not path.is_relative_to(allowed_root):
                violations.append(
                    f"{path.relative_to(repo_root)}:{line} imports {module}"
                )

    assert not violations, "Pipecat boundary violations:\n" + "\n".join(violations)


def test_domain_packages_do_not_import_infrastructure(repo_root: Path) -> None:
    violations: list[str] = []
    domain_roots = [repo_root / "src" / "therapy" / name for name in DOMAIN_PACKAGES]
    for domain_root in domain_roots:
        if not domain_root.exists():
            continue
        for path in sorted(domain_root.rglob("*.py")):
            for line, module in _imports(path):
                if module == "therapy.integrations" or module.startswith(
                    "therapy.integrations."
                ):
                    violations.append(
                        f"{path.relative_to(repo_root)}:{line} imports {module}"
                    )

    assert not violations, "Domain-to-infrastructure violations:\n" + "\n".join(
        violations
    )


def test_domain_packages_do_not_import_frameworks_or_backends(
    repo_root: Path,
) -> None:
    """Domain modules stay free of FastAPI/Pipecat/OTel/backend SDKs."""
    violations: list[str] = []
    forbidden = FRAMEWORK_PREFIXES + BACKEND_SDK_PREFIXES
    domain_roots = [repo_root / "src" / "therapy" / name for name in DOMAIN_PACKAGES]
    for domain_root in domain_roots:
        if not domain_root.exists():
            continue
        for path in sorted(domain_root.rglob("*.py")):
            for line, module in _imports(path):
                if _module_matches(module, forbidden):
                    violations.append(
                        f"{path.relative_to(repo_root)}:{line} imports {module}"
                    )

    assert not violations, "Domain framework/backend violations:\n" + "\n".join(
        violations
    )


def test_observability_vendor_imports_are_confined(repo_root: Path) -> None:
    """The dependency rule.

    - `observability.model` / `observability.context` / the package public API
      stay framework-free (no third-party vendor imports at all).
    - Only `observability.telemetry` may import the OTel SDK/exporters.
    - Only `observability.exporters` (and adapters below it) may import a
      selected backend SDK.
    - Pipecat types never appear inside `therapy/observability/`.
    """
    obs_root = repo_root / OBSERVABILITY_ROOT
    if not obs_root.exists():
        return
    violations: list[str] = []
    for path in sorted(obs_root.rglob("*.py")):
        rel = path.relative_to(obs_root).as_posix()
        for line, module in _imports(path):
            where = f"{path.relative_to(repo_root)}:{line} imports {module}"
            if _module_matches(module, ("pipecat", "fastapi", "starlette")):
                violations.append(where)
            elif _module_matches(module, ("opentelemetry",)) and rel != "telemetry.py":
                violations.append(where)
            elif _module_matches(module, BACKEND_SDK_PREFIXES) and not rel.startswith(
                "exporters"
            ):
                violations.append(where)

    assert not violations, "Observability vendor-import violations:\n" + "\n".join(
        violations
    )


def test_product_modules_do_not_import_backend_sdks(repo_root: Path) -> None:
    """No product/domain module imports a selected backend SDK."""
    violations: list[str] = []
    source_root = repo_root / "src" / "therapy"
    exporters_root = repo_root / OBSERVABILITY_ROOT
    for path in sorted(source_root.rglob("*.py")):
        if path.is_relative_to(exporters_root) and path.relative_to(
            exporters_root
        ).as_posix().startswith("exporters"):
            continue
        for line, module in _imports(path):
            if _module_matches(module, BACKEND_SDK_PREFIXES):
                violations.append(
                    f"{path.relative_to(repo_root)}:{line} imports {module}"
                )

    assert not violations, "Backend SDK import violations:\n" + "\n".join(violations)


def test_ser_package_does_not_import_therapy(repo_root: Path) -> None:
    """`therapy` may depend on `ser`; `ser` must never depend back."""
    ser_root = repo_root / "src" / "ser"
    if not ser_root.exists():
        return
    violations: list[str] = []
    for path in sorted(ser_root.rglob("*.py")):
        for line, module in _imports(path):
            if module == "therapy" or module.startswith("therapy."):
                violations.append(
                    f"{path.relative_to(repo_root)}:{line} imports {module}"
                )

    assert not violations, "ser->therapy violations:\n" + "\n".join(violations)


def test_pipecat_observability_adapter_is_the_only_pipecat_telemetry_seam(
    repo_root: Path,
) -> None:
    """Only `integrations/pipecat/observability.py` converts Pipecat
    telemetry types; no other module may import both pipecat and
    therapy.observability internals beyond the public model/context API."""
    allowed_public = {
        "therapy.observability",
        "therapy.observability.model",
        "therapy.observability.context",
        # framework-free fixed-event emission; Pipecat TYPE conversion still
        # belongs to observability.py alone.
        "therapy.observability.logging",
        "therapy.observability.capture",
        "therapy.observability.interactions",
        # owned span/link helpers (lazy OTel; no Pipecat types cross here)
        "therapy.observability.telemetry",
        # framework-free seam-scoped loop-stall gate (heartbeat fd + select
        # thread); the runner that owns the launch seam emits `event_loop.stalled`
        # here, same fixed-event class as logging. No Pipecat types cross.
        "therapy.observability.stalls",
        # framework-free per-thread CPU and GC accounting reported on model
        # builds; no Pipecat types cross.
        "therapy.observability.gc_pauses",
        "therapy.observability.thread_cpu",
    }
    violations: list[str] = []
    pipecat_root = repo_root / PIPECAT_ROOT
    if not pipecat_root.exists():
        return
    for path in sorted(pipecat_root.rglob("*.py")):
        if path.name == "observability.py":
            continue
        for line, module in _imports(path):
            if (
                module.startswith("therapy.observability")
                and module not in allowed_public
            ):
                violations.append(
                    f"{path.relative_to(repo_root)}:{line} imports {module}"
                )

    assert not violations, "Pipecat telemetry seam violations:\n" + "\n".join(
        violations
    )


def _imports_inside_coroutines(path: Path) -> list[tuple[int, str]]:
    """Imports written directly in an `async def`, nested `def`s excluded.

    The exclusion is the whole point. An import in a plain function is fine
    wherever that function ends up being called from, because the way this
    code hands expensive work off the loop is to put it in a sync function and
    give it to a thread — so a nested `def` is the shape we *want* to find.
    """
    found: list[tuple[int, str]] = []

    def walk(node: ast.AST, *, on_the_loop: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef):
                walk(child, on_the_loop=False)
                continue
            if isinstance(child, ast.AsyncFunctionDef):
                walk(child, on_the_loop=True)
                continue
            if on_the_loop and isinstance(child, ast.Import):
                found.extend((child.lineno, alias.name) for alias in child.names)
            elif on_the_loop and isinstance(child, ast.ImportFrom):
                if child.module is not None:
                    found.append((child.lineno, child.module))
            walk(child, on_the_loop=on_the_loop)

    walk(
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path)),
        on_the_loop=False,
    )
    return found


def test_the_server_never_imports_the_voice_stack_on_the_event_loop(
    repo_root: Path,
) -> None:
    """The point: no coroutine pulls in the voice tree while a peer is waiting.

    Importing the pipecat tree is two and a quarter seconds of solid CPU, and
    the server's imports of it are lazy by design — it has to stay importable
    without pipecat installed. Lazy is not the same as cheap, and a lazy import
    written inside an `async def` spends those seconds on the event loop.
    aiortc negotiates ICE on that loop, so the owner's first connection of the
    day simply failed and told them to check their network.

    Pinned as a rule rather than as a measurement because the cost is not
    reproducible in a warm interpreter: `sys.modules` already holds the tree by
    the time any in-process test looks, so the bug is invisible to exactly the
    tests most likely to be written for it. The shape is not invisible. Every
    future warm-up helper gets this for free, which is where the fix belongs —
    the same import written into the next one is the same lost morning.
    """
    server_root = repo_root / "src" / "therapy" / "server"
    violations: list[str] = []
    for path in sorted(server_root.rglob("*.py")):
        for line, module in _imports_inside_coroutines(path):
            if _module_matches(module, ("therapy.integrations", "pipecat")):
                violations.append(
                    f"{path.relative_to(repo_root)}:{line} imports {module}"
                )

    assert not violations, (
        "The voice stack is imported on the event loop; move the import into "
        "the sync function the thread runs:\n" + "\n".join(violations)
    )


def test_the_server_warms_no_voice_stack_of_its_own(
    repo_root: Path,
) -> None:
    """G12: conversations run in the workers, whose warm steps pay for the import.

    What this guarded moved there: `_WARMUP`, each step in a thread of its own.
    """
    path = repo_root / "src" / "therapy" / "server" / "app.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    warmed_in_a_thread = [
        ast.unparse(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "asyncio.to_thread"
        and node.args
    ]
    imported_in_those = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        and function.name in warmed_in_a_thread
        and any(
            _module_matches(module, ("therapy.integrations", "pipecat"))
            for node in ast.walk(function)
            if isinstance(node, ast.ImportFrom) and node.module is not None
            for module in (node.module,)
        )
    }

    assert not imported_in_those, (
        "main hosts no conversation, and is warming the voice stack anyway"
    )


def test_importing_fastapi_server_does_not_import_pipecat() -> None:
    script = """
import sys
import therapy.server.app
loaded = sorted(name for name in sys.modules if name == 'pipecat' or name.startswith('pipecat.'))
assert not loaded, loaded
"""

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )


def test_waking_the_reply_model_loads_no_voice_stack() -> None:
    """G12: main stops importing pipecat, and the replies must not go cold for it.

    Mutation: wake through `pipeline` again -> pipecat is back in main -> RED.
    """
    script = """
import os, sys
os.environ.pop('THERAPY_TEST_MODE', None)
os.environ['THERAPY_LLM'] = 'anthropic'
from therapy.server import app
app._warm_the_replies()
loaded = sorted(name for name in sys.modules if name == 'pipecat' or name.startswith('pipecat.'))
assert not loaded, loaded
"""

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )


def test_raw_audio_can_only_reach_local_stt_or_owner_storage(repo_root: Path) -> None:
    """Cloud LLM adapters never receive raw-audio objects or byte buffers."""
    path = repo_root / PIPECAT_ROOT / "pipeline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    direct_allowlist = {
        "_persisted",
        "len",
        "model.transcribe",
        "np.frombuffer",
        "store.add_turn",
        # The atomic insert-or-resolve twin of `store.add_turn`, and the same
        # destination: the local session store, reached on the write path that
        # survives a client reposting a turn through a network flap.
        "store.add_turn_once",
        # The assembler's critical section sends audio only to the same
        # owner-storage callbacks that are checked again inside the helper.
        "self._persist_and_confirm",
        # AssistantVoiceArchiver buffers the reply's TTS audio in-process and
        # hands it to owner storage — the same destination as store.add_turn,
        # never a cloud adapter.
        "self._buffer.append",
        # Its per-synthesis twin: `_SynthesisBuffer.chunks` drains only to
        # `self._persist`, the same owner-storage destination.
        "context.chunks.append",
        "store.set_turn_audio",
        # UserTurnBuffer holds the turn's fragments in-process so the assembler
        # can show and store one whole message; DrainedTurn is the in-process
        # value it drains into. Neither leaves the process.
        "self._turn_buffer.add_audio",
        "self._audio.append",
        "DrainedTurn",
        # Every recognition pass uses this same local model or inference client.
        "self._decode_audio",
        "_transcribe_utterance",
    }
    # The `_persist*` callbacks write to owner storage (→ add_turn/set_turn_audio),
    # the write-side twins of `self._recorder`. Decode only offloads local Whisper.
    threaded_allowlist = {
        "_transcribe_utterance",
        "self._recorder",
        "self._persist",
        "self._persist_client_turn",
    }
    violations: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        values = [*node.args, *(keyword.value for keyword in node.keywords)]
        carries_audio = any(
            isinstance(candidate, ast.Name)
            and candidate.id in {"audio", "audio_float"}
            or isinstance(candidate, ast.Attribute)
            and candidate.attr == "audio"
            for value in values
            for candidate in ast.walk(value)
        )
        if not carries_audio:
            continue
        callee = ast.unparse(node.func)
        if callee in direct_allowlist:
            continue
        if (
            callee == "run_in_thread"
            and len(node.args) >= 2
            and ast.unparse(node.args[1]) in threaded_allowlist
        ):
            continue
        violations.append(f"{path.relative_to(repo_root)}:{node.lineno} {callee}")

    assert not violations, "Raw audio crossed an unowned boundary:\n" + "\n".join(
        violations
    )


def test_no_module_imports_from_a_conftest(repo_root: Path) -> None:
    """pytest loads a conftest once, as a plugin; importing from it makes a
    second module object, and names patched on the copy do nothing to the one
    pytest runs. Absolute, dotted and relative forms all break that way."""
    tests_root = repo_root / "tests"
    violations: list[str] = []
    for path in sorted(tests_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [
                    f"import {alias.name}"
                    for alias in node.names
                    if alias.name.split(".")[-1] == "conftest"
                ]
            elif isinstance(node, ast.ImportFrom):
                names = [
                    "from " + ("." * node.level) + (node.module or "")
                    + f" import {alias.name}"
                    for alias in node.names
                    if (node.module or "").split(".")[-1] == "conftest"
                    or alias.name == "conftest"
                ]
            else:
                continue
            for name in names:
                violations.append(f"{path.relative_to(repo_root)}:{node.lineno} {name}")

    assert not violations, "conftest imports make a second module identity:\n" + "\n".join(
        violations
    )


def test_pipecat_does_not_import_the_server(repo_root: Path) -> None:
    violations = [
        f"{path.relative_to(repo_root)}:{line} imports {module}"
        for path in sorted((repo_root / PIPECAT_ROOT).rglob("*.py"))
        for line, module in _imports(path)
        if _module_matches(module, ("therapy.server",))
    ]
    assert not violations, "\n".join(violations)
