import re
import subprocess
from pathlib import Path

from playwright._impl._driver import compute_driver_executable


def check_node_tests(
    runner: Path, minimum: int, *, required: tuple[str, ...] = (), timeout: int = 30,
    cwd: Path | None = None, nice: int | None = None,
) -> None:
    node, _ = compute_driver_executable()
    prefix: list[str] = [] if nice is None else ["nice", "-n", str(nice)]
    result = subprocess.run(
        [*prefix, node, "--test", "--test-reporter=tap", str(runner)],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    passed = re.search(r"^# pass (\d+)$", result.stdout, re.MULTILINE)
    assert passed is not None, output
    assert int(passed[1]) >= minimum, output
    assert not re.search(rf"^ok [0-9]+ - .*{re.escape(runner.name)}$", result.stdout, re.MULTILINE), output
    assert {"# skipped 0", "# todo 0"} <= set(result.stdout.splitlines()), output
    if required:
        names = set(re.findall(r"^ok [0-9]+ - (.+)$", result.stdout, re.MULTILINE))
        if missing := set(required) - names:
            raise AssertionError(f"Missing passes: {sorted(missing)}\n{output}")
