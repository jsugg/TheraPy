#!/usr/bin/env bash
# Run container-lane pytest against a worktree's code in a throwaway container.
# `make test` execs into the live `therapy` service, which mounts the main
# checkout; this mounts WORKTREE instead and leaves the live service alone.
# Usage: tests/scripts/worktree_container_pytest.sh WORKTREE [pytest args...]
set -euo pipefail
worktree=$(cd "${1:?usage: $0 WORKTREE [pytest args...]}" && pwd)
shift
service=$(python3 tests/scripts/compose_test_env.py docker compose -p therapy ps -q therapy)
[ -n "$service" ] || { echo "the therapy service is not running" >&2; exit 2; }
image=$(docker inspect "$service" --format '{{.Config.Image}}')
network=$(docker inspect "$service" --format '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}}{{end}}')
memory=$(docker inspect "$service" --format '{{.HostConfig.Memory}}')
env_file=$(mktemp)
trap 'rm -f "$env_file"' EXIT
docker inspect "$service" --format '{{range .Config.Env}}{{println .}}{{end}}' \
  | grep -vE '^(PATH|HOSTNAME)=' | grep . > "$env_file"
mkdir -p "$worktree/.e2e-tmp"
mounts=()
for path in src tests scripts typings deploy pyproject.toml uv.lock compose.yaml Makefile .githooks .github/workflows/ci.yml; do
  mounts+=(-v "$worktree/$path:/app/$path:ro")
done
main_data=$(git -C "$worktree" worktree list --porcelain | sed -n '1s/^worktree //p')/tests/data
if [[ "$main_data" != "$worktree/tests/data" && -d "$main_data" ]]; then
  while IFS= read -r -d '' fixture; do
    if [[ ! -f "$worktree/tests/data/${fixture#"$main_data"/}" ]]; then
      mounts+=(-v "$main_data:/app/tests/data:ro")
      break
    fi
  done < <(find "$main_data" -type f -print0)
fi
docker run --rm --memory "$memory" --shm-size 64m \
  --add-host host.docker.internal:host-gateway --network "$network" \
  --env-file "$env_file" -w /app "${mounts[@]}" \
  -v "$worktree/.e2e-tmp:/e2e-tmp" -v therapy_model-cache:/root/.cache \
  "$image" uv run --locked python -m pytest -p no:cacheprovider -p no:randomly "$@"
