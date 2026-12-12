#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# This deployment builds its frontend in the isolated owui-builder VM on the Mac (see AGENTS.md).
# The production VM holds the live database and secrets, so dependency and build code must not run there.
if [ -d /srv/gpt-playground/openwebui ] && [ "${OWUI_ALLOW_PRODUCTION_VM_BUILD:-0}" != "1" ]; then
	echo "Refusing to build the frontend on the production VM." >&2
	echo "Build on the Mac instead: ~/playground/openwebui/owui-builder/owui-builder.sh build $ROOT_DIR [commit]" >&2
	echo "If you run inside this VM and cannot reach the Mac, commit and ask whoever dispatched you to run it." >&2
	exit 1
fi

MAX_OLD_SPACE_MB="${BUILD_MAX_OLD_SPACE_MB:-768}"
SKIP_PYODIDE_FETCH="${SAFE_BUILD_SKIP_PYODIDE_FETCH:-0}"

echo "Starting safer frontend build in $ROOT_DIR"
echo "NODE_OPTIONS=--max-old-space-size=${MAX_OLD_SPACE_MB}"
echo "This entry is intended for low-resource hosts. It uses lower CPU/IO priority."

export NODE_OPTIONS="--max-old-space-size=${MAX_OLD_SPACE_MB} ${NODE_OPTIONS:-}"
# Source maps are not needed to serve the app and substantially increase
# peak memory while Rollup renders chunks on small hosts.
export VITE_BUILD_SOURCEMAP="${SAFE_BUILD_SOURCEMAP:-false}"

run_low_priority() {
	if command -v ionice >/dev/null 2>&1; then
		ionice -c2 -n7 nice -n 15 "$@"
	else
		nice -n 15 "$@"
	fi
}

if [ "$SKIP_PYODIDE_FETCH" != "1" ]; then
	run_low_priority npm run pyodide:fetch
elif ! PYODIDE_VERIFY_ONLY=true node scripts/prepare-pyodide.js; then
	# static/pyodide is gitignored apart from its lock file, so a fresh worktree has no runtime
	# and the build would ship without Pyodide (code execution and the interpreter then fail).
	echo "static/pyodide is incomplete: build without SAFE_BUILD_SKIP_PYODIDE_FETCH=1," >&2
	echo "or copy static/pyodide from a worktree whose fetch completed." >&2
	exit 1
fi

run_low_priority vite build
