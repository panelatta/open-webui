# Local Build Notes

## Where the frontend is built (since 2026-12-13)

The frontend for this deployment is built in the isolated Lima VM `owui-builder` on the Mac, not on the
production VM. Run on the Mac:

    ~/playground/openwebui/owui-builder/owui-builder.sh build <worktree path on the production VM> [commit]

It builds a committed revision (`git archive`), installs dependencies with `npm ci --ignore-scripts`,
reuses a verified Pyodide cache, runs `npm run build:safe` with a 6144 MiB heap and copies `build/` back
into the worktree. See `AGENTS.md` and `~/playground/openwebui/owui-builder/README.md` on the Mac.

`scripts/build-frontend-safe.sh` refuses to run on the production VM (detected by
`/srv/gpt-playground/openwebui`) unless `OWUI_ALLOW_PRODUCTION_VM_BUILD=1` is set, which is only for a
build the user has explicitly asked to run there.

Do not selectively patch compiled frontend files in runtime deployment.
Frontend changes must come from source and be deployed as one coherent build.

## `npm run build:safe`

- lowers CPU and IO priority with `nice` and `ionice` when available
- limits Node heap with `NODE_OPTIONS=--max-old-space-size=768` by default
  (this frontend needs `BUILD_MAX_OLD_SPACE_MB=6144`; owui-builder sets it)
- disables source maps to reduce peak chunk-rendering memory
  (`SAFE_BUILD_SOURCEMAP=true` opts back in)
- with `SAFE_BUILD_SKIP_PYODIDE_FETCH=1`, verifies that `static/pyodide` is complete and matches the lock
  file instead of fetching it, and refuses to build otherwise

## History

Before 2026-12-13 the frontend was built on the production VM itself: Node 22, 8 GiB VM RAM, a temporary
6–8 GiB swap file and `BUILD_MAX_OLD_SPACE_MB=6144` (4096 MiB exhausted the heap during chunk rendering
from v0.12.0 on). That is why the VM was raised to 8 GiB; it no longer needs to be.
