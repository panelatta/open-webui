# Agent notes for this fork

This fork serves one self-hosted deployment. The production VM is `lima-openwebui-ubuntu-2204`
(compose in `/srv/gpt-playground/openwebui`, source in `/srv/gpt-playground/open-webui-src`).
Its workspace rules are in `~/gpt-playground/AGENTS.md` on that VM; read them before upgrading or deploying.

## Frontend builds run in the owui-builder VM, never on the production VM

- Do not run `npm ci`, `npm install`, `npm run build`, `npm run build:safe`, `npm run pyodide:fetch` or
  `vite build` on the production VM. It holds the live database and secrets, so dependency install scripts
  and build plugins must not run there, and a build needs 6 GiB of Node heap.
  `scripts/build-frontend-safe.sh` refuses to run there.
- Build on the Mac with the isolated Lima VM `owui-builder`:

      ~/playground/openwebui/owui-builder/owui-builder.sh build <worktree path on the VM> [commit]

  It builds a committed revision (`git archive`), so commit first. The result replaces `<worktree>/build`;
  the log is copied to `<worktree>.build.log`.
- Other npm commands (tests, lint, type checks) on a commit:
  `owui-builder.sh npm <worktree> [commit] -- run <script>`.
- If you run inside the production VM and cannot reach the Mac (for example a dispatched Codex run), commit,
  stop, and report the worktree and commit that need building to whoever dispatched you or to the user.
  Do not fall back to building in the VM.
- The backend needs no build: `backend/open_webui` is bind-mounted read-only into the container.
- Deploying a build is unchanged: rsync the worktree's `build/` into `/srv/gpt-playground/open-webui-src/build`
  (previous one to `build.prev/` first), then
  `cd /srv/gpt-playground/openwebui && docker compose up -d --force-recreate --pull never open-webui`.
  The build script refuses to write into the production tree directly.
- Details: `~/playground/openwebui/owui-builder/README.md` on the Mac; `LOCAL_BUILD_NOTES.md` here.
