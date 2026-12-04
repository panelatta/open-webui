# v0.13.5 merge candidate (phase A)

Parents: fork `12c22f6a0` and official tag `926f826ea`. This is an integration branch, not authorization to deploy. Official v0.13.5 supplies the new message storage, machine and folder workspace APIs. Local-only paths should not be rewritten for formatting. Runtime acceptance and negative results are tracked in the restricted VM evidence directory, not in Git.

| Conflict path | Decision and reason |
|---|---|
| `backend/open_webui/config.py` | Retain `ENABLE_SESSION_REFRESH`, `SESSION_MAX_LIFETIME` alongside upstream configuration. Keep fork memory query limits. |
| `backend/open_webui/main.py` | Upstream startup and audio layout; fork denies compatibility embeddings, separates memory embeddings, preserves anonymous handling for invalid-account cookies. |
| `backend/open_webui/models/chats.py` | Upstream normalized `ChatMessages` map, including message `data`, replaces fallback to the removed JSON history. Keep generation status merge, chat manager queries and move-without-changing-recency; use upstream owner-only unpin. |
| `backend/open_webui/routers/auths.py` | Include both OAuth account linking and upstream sessions router; retain `refresh_session_token`, `complete_oauth_sign_in` and sign-out lineage logic. |
| `backend/open_webui/routers/chats.py` | Keep `ManagedChatListResponse` and search utilities alongside upstream validation and tool permissions imports. |
| `backend/open_webui/routers/evaluations.py` | Use lexical leaderboard ranking. Do not instantiate upstream auxiliary embedding model. Drop obsolete config helper unused by new routes. |
| `backend/open_webui/routers/files.py` | Combine upstream knowledge upload checks with fork `file_data`, `_extract_text_content_for_chat` and storage-only upload defaults. |
| `backend/open_webui/routers/folders.py` | Use upstream workspace size of 50; preserve explicit bounded `page_size` for original clients. |
| `backend/open_webui/routers/memories.py` | Use `embed_memory_content` / `embed_memory_query` for individual and batch requests instead of general embeddings. |
| `backend/open_webui/routers/openai.py` | Keep hosted files, file ID invalidation, Responses flags, artifact checks, custom reasoning and status/retry handling. Integrate upstream RelayClient and per-call cleanup; use upstream system-to-developer mapping. |
| `backend/open_webui/routers/retrieval.py` | Upstream processing/index split with the fork's no-embedding boundary at the vector save entry; web extraction returns content without creating collections. |
| `backend/open_webui/routers/tasks.py` | Preserve catalog refresh and `prefer_base_model` for title generation; use upstream agent fallback and tether model lookup. |
| `backend/open_webui/socket/main.py` | Retain login-lineage comparison and monotonic token expiry before `bind_connection`; include upstream machine-era access and chat ID helpers. |
| `backend/open_webui/utils/chat.py` | Keep upstream dispatcher and fork `resume_response_stream`; forward response headers so resume metadata is available. |
| `backend/open_webui/utils/memory.py` | Upstream `recall_memories` and late injection, with fork `build_memory_query`, configurable message/char limits and status reporting. Native tool recall and non-tool user-message injection are distinct. |
| `backend/open_webui/utils/middleware.py` | Adapt resume/retry and cursor persistence, hosted-file exclusion, status events and post-chat extractor to upstream streaming, delta persistence, tool history and row-backed chat metadata. Keep upstream citation numbering separate from the Responses event handler. |
| `backend/open_webui/utils/models.py` | Preserve fork reasoning-level resolution and access imports. |
| `backend/open_webui/utils/task.py` | Keep `prefer_base_model` plus upstream agent-specific task fallback. |
| `package.json` | Retain upstream regular build and fork `build:safe` as a separate script. |
| `src/lib/apis/auths/index.ts` | Keep refresh/handoff and token-specific sign-out; preserve upstream saved view cleanup and tether sign-out. |
| `src/lib/apis/files/index.ts` | Default `process=false` and no processing stream for such files; retain upstream `onUploaded` callback. |
| `src/lib/apis/folders/index.ts` | Preserve explicit pagination/sorting parameters with new workspace filter API. |
| `src/lib/apis/index.ts` | Keep `parseGeneratedTitle` and upstream machine selection import. |
| `src/lib/components/chat/Chat.svelte` | Keep `mergeStatus` and `reasoningRequest`; use upstream composer bindings including `params` rather than double binding. |
| `src/lib/components/chat/MessageInput.svelte` | Keep `ReasoningSelector` and force hosted uploads, not machine filesystem; use existing upstream `params` declaration. |
| `src/lib/components/chat/Navbar.svelte` | Keep language toggle plus new participant UI and responsive classes. |
| `src/lib/components/chat/Placeholder.svelte` | Replace old fork wrapper with upstream composer snippet (already binds params) and dedicated folder workspace. Old wrapper styling not retained verbatim. |
| `src/lib/components/chat/Placeholder/FolderPlaceholder.svelte` | Adopt new workspace views using `FOLDER_PAGE_SIZE=50`; old `setPage`/scroll-into-view handler doesn't exist in new view. This is a UX change, not proven pixel-equivalence. |
| `src/lib/components/chat/Placeholder/FolderTitle.svelte` | Old wrapper whose margin/width was customized was removed upstream. Use upstream workspace title, no duplicate hidden legacy markup. |
| `src/lib/components/chat/Settings/Account.svelte` | Retain MFA and Google account linking settings. |
| `src/lib/components/layout/Overlay/AccountPending.svelte` | Use upstream button/handler; do not discard a newer login or report success on failed sign-out. |
| `src/lib/components/layout/Sidebar/ChatItem.svelte` | Prefer persisted active-branch model before cached selection; preserve upstream selected router model when present. |
| `src/lib/components/layout/Sidebar/UserMenu.svelte` | Use upstream draft confirmation, retain token-bound sign-out and handle failure before clearing login. |
| `src/lib/components/workspace/Models/Capabilities.svelte` | Preserve `hiddenCapabilities` filtering within upstream available controls, function calling and machine gating. |
| `src/lib/components/workspace/Models/ModelEditor.svelte` | Save both reasoning config and upstream subagent metadata. |
| `src/lib/i18n/locales/en-US/translation.json` | Preserve upstream keys plus fork non-empty overrides / missing keys for language and memory events. |
| `src/lib/i18n/locales/zh-CN/translation.json` | Same key-wise merge; retain translated fork language and memory events. |
| `src/routes/(app)/+layout.svelte` | Use upstream settings request context, machines and fork account language application. |
| `src/routes/+layout.svelte` | Preserve refresh coordination, token-specific sign-out and handoff gate with upstream tether hooks and startup prefetch. |
| `vite.config.ts` | Retain upstream ES2022 target and fork source-map control for local low-memory builds. |

Regression corrections: explicitly supplied developer messages retain the fork's top-level Responses `instructions`; system prompts use upstream's developer input mapping. Both the fork's renewable tokens and upstream's device sessions carry `sid`. Validate a matching fork lineage against its owner, frozen claims, revocation and deadline; otherwise validate the upstream session row. Keep the persistent revocation check for both. The login fixture now creates the upstream `auth_session` table. The stream test fixture targets the current machine tool callback/signature. Full backend utils suite: 301 passed; frontend suite: 33 passed.

`ReasoningSelector.svelte` also needs to tolerate the new initially null model store; otherwise initial browser render can fail before model discovery completes.

Browser session boundary: only `POST /api/v1/auths/refresh` can exchange an expired signed access token plus its current per-login cookie. `SESSION_REFRESH_IDLE_LIFETIME` defaults to the access lifetime; require access ≤ idle ≤ absolute. Each successful rotation restarts idle, never the absolute deadline. Keep ordinary API, OAuth handoff and socket expiry strict. Preserve visit recovery before startup identity reads and local-only automatic expiry; native device sessions are a separate protocol. `ENABLE_NATIVE_SESSIONS=false` (default `true`, as upstream) answers every `/api/v1/auths/sessions` route with 404 and reports `auth_sessions` and `tether` as unavailable; this deployment sets it because a valid browser access token alone could otherwise open a renewable 90-day native session. Keep the switch and its test when merging upstream.

`ba135f202611` joins the two prior migration heads without data operations. The official `5e7a2c9d4b13` revision does change data: it materializes message history in rows and removes `history`/`messages` from the chat blob. Test this on independent copies and restore from a pre-cutover snapshot for rollback. Do not run downgraded code on the converted production database.
