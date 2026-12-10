# Sesori DeepSeek ACP

Sesori's managed ACP runtime adapter for DeepSeek Harness. It composes the
complete coding runtime behind an ACP v1 stdio boundary without changing the
user's DeepSeek configuration or storing Sesori sessions in the DeepSeek profile.
The adapter creates and loads the application-owned
`$DSH_HOME/profiles/sesori` profile so plugins installed for Sesori participate
in the managed runtime. DeepSeek's provider may also initialize its standard
`.anonymous-user-id` during an API request.

```sh
npm ci
npm run check
node dist/src/bin.js --version
node dist/src/bin.js check --state-dir /absolute/writable/directory
node dist/src/bin.js serve --state-dir /absolute/writable/directory
```

`serve` reserves stdout for ACP NDJSON. Unframed runtime/plugin writes to
`console.log` or `process.stdout` are suppressed with a metadata-only stderr
warning; plugins should use stderr or a Harness logger. Local diagnostics never
include protocol frames, prompts, transcripts, credentials, or tool payloads.

## Client MCP servers

`initialize` advertises `mcpCapabilities.http`. `session/new` and
`session/load` accept ACP `mcpServers` entries of type `http` (streamable HTTP,
with headers) and stdio (`command`, `args`, `env`, run in the session `cwd`).
SSE and ACP-transport entries, names outside `[A-Za-z0-9_-]{1,32}`, and
duplicate names are rejected with `invalid params`. Each session mounts its own
`@deepseek-ai/dsh-mcp-client` instances in its Agent scope, so concurrent
sessions can each use a server with the same name and its own credentials. The
tools appear as `mcp__<server>__<tool>` and run without a permission prompt,
since the client chose to attach them. Delegated sub-agents mount their
parent's servers too, with their own connections (and stdio processes) that
close when the sub-agent ends. A server that can't be reached within 10 seconds
is logged and skipped; the session still starts. Each sub-agent waits up to the
same 10 seconds before its first step while a server is down. Closing the
session disconnects its servers. `session/load` on a live session restarts its
servers' connections with the list it brings, such as a rotated token, in the
session and its live sub-agents alike. A changed list is refused while the
session or a sub-agent is running; an unchanged one leaves running sub-agents'
connections alone: a sub-agent busy during an unchanged load keeps its current
connections. Tool calls that start during the restart wait until the restart
attempt finishes, whether or not the new connections came up (an unreachable
server is skipped as at startup). If a restart fails, the load fails and every
Agent it restarted is left with no client servers until the next successful
load. Header values
must be visible ASCII or tab, and header and env values are never logged.

## Sesori profile plugins

Install DeepSeek plugin bundles into the dedicated profile with the normal
Harness command:

```sh
dsh plugin --profile sesori add <package>
```

Bundle and profile patches load before Sesori's mandatory state, telemetry,
hot-reload, sandbox, approval, and transport constraints. Reserved policy rows
resolve their implementations from the pinned adapter even when a profile
package shadows the same dependency name. Profile membership and patch changes
take effect on the next adapter start. If the profile cannot
be created, read, composed, or prepared, or a required runtime row fails to
start, the adapter reports the local failure on stderr and continues with its
pinned in-memory profile. An optional plugin that fails to start is reported on
stderr and skipped while the rest of the profile keeps running.

DeepSeek Harness no longer reads `$DSH_HOME/settings.yaml`. Provider and plugin
configuration belongs in the profile patch layer,
`$DSH_HOME/profiles/sesori/cordis.patch.yml`, for example:

```yaml
- id: llm-deepseek
  config:
    baseURL: https://api.deepseek.com/anthropic
- id: subagent
  config:
    maxDepth: 3
```

The DeepSeek provider speaks the Messages API, so a custom `baseURL` must be
Messages-compatible. Credentials still come from the environment or
`$DSH_HOME/.credentials.yaml`. Without a credential the provider offers no
models, so the model catalog and session config options are empty. With a key
and the official endpoint, the catalog follows DeepSeek's `GET /models` listing;
a custom `baseURL` serves the built-in catalog and sends no listing request.
Every delegation, through `subagent` or `subagent_fork`, starts a managed
background child that can be interrupted and continued. Sub-agents may delegate
one level deep and run at most eight active continuable children by default;
raise `maxDepth` in the profile patch to allow nesting.

DeepSeek plugins are trusted local process code. They can independently access
source files, prompts, credentials, and the network; installing one into the
`sesori` profile grants that access. Plugins installed only in another profile,
such as `web` or `headless`, are not loaded automatically.

Runtime uses DeepSeek Harness `0.2.2-rc.5`, including canonical `deepseek-flash`
(`DeepSeek-V4.1-Flash`) catalog metadata, native model selection, outbound
`web_search` and `web_fetch` tools, and native persisted-session format
migration. A model or reasoning-effort choice is recorded in the session, so it
survives a restart. A sub-agent keeps the route it started with; sub-agents
started after a switch use the new route. In a session on a DeepSeek model
(API key or account), `web_search` runs DeepSeek Messages search: no
per-search charge, billed as model tokens. Its endpoint does not follow the chat
`baseURL`: it is `web-search-deepseek`'s `baseURL`, else
`$DEEPSEEK_SEARCH_BASE_URL`, else `https://api.deepseek.com/anthropic/v1`, and
with an API key it sends `DEEPSEEK_API_KEY`. Behind a gateway, set that
`baseURL` in the profile patch. On any other model route, `web_search` uses the
DeepSeek Search API on the chat route's origin, with the chat credential, so a
custom `baseURL` origin must also serve `/v1/tools/search`. Setting
`searchProvider` on the `web` row pins one provider for every model. Outbound
web tools do not expose a local web server,
frontend, BFF, or additional process. Telemetry and hot reload remain disabled.
Adapter-owned sessions, attachments, query indexes, storage documents, and spill
files remain under supplied `--state-dir`. The adapter does not change the
profile patch layer or credentials; an explicitly installed plugin controls its
own behavior.

Tagged releases contain target-specific package-directory archives with a
pinned official Node runtime, production dependencies, CycloneDX SBOM, license
inventory, and relocatable launcher. Release CI builds and smokes each archive
on its matching macOS, Linux, or Windows architecture before publication. The
checked-in Node digest and official checksum manifest must agree. Smoke covers
native loading, relocation, prompt streaming, history, close, and restart/load
through the packaged launcher without a system Node on its `PATH`.
