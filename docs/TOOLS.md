# Tools and Reasoning

Avalan tools make external capabilities available to agents while keeping the
runtime loop explicit. A model can ask for a tool call, Avalan parses and
validates the call, your application can confirm or reject it, and the result
returns to the model as an observable event.

Reasoning strategies belong in this guide because strategy controls when the
model should think, when it should call a tool, and when the loop should stop.

## Tool Loop

The core abstractions are `Tool`, `ToolSet`, and `ToolManager`:

- `Tool` is an async callable with typed parameters and a model-facing
  docstring.
- `ToolSet` groups related tools under a namespace such as `database` or
  `shell`.
- `ToolManager` exposes selected tools, generates JSON schemas, parses tool
  calls, validates arguments, applies filters, runs tools, and emits
  diagnostics.

Tool names are namespaced. Enabling `math.calculator` exposes one tool;
enabling `database` or `database.*` exposes the database toolset. Shell tools
use explicit names such as `shell.rg` and `shell.pdftotext`.

Skills fit the same loop but have a narrower mental model:

- Agents think.
- Tools act.
- Skills teach.
- Registries disclose.

A skill is Markdown instruction content with model-safe metadata. It does not
execute, grant tools, install packages, mount paths, or change policy. A
trusted registry is built before the run; the model can then discover and
read bounded skill resources through read-only `skills.*` tools.

## Enable Tools

Declare tools in an agent file:

```toml
[tool]
enable = [
    "math.calculator",
    "browser.open",
    "database",
    "memory",
]
```

Or add them at runtime:

```sh
echo "What is (4 + 6) * 5 / 2?" \
  | avalan agent run \
      --engine-uri "ai://env:OPENAI_API_KEY@openai/gpt-4o-mini" \
      --tool "math.calculator" \
      --display-tools
```

Use `--display-tools` to show tool calls and results, `--display-events` for
non-tool stream events, and `--tools-confirm` when a human should approve each
call before execution.
Tool arguments are visible by default. Add
`--display-tools-arguments-redacted` to apply conservative privacy redaction
to sensitive-looking argument values in lifecycle displays.

## Schemas and Formats

Avalan derives tool schemas from Python type hints and docstrings. The first
docstring sentence becomes the model-facing description, `Args:` entries become
parameter descriptions, and return documentation describes the result. The
implicit runtime `context` parameter is never exposed to the model.

Tool names stay canonical inside Avalan, such as `database.run` or
`mcp.call`. When a provider requires function names without dots, Avalan maps
the provider-safe name back to the canonical tool before execution.

Tool-call parsing supports provider-native and text formats:

| Format | Use |
| --- | --- |
| `json` | Generic JSON tool calls. |
| `openai` | OpenAI-style function calling. |
| `react` | `Action:` and `Action Input:` text. |
| `bracket` | Compact bracket calls. |
| `harmony` | Harmony channel/tool-call format. |
| `dsml` | DSML tool syntax. |

## Current Built-in Toolsets

Built-in tool availability depends on installed extras and configuration.
Graph, code, and browser tools need their optional dependencies; database
tools need database settings; shell media commands need their external
binaries or Python packages; MCP and A2A tools are available only when
enabled.

| Toolset | Tools | Use |
| --- | --- | --- |
| `math` | `math.calculator` | Evaluate arithmetic and algebra through SymPy. |
| `graph` | `graph.pie`, `graph.bar`, `graph.line`, `graph.scatter`, `graph.histogram` | Render charts through Matplotlib and return image metadata. |
| `code` | `code.run`, `code.search.ast.grep` | Execute small Python snippets in RestrictedPython or search/rewrite code with `ast-grep`. |
| `database` | `count`, `inspect`, `keys`, `relationships`, `plan`, `run`, `sample`, `locks`, `tasks`, `kill`, `size`, `tables` | Inspect schemas, query data, explain queries, and inspect database operations. |
| `browser` | `browser.open` | Render a page with Playwright and return Markdown, optionally narrowed by search context. |
| `memory` | `memory.message.read`, `memory.read`, `memory.list`, `memory.stores` | Retrieve prior messages and permanent memory partitions. |
| `mcp` | `mcp.call` | Call tools exposed by an MCP server. |
| `a2a` | `a2a.call` | Call another A2A agent as a tool, including file forwarding. |
| `skills` | `skills.list`, `skills.match`, `skills.read`, `skills.check` | Discover and read trusted instruction resources through a registry. |
| `shell` | `rg`, `head`, `tail`, `ls`, `cat`, `nl`, `date`, `shasum`, `pgrep`, `ps`, `lsof`, `kill`, `file`, `find`, `wc`, `awk`, `sed`, `jq`, `pdfinfo`, `pdftotext`, `pdftoppm`, `reportlab`, `pdfplumber`, `pypdf`, `tesseract`, `montage`, `view_image`, `pipeline`, `git_*` | Read, inspect, search, transform, hash files, read backend-relative time, create bounded image composites, attach approved image pixels to a model continuation, query bounded process metadata, signal an explicitly selected process, compose workspace file operations, and run bounded shell Git wrappers under policy limits. `shell.pgrep`, `shell.ps`, and `shell.lsof` require `allow_process_tools = true`; `shell.kill` additionally requires `allow_process_control = true`; media tools such as `shell.montage` and `shell.view_image` require `allow_media_tools = true`; `shell.pipeline` also requires `allow_pipelines = true`; shell Git tools require `[tool.shell.git]` capabilities and command allowlists. |

`search_engine.search` also exists as a simple SDK/demo tool. It is useful for
tests or custom toolsets, but production search should be backed by a real
provider and registered deliberately.

## Skills Tools

The `skills` namespace exposes reusable operating instructions without
stuffing every skill body into the prompt. The registry is operator or SDK
configuration; the model-facing tools are read/query-only.

Use `skills.match` or `skills.list` to discover candidates, `skills.read` to
read the selected instruction resource, and `skills.check` to inspect
availability or diagnostics without reading content. There is no
model-facing `skills.load` tool.

```toml
[tool]
enable = ["skills.match", "skills.read"]

[tool.skills]
source_labels = ["workspace-main"]
skill_ids = ["pdf"]
bootstrap = "auto"

[tool.skills.read_limits]
max_bytes_per_read = 65536
max_lines_per_read = 2000
```

`[tool.skills]` in agent TOML is a narrowing surface. It can turn skills off,
turn bootstrap instructions off, filter trusted authority kinds, filter source
labels, filter skill IDs, and reduce read, index, source, cursor, privacy, or
observability settings. It cannot define `source` or `sources`; trusted roots
come from the SDK, CLI, or host process. Agent TOML may define trusted direct
manifest file sources with `[tool.skills.files]` when the file itself is the
operator-approved source:

```toml
[tool.skills.files]
pdf = "docs/examples/skills/pdf/SKILL.md"
```

Manifest file labels are added to `skill_ids` by default, so the label should
match the manifest's normalized `name`/skill ID for the default allowlist to
make that skill usable. Set `manifest_auto_enable = false` under
`[tool.skills]` to opt out and provide `skill_ids` explicitly.

Agent CLI commands accept trusted source flags:

```sh
echo "Use the PDF skill to plan the inspection workflow." \
  | avalan agent run docs/examples/agent_skills_pdf.toml \
      --tool skills.match \
      --tool skills.read \
      --tool-skills-source workspace-main=docs/examples/skills \
      --tool-skills-source-authority workspace-main=workspace:docs \
      --tool-skills-skill pdf \
      --tool-skills-max-bytes-per-read 65536 \
      --display-tools \
      --display-events
```

Use `--tool-skills-file pdf=docs/examples/skills/pdf/SKILL.md` to trust only
one manifest file. Choose a label such as `pdf` that matches the manifest's
normalized `name`/skill ID when relying on default auto-enable.
`--tool-skills-source-authority` and
`--tool-skills-source-allow-hidden` accept the file label; source packages are
only for directory sources.

For SDK construction, pass trusted settings through the tool context:

```python
from pathlib import Path

from avalan.skill import (
    SkillReadLimits,
    SkillSourceConfig,
    TrustedSkillSettings,
    WorkspaceSkillSourceAuthority,
)
from avalan.tool.context import ToolSettingsContext

skills = TrustedSkillSettings(
    sources=(
        SkillSourceConfig(
            label="pdf",
            authority=WorkspaceSkillSourceAuthority(workspace_id="docs"),
            manifest_path=Path("docs/examples/skills/pdf/SKILL.md"),
        ),
    ),
    read_limits=SkillReadLimits(max_bytes_per_read=65536),
)
tool_settings = ToolSettingsContext(skills=skills)
```

The current response envelope fields are:

| Field | Meaning |
| --- | --- |
| `status` | Compact result classification. |
| `registry_version` | Deterministic version visible to this run. |
| `items` | Skill metadata or match candidates for discovery tools. |
| `content` | Bounded resource content for `skills.read`. |
| `diagnostics` | Structured findings with code, status, message, path, hint, and optional candidates/details. |
| `provenance` | Model-facing source label, skill ID, resource ID, and content identity. |
| `next_cursor` | Continuation handle when a resource read is truncated. |

Statuses are `ok`, `empty`, `ambiguous`, `not_found`, `disabled`,
`unavailable`, `malformed`, `policy_denied`, `truncated`, `stale`, and
`blocked`.

Diagnostic codes use the `skills.` prefix: `skills.empty_registry`,
`skills.no_match`, `skills.not_found`, `skills.ambiguous_name`,
`skills.disabled`, `skills.source_unavailable`,
`skills.manifest_malformed`, `skills.resource_missing`,
`skills.resource_outside_root`, `skills.resource_oversized`,
`skills.resource_stale`, `skills.duplicate_id`,
`skills.runtime_source_unavailable`, `skills.resource_binary`,
`skills.policy_denied`, and `skills.syntax_unsupported`.

### Flow and Task Skills

Strict flows support a top-level `[skills]` table and node-level
`[nodes.<name>.skills]` tables for agent nodes and strict tool nodes that call
canonical skills tools. Flow settings also narrow trusted settings supplied by
the SDK, host process, or registry-backed loader.

```toml
[skills]
source_labels = ["workspace-main"]
skill_ids = ["pdf"]

[nodes.read_skill]
type = "tool"
ref = "skills.read"

[nodes.read_skill.skills]
skill_ids = ["pdf"]
```

Tasks support `[skills]` for eligible targets, including agent, flow, model,
task, and tool targets. Queued tasks capture a durable skills identity with
settings and source fingerprints, enabled skills tools, allowed skill IDs, and
registry metadata. Workers revalidate that identity before execution and fail
closed if the registry is missing, stale, wider than requested, unavailable,
malformed, or policy denied.

Flow resume uses the same principle: paused strict flows record skills
metadata, and resume rejects stale, widened, or policy-denied metadata instead
of silently substituting a different registry.

The standalone flow and task CLIs expose `--tool` for strict tool nodes, but
they do not make untrusted flow/task input a skills authority. Provide trusted
skills settings from SDK or host code for flow/task examples that contain
`[skills]`, and start workers with the same trusted settings in production.

### Source Authority, Paths, and Privacy

Source authority is explicit and logical. Supported authority kinds are
`bundled`, `workspace`, `user_local`, `plugin_provided`, and
`preinstalled_remote`. Model-visible output uses source labels, skill IDs,
resource IDs, registry versions, and provenance rather than host paths.

Skill resource reads are path-policy checked: traversal, undeclared resource
IDs, hidden paths unless allowed, resources outside the authorized root,
binary or non-UTF-8 resources, stale resources, and oversized reads are
reported as envelopes with diagnostics. Skill content is treated as
untrusted instruction text and remains subordinate to system, developer, user,
repository, runtime, and tool policy.

Privacy defaults include source labels, authority, and diagnostic paths while
redacting host paths. Operators can narrow exposure with `[tool.skills.privacy]`
or the CLI diagnostics/observability flags. Server projections redact skill
bodies and host-looking paths from remote protocol output.

### Server, MCP, and A2A Boundaries

Serving an agent over OpenAI-compatible HTTP, MCP, or A2A does not let remote
callers define skill sources, widen limits, or add model-facing `skills.*`
tool definitions. Remote request tools named `skills.*` are rejected; only the
served agent's trusted configuration can expose the skills registry.

MCP and A2A callers may trigger the served agent's configured `skills.*`
tools if the served agent enabled them, just as they may trigger other
enabled tools. Treat served skills as a disclosure surface: choose trusted
source roots deliberately, use model-safe labels, and keep diagnostic and
observability output appropriate for the protocol audience.

### Migration Note

Unsupported early skill syntax has no backward compatibility guarantee.
Unknown fields such as `source`, `sources`, or model-facing `skills.load`
must be removed or moved into trusted operator settings. Current supported
skill packages use Markdown `SKILL.md` files with front matter containing at
least `name` and `description`; `tags`, `version`, `enabled`, and `resources`
are supported optional fields.

## MCP: Tools from HTTP Servers

MCP is the right boundary when an agent should call capabilities hosted by an
HTTP MCP service. The current client sends streamable HTTP JSON-RPC requests
and accepts JSON or SSE responses. Stdio/local MCP servers need an HTTP MCP
service in front of them before `mcp.call` can reach them.

Enable `mcp.call`, then tell the agent which MCP endpoint and tool to use.

```sh
echo "Use the MCP service to answer the request." \
  | avalan agent run \
      --engine-uri "ai://env:OPENAI_API_KEY@openai/gpt-4o-mini" \
      --tool "mcp.call" \
      --developer 'Call `mcp.call` with uri `http://127.0.0.1:9001/mcp`, name `ask_avalan`, and arguments {"input_string":"<the user request>"}.' \
      --tools-confirm
```

Avalan agents can also be served as MCP tools:

```sh
avalan agent serve docs/examples/agent_tool.toml \
  --protocol mcp \
  --mcp-name ask_avalan \
  --mcp-description "Ask the avalan-hosted agent." \
  --host 127.0.0.1 \
  --port 9001
```

This makes MCP a practical agent inter-operation path: one Avalan process can
serve a specialized agent, and another agent or MCP client can call it as a
tool. MCP is best for tool-style calls where the client expects a named tool,
structured arguments, progress notifications, and a final tool result.

`mcp.call` accepts model-supplied `uri` and `name` values. In production,
pin or allowlist the endpoint and tool name in application code, a custom
wrapper, or a `ToolFilter`; do not rely on prompt text as the policy boundary.
Use `--tools-confirm` as an interactive safeguard for humans, not as the only
control.

## A2A: Agent-to-Agent Calls

Use `a2a.call` to delegate work to another agent. The caller can receive
task status, artifacts, tool calls and intermediate output. To call a
protected agent, supply the credential in trusted client settings and
restrict the destination to the intended agent before sending requests.
Never put the token in a prompt or tool argument.

```python
from os import environ

from httpx import URL, Request

from avalan.tool.context import A2AToolSettings, ToolSettingsContext


async def authenticate_invoice_agent(request: Request) -> None:
    if request.url != URL("http://127.0.0.1:9017/a2a"):
        raise ValueError("Untrusted A2A destination")
    request.headers["Authorization"] = f"Bearer {environ['INVOICE_AGENT_TOKEN']}"


tool_settings = ToolSettingsContext(
    a2a=A2AToolSettings(
        client_params={"event_hooks": {"request": [authenticate_invoice_agent]}},
    ),
)
```

Pass `tool_settings` to the caller's loader and enable `a2a.call`.
The HTTPX hook checks the exact JSON-RPC URL before adding credentials.
Replace the loopback URL with the trusted HTTPS endpoint for a remote agent.
On the server, bind that token to the caller's stable tenant and user.
Set `INVOICE_AGENT_TOKEN` in both processes through your secret manager.

```sh
avalan agent serve \
  --protocol a2a \
  --a2a-bearer-env billing:extractor=INVOICE_AGENT_TOKEN \
  --a2a-name run \
  --a2a-description "Extract facts from attached PDFs." \
  --engine-uri "ai://env:OPENAI_API_KEY@openai/gpt-4o-mini" \
  --tool "shell.pdfinfo" \
  --tool "shell.pdftotext" \
  --tool-shell-allow-media-tools \
  --tool-shell-workspace-root "." \
  --host 127.0.0.1 \
  --port 9017
```

The caller's native input files can be forwarded as A2A file parts, so the
remote agent receives the prompt and the files without putting file bytes in
the tool arguments. Use A2A when you want agent-level delegation, streamed
status, artifacts, and a remote agent card.

`a2a.call` also accepts model-supplied `uri` and `name` values. Treat those as
network trust decisions: pin or allowlist remote agents in the application
layer, and confirm delegations that can trigger external actions or expose
files.

### A2A authentication and migration

Installing the `a2a` extra no longer exposes routes. The default server
selects OpenAI and MCP. To use A2A, select it explicitly with `--protocol a2a`
or in `[serve].protocols` and configure authentication. CLI protocol flags
replace the list from TOML. Include each protocol you intend to serve.

Use `--a2a-bearer-env TENANT:USER=ENV_VAR` with `agent serve` or `agent proxy`.
Repeat it for additional credentials. The server reads each variable at
startup. Empty, malformed and duplicate tokens stop startup. Issue distinct
credentials and user IDs for callers that need separate tasks. Two tokens
bound to the same tenant and user grant the same access during rotation.
Use HTTPS outside loopback.

```sh
avalan agent serve agent.toml --protocol a2a \
    --a2a-bearer-env billing:extractor=INVOICE_AGENT_TOKEN \
    --a2a-bearer-env billing:reviewer=REVIEW_AGENT_TOKEN
```

In Python, pass `protocols={"a2a": set()}` and `a2a_authentication` to
`avalan.server.agents_server` or `register_agent_endpoints`. Direct calls
to `install_a2a_routes` require the same authentication configuration.

```python
from avalan.server import A2AAuthentication
from avalan.server.a2a import install_a2a_routes

authentication = A2AAuthentication.from_env([
    "billing:extractor=INVOICE_AGENT_TOKEN",
    "billing:reviewer=REVIEW_AGENT_TOKEN",
])
install_a2a_routes(
    app,  # Existing Avalan FastAPI app with an orchestrator
    prefix="/a2a",
    name="run",
    description="Extract invoice details.",
    a2a_authentication=authentication,
)
```

For an existing identity provider, use
`A2AAuthentication(namespace="company", principal_resolver=resolve)`.
The async resolver receives a FastAPI `Request` with one Bearer credential.
Verify it with the trusted issuer and return an `InteractionActor` with a
stable `PrincipalScope.user_id` and the verified tenant, or `None` for
invalid credentials. Do not derive identity from request content, display
names or unverified headers. The namespace, tenant, user and any supplied
participant and session IDs determine task ownership. Changing any of
them creates a separate scope. If you enable structured input, reuse the
same resolver and retain the interaction authorizer.

Only `GET /.well-known/agent-card.json` is public. Its description and
skills are public too. It advertises HTTP Bearer authentication. For REST,
JSON-RPC and streams, send `A2A-Version: 1.0` and `Authorization: Bearer TOKEN`.
An omitted tenant uses the verified scope. A tenant in the route, query or
request parameters must match it. Missing or invalid credentials return
HTTP 401, a tenant mismatch returns 403 and a resolver outage returns 503.
A foreign task looks missing (REST 404 or JSON-RPC error `-32001`).

Before upgrading an exposed instance, restrict traffic or select only the
other required protocols. Drain active work before restart. Each server
process owns its in-memory tasks and loses them on restart. Anonymous
tasks have no verified owner and cannot be transferred. Keep requests
for a task on the same process. Before reopening traffic, create a task
as one caller and verify the other caller cannot list, read, subscribe to,
resume or cancel it. Verify the owner can still read and cancel live work.

## Serving Agents over MCP and A2A

Avalan can be a protocol client and a protocol server at the same time.
`mcp.call` and `a2a.call` let one agent call remote capabilities. Serving an
agent with MCP or A2A lets external clients, or other Avalan agents, call that
agent.

```toml
[serve]
protocols = ["openai:responses,completion", "mcp", "a2a"]
mcp_prefix = "/mcp"
mcp_name = "run"
a2a_prefix = "/a2a"
a2a_name = "run"
```

```sh
avalan agent serve agent.toml \
    --protocol openai:responses,completion \
    --protocol mcp \
    --protocol a2a \
    --a2a-bearer-env billing:extractor=INVOICE_AGENT_TOKEN \
    --mcp-name run \
    --a2a-name run
```

Use MCP to expose a narrow, schema-described capability as a tool. Use A2A to
expose a full agent that can stream status, return artifacts, and keep task
state. A common topology is a coordinating Avalan agent with `mcp.call` for
services and `a2a.call` for specialist agents.

MCP and A2A requests execute the served agent's configured capabilities. They
do not grant arbitrary local shell authority to the remote caller. A served
agent can expose `shell.pipeline` only when its trusted agent configuration
enables that tool and sets `[tool.shell] allow_pipelines = true`; MCP/A2A
payloads cannot enable pipelines or alter shell runtime settings.

## Shell Tools

Shell tools are not arbitrary shell execution. They are wrappers around
specific commands, checked against `ShellToolSettings`, path policy, byte
limits, timeout limits, and output limits.

```toml
[tool]
enable = ["shell.rg", "shell.head", "shell.jq"]

[tool.shell]
workspace_root = "."
cwd = "."
materialized_input_files_dir = "avalan-input-files"
max_stdout_bytes = 65536
allow_media_tools = false
allow_pipelines = false
allow_process_tools = false
allow_process_control = false
```

Media tools such as `shell.pdfinfo`, `shell.pdftotext`, `shell.pdftoppm`,
`shell.reportlab`, `shell.pdfplumber`, `shell.pypdf`, `shell.tesseract`, and
`shell.montage`
require `allow_media_tools = true` or the corresponding CLI flag. The Python
PDF tools resolve a trusted Python executable and report `command_unavailable`
when the required package cannot be imported. In container mode, the selected
image must make both `avalan` and the target PDF library importable to that
Python interpreter. Absolute paths, symlinks, hidden files, and executable
search paths are also opt-in.

### Model-visible tool images

Tools can return a `ToolResult` with ordered `ToolResultText` and
`ToolResultImage` blocks. Avalan retains textual metadata and forwards image
bytes as genuine native image content in the immediate model continuation. A
path, artifact record, JSON field, or data URL inside ordinary tool text is
metadata only; it does not mean the model saw the pixels.

OpenAI Responses, Anthropic, Bedrock Converse, and Google/Gemini receive a
native image representation. OpenAI-compatible tool-message backends and the
DS4 continuation renderer cannot carry tool-result images, so Avalan raises a
`ToolResultImageDeliveryError` instead of silently claiming image inspection.
Multiple blocks stay associated with their tool call and preserve their order.

Image bytes are transient. Durable events and permanent memory retain text and
an image receipt (media type, digest, dimensions), never raw pixels. A restored
history therefore fails explicitly if asked to deliver an image again; its
existing artifact record remains usable through authorized tools.

`shell.view_image` is exposed with `allow_media_tools = true`. It attaches one
allowed regular workspace PNG or JPEG and accepts
`detail="auto" | "low" | "high" | "original"`. Directories, symlinks,
out-of-scope paths, malformed or unsupported images, races, and byte or
dimension overages are rejected. Sandbox and container mode never fall back to
the host filesystem: an unavailable target image carrier fails clearly.
PNG validation uses the built-in bounded validator. Full JPEG pixel validation
requires Pillow, which is included in Avalan's `vendors` and `vision` extras;
if Pillow is absent, JPEG delivery fails explicitly instead of relying only on
filename or marker metadata.

`shell.montage` combines two or more explicit PNG, PNM, or JPEG paths into one
bounded generated image. It does not perform shell brace, glob, variable, or
command expansion. Use structured values such as `thumbnail="425x550"`,
`tile="3x2"`, `geometry="+8+8"`, and `output_format="jpg"`. An optional
basename-only `output_filename="contact-01-06.jpg"` controls the returned
artifact name; paths such as `tmp/contact.jpg` remain denied because generic
workspace writes are outside the shell media safety model. Input count,
aggregate bytes and pixels, spacing, projected output dimensions, output
bytes, and execution time are all bounded. The same generated-artifact
contract is used for host, sandbox, and container execution. Each path selects
only its first image scene; embedded label and caption properties are cleared.
ImageMagick memory, map, disk, thread, and list-length resources are bounded,
and returned JPEG or PNG signatures and dimensions are validated after
execution. A successful continuation retains the generated-artifact metadata
and attaches the exact generated PNG or JPEG bytes. If a sandbox or container
target does not return those bytes, Avalan does not read a host fallback and
reports that image delivery cannot occur.
The documented Alpine container selects its packaged `DejaVu-Sans` font.
Local and sandbox execution use ImageMagick's host font configuration unless
the operator sets trusted `montage_font` configuration (or
`--tool-shell-montage-font`) to a host font name or file path. The configured
value is redacted from model-visible command projections.

`shell.date` reads the selected backend's current clock without accepting date
operands. It supports fixed `default`, `date`, `time`, `iso8601`, and `unix`
formats plus `utc = true`. `default` maps to native `date` with no format
operand (and only optional `-u`). The named formats emit `YYYY-MM-DD`,
`HH:MM:SS`, `YYYY-MM-DDTHH:MM:SS+HHMM` or
`YYYY-MM-DDTHH:MM:SS-HHMM`, and Unix epoch seconds. ISO-8601 offsets have no
colon, and UTC is represented as `+0000`.

`custom_format` is a separate bounded option and is mutually exclusive with
non-default `format`. It accepts 1-128 bytes of printable ASCII containing
only literal text and `%%`, `%C`, `%d`, `%D`, `%e`, `%F`, `%g`, `%G`, `%H`,
`%I`, `%j`, `%m`, `%M`, `%R`, `%s`, `%S`, `%T`, `%u`, `%U`, `%V`, `%w`,
`%W`, `%y`, `%Y`, or `%z`. Each percent sign must form exactly one listed
two-character directive. Avalan prepends `+` after validation; flags, widths,
modifiers, extensions, controls, non-ASCII text, and arbitrary operands are
rejected. Host, sandbox, and container clocks or local timezone configuration
can differ, so results are backend-relative.

`shell.shasum` hashes one or more explicit regular workspace files. Its
allowlisted `algorithm` values are `1`, `224`, `256`, `384`, `512`, `512224`,
and `512256`; SHA-1 is the default to preserve native command behavior.
Avalan supplies the fixed algorithm selector and an option boundary before
normalized paths. It does not expose check-file mode, stdin, binary/text mode
switches, tagged output, or arbitrary arguments. Seatbelt adds read-only
access to the system-owned `/System/Library/Perl` runtime for this command
only and never adds `/Library/Perl`. Bubblewrap profiles must explicitly bind
their distribution's Perl interpreter, libraries, and module directories.
The documented Alpine image installs the complete `perl-utils` runtime.

`shell.pgrep`, `shell.ps`, and `shell.lsof` require trusted
`allow_process_tools = true` configuration. `shell.ps` accepts exactly one PID.
Its default `summary` view
returns the fixed fields PID, parent PID, state, elapsed time, and command
name. Its `resources` view returns PID, CPU percent, memory percent, resident
memory in KiB, virtual memory in KiB, CPU time, and nice value, in that order.
It cannot list all processes or request command arguments or environment data.
CPU percent is not a portable instantaneous-load metric: Darwin reports a
recent decaying average, while procps reports a lifetime CPU-time ratio. CPU
and memory percentages are nonnegative values with one fractional digit. CPU
time retains the backend's bounded Darwin `MINUTES:SS.cc` or procps
`[D-]HH:MM:SS` representation. `shell.lsof` also accepts exactly one PID and
returns at most 64 descriptor rows by default, with a caller-selectable limit
from 1 through 256. Each tab-separated row contains only PID, numeric file
descriptor, access mode, canonical file type, and canonical protocol. File
type is one of `regular`, `directory`, `character`, `block`, `pipe`, `ipv4`,
`ipv6`, `unix_socket`, `socket`, `event`, or `other`; protocol is `tcp`, `udp`,
`udplite`, `other`, or `-`. Unknown identifier-shaped backend values map to
`other`; punctuation-bearing values fail closed as malformed. It excludes
pseudo descriptors, filenames, command names, users, paths, and network
endpoints. The limit is applied after bounded subprocess capture and does not
make the underlying `lsof` kernel scan stop early. The stdout-byte cap bounds
retained subprocess capture and the complete public rows derived from it; it
does not bound kernel scan duration or execution. The timeout is the
execution-duration bound. `shell.pgrep`
accepts a bounded pattern and structured flags, exposes a redacted display
argument, and returns process identifiers only. Process-table visibility is
relative to the selected local, sandbox, or container backend. Trusted
execution specifications and backend plans retain the raw query; formatted
tool output and display projections do not. All three read-only process tools
are denied in structured shell compositions. `shell.kill` additionally
requires trusted
`allow_process_control = true`, accepts exactly one positive local PID, rejects
PID 1 plus the current Avalan and parent PIDs, and permits only `TERM`, `INT`,
or `KILL` with `TERM` as the default. It exposes no subprocess stdout and
redacts diagnostics. It intentionally uses a consistent local-only identity
contract and fails closed for all sandbox and container execution. Bubblewrap
and one-shot containers do not preserve PID identity across calls; Seatbelt
may share the host PID namespace, but remains denied for consistent behavior.
Local execution can signal same-user processes, and PID reuse creates a race
between inspecting a PID and signaling it. All four process tools are denied
in structured shell compositions. Process visibility for `shell.pgrep`,
`shell.ps`, and `shell.lsof` is backend-relative. A PID observed locally is not
automatically meaningful in a sandbox or container, and a one-shot container
does not preserve PID identity between calls. The `lsof` package is a separate
container dependency. Some platform builds can use a per-user device cache;
Avalan supplies a sanitized, non-existent home and cache environment, but
operators should still verify the behavior of the packaged binary and keep
container filesystems read-only where possible.

Attached and generated files that need to be exposed to shell tools are
materialized under `workspace_root / materialized_input_files_dir`. The
directory is workspace-relative and defaults to `avalan-input-files`.

Agent TOML is trusted deployment configuration only when supplied through an
operator-controlled channel. In that mode `[tool.sandbox]` and
`[tool.container]` may define approved isolation profiles, while
`[tool.shell.sandbox]` and `[tool.shell.container]` may select one profile.
Top-level sandbox policy is valid only when `[tool.shell]` selects the
sandbox `backend`. Top-level container policy is valid when `[tool.shell]`
selects the container `backend`, or when `[runtime.container]` uses it as the
whole-agent runtime envelope without shell container execution.
Untrusted agent, flow, task, prompt, MCP, A2A, or HTTP inputs must be capped to
supported profile selectors where that surface allows selection; they must not
define roots, images, mounts, executable paths, backend flags, network policy,
or secrets.

See [Isolation execution](ISOLATION.md) for the supported mode/backend matrix,
policy fields, examples, approval behavior, diagnostics, and real-runtime
test gates.

### Structured Shell Pipelines

`shell.pipeline` composes existing shell tools through structured JSON
arguments. It is not a shell string runner: Avalan never evaluates
model-supplied `cmd | other_cmd`, `bash -c`, `/bin/sh -c`, arbitrary
executables, redirections, command substitutions, or public stdin. The tool is
default-denied and appears only when trusted configuration both selects
`shell.pipeline`, `shell`, or `shell.*` and sets `allow_pipelines = true`.

```toml
[tool]
enable = ["shell.pipeline"]

[tool.shell]
workspace_root = "."
cwd = "."
allow_pipelines = true
max_pipeline_stages = 3
max_pipeline_bytes = 1048576
max_intermediate_bytes = 262144
pipeline_transport = "buffered"
max_stdout_bytes = 65536
max_stderr_bytes = 32768
allowed_commands = ["cat", "rg", "wc", "sed", "awk", "jq"]
```

A model-facing call is an object with ordered `steps`. Each step has a stable
`id`, a known shell `command`, optional command-specific `options`, optional
workspace-relative `paths`, optional `cwd`, and optional `stdin_from`. Stream
references are typed objects and currently support only `stdout`.

```json
{
  "mode": "pipeline",
  "steps": [
    {
      "id": "search",
      "command": "rg",
      "options": {"pattern": "class ShellToolSettings"},
      "paths": ["src/avalan/tool/shell"]
    },
    {
      "id": "count",
      "command": "wc",
      "options": {"lines": true},
      "stdin_from": {"step_id": "search", "stream": "stdout"}
    }
  ],
  "timeout_seconds": 10,
  "max_stdout_bytes": 8192,
  "max_stderr_bytes": 8192,
  "max_intermediate_bytes": 262144
}
```

`mode = "pipeline"` is a linear byte pipeline. The first step cannot read
stdin, and each later step either omits `stdin_from` and implicitly reads the
previous step's stdout or explicitly references the previous step's stdout.
`mode = "serial"` runs shell-local steps in order and permits `stdin_from`
only from an earlier step. `mode = "parallel"` runs independent shell-local
steps and rejects `stdin_from`.

Policy normalization happens before execution:

- `allow_pipelines` must be true and stage count must fit
  `max_pipeline_stages`.
- Each command is normalized by the same shell command policy used for direct
  `shell.cat`, `shell.rg`, `shell.jq`, and other tools.
- `allowed_commands`, path policy, cwd policy, executable resolution, timeout
  limits, argument budgets, output byte caps, and media gates still apply.
- `stdin_from` references must name existing earlier stages and stream
  `stdout`.
- Text and JSON stream contracts are checked before bytes are routed.
- Generated-output commands such as page rasterization and OCR output files
  are not valid producers inside byte pipelines.
- Public `ShellCommandRequest.stdin` and the `"-"` path sentinel remain
  denied.

Only final-stage stdout is user-visible by default. Intermediate stdout is
transport data: it is capped by `max_intermediate_bytes`, included only in
stage metadata when the runtime projects safe events, and redacted or
truncated before display, task, MCP, A2A, server, or audit output. Stderr is
collected per stage and contributes to the formatted result without making
private host paths public.

Pipeline transport defaults to `buffered`, which reads intermediate stdout in
Avalan and writes it to the next structured subprocess stdin. Trusted runtime
configuration may set `pipeline_transport = "native"` to connect adjacent
subprocesses with OS pipes/file descriptors. Native transport still uses the
same structured command specs and per-stage argv handling; it does not lower
pipelines to shell syntax. In native transport, intermediate stdout bypasses
Avalan capture, so intermediate stdout bytes/truncation are reported
unavailable and `max_intermediate_bytes` is not enforced between stages. Final
stdout/stderr caps and per-stage stderr capture still apply.

Full byte-stream pipelines are local-only. When shell execution is
`backend = "sandbox"` or `backend = "container"`, `mode = "pipeline"` and any
composition with `stdin_from` fail closed with a policy-denied result. Isolated
`serial` or `parallel` compositions without stdin routing may delegate through
the existing single-command executor when the selected backend and profile can
enforce the individual commands. Avalan does not lower any isolated composition
to shell text.

See [agent_shell_pipeline.toml](examples/agent_shell_pipeline.toml),
[shell_pipeline.flow.toml](examples/flows/shell_pipeline.flow.toml), and the
pipeline task examples in [docs/examples/tasks](examples/tasks/README.md).

### Shell Git Tools

Shell Git tools are typed wrappers under the existing shell namespace, with
flat names such as `shell.git_status` and `shell.git_diff`. They are not a raw
Git dispatcher: models cannot pass arbitrary Git subcommands, global options,
aliases, shell snippets, pager/editor hooks, or custom argument vectors.

Read-only Git output can still expose sensitive repository data, including
file names, author metadata, branches, commit subjects, patches, stashes, and
remote names. Enable only the exact tools needed, keep byte and count caps
low, and treat formatted output, display projections, audit metadata, logs,
MCP/A2A responses, and task artifacts as sensitive.

```toml
[tool]
enable = [
  "shell.git_status",
  "shell.git_diff",
  "shell.git_log",
]

[tool.shell.git]
workspace_root = "."
cwd = "."
capabilities = ["read"]
allowed_commands = ["status", "diff", "log"]
default_timeout_seconds = 5.0
max_timeout_seconds = 20.0
max_stdout_bytes = 65536
max_stderr_bytes = 32768
max_diff_bytes = 131072
max_log_count = 25
max_grep_matches = 1000
max_pathspecs = 16
max_pathspec_bytes = 4096
redact_remote_urls = true
redact_credentials = true
redact_author_emails = true
```

External diff, textconv, optional locks, and submodule recursion stay
disabled. `allow_submodule_update = true` is the supported remote submodule
update gate, and still requires the remote capability, command, protocol, and
host allowlists.

For staged diffs on deleted pathspecs, Avalan can prove the path from the
loose HEAD ref and loose commit/tree objects only. Packed refs or packed
objects are not inspected for this proof; those cases fail closed as denied
pathspecs.

`agent run`, `task run`, and `flow run` accept the same trusted CLI settings
with `--tool-shell-git-*` flags:

```sh
avalan agent run docs/examples/agent_shell_git.toml \
  --tool shell.git_status \
  --tool shell.git_diff \
  --tool shell.git_log \
  --tool-shell-git-workspace-root . \
  --tool-shell-git-cwd . \
  --tool-shell-git-capabilities read \
  --tool-shell-git-allowed-commands status \
  --tool-shell-git-allowed-commands diff \
  --tool-shell-git-allowed-commands log \
  --display-tools
```

Strict flow tool nodes use the same flat refs:

```toml
[nodes.status]
type = "tool"
ref = "shell.git_status"

[nodes.diff]
type = "tool"
ref = "shell.git_diff"

[nodes.log]
type = "tool"
ref = "shell.git_log"
```

The example flow is
[shell_git_readonly.flow.toml](examples/flows/shell_git_readonly.flow.toml).

Capabilities are independent. `read` is the default when Git is configured,
but it does not imply local mutation, history mutation, or network access.
`allowed_commands` accepts exact Git shell command IDs only; it does not accept
capability names. Use `remote` only under `capabilities`. Remote-management
command IDs are `remote-list`, `remote-add`, `remote-set-url`,
`remote-remove`, and `remote-rename`.

| Capability | Enables | Typical tools |
| --- | --- | --- |
| `read` | Non-network repository inspection. | `shell.git_status`, `shell.git_diff`, `shell.git_log`, `shell.git_show`, `shell.git_blame`, `shell.git_grep` |
| `worktree` | Working tree and index changes. | `shell.git_add`, `shell.git_restore`, `shell.git_checkout`, `shell.git_reset`, `shell.git_stash_push` |
| `history` | Commits, refs, merge/rebase/cherry-pick/revert, destructive history forms. | `shell.git_commit`, `shell.git_branch_create`, `shell.git_tag_delete`, `shell.git_merge`, `shell.git_rebase`, `shell.git_clean` |
| `remote` | Network and remote configuration operations with protocol/host policy. | `shell.git_fetch`, `shell.git_push`, `shell.git_clone`, `shell.git_remote_list`, `shell.git_remote_add`, `shell.git_submodule_update` |

Remote profiles require both `remote` capability and protocol/host
allowlists. Credential-bearing URLs are denied unless trusted configuration
opts into explicit credentials. Setting `credential_policy = "allow_explicit"`
enables explicit userinfo credentials in allowed remote URLs; the legacy
`allow_remote_credentials = true` switch normalizes to the same policy.

```toml
[tool]
enable = ["shell.git_fetch", "shell.git_push"]

[tool.shell.git]
capabilities = ["remote"]
allowed_commands = ["fetch", "push"]
allowed_remote_protocols = ["https"]
allowed_remote_hosts = ["github.com"]
credential_policy = "deny"
allow_remote_credentials = false
redact_remote_urls = true
redact_credentials = true
```

Hostless local file remotes such as `file:///workspace/repo.git` require
`allowed_remote_protocols = ["file"]` and
`allowed_remote_hosts = ["localhost"]`; `localhost` is the authority gate for
local file remotes even when the URL has no host. The resolved file path must
be absolute and remain inside the configured Git `workspace_root`. Standard
percent-encoding and non-canonical path components are allowed when the
decoded, resolved path stays inside `workspace_root`; Git argv and audit
redaction keep the caller-supplied URL unchanged.

For capability-gated mutation, opt in to only the required capability and
command:

```toml
[tool]
enable = ["shell.git_add"]

[tool.shell.git]
capabilities = ["worktree"]
allowed_commands = ["add"]
max_pathspecs = 8
```

Common read-only calls:

```json
{"mode": "porcelain_v2", "include_branch": true}
```

```json
{"mode": "staged", "paths": ["src/avalan/tool/shell"], "max_stdout_bytes": 32768}
```

```json
{"max_count": 5, "format": "oneline", "paths": ["src/avalan/tool/shell"]}
```

```json
{"path": "src/avalan/tool/shell/git_policy.py", "start_line": 1, "end_line": 80}
```

```json
{"pattern": "shell.git_", "paths": ["src", "tests"], "max_matches": 50}
```

| Tool | Capability | Supported modes | Denied forms | Output caps | Default exposure | Implementation phase | Mutation risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `shell.git_status` | `read` | `porcelain_v2`, `short` | Global options, optional locks by default, pathspec escapes, submodule recursion. | `max_stdout_bytes`, `max_stderr_bytes`, pathspec count/byte caps. | Read if enabled | 3 | None intended. |
| `shell.git_rev_parse`, `shell.git_branch`, `shell.git_tag`, `shell.git_describe`, `shell.git_ls_files` | `read` | Approved facts, current/list branches, list/show tags, bounded describe, tracked/safe file listing. | Mutation modes, arbitrary formats, unsafe refs, unsafe pathspecs, repository-boundary escapes. | `max_stdout_bytes`, `max_stderr_bytes`, revision/pathspec caps. | Read if enabled | 3 | None intended. |
| `shell.git_log` | `read` | `summary`, `oneline` | Reflog walking, arbitrary formats, unsafe revisions, unsafe pathspecs. | `max_log_count`, `max_stdout_bytes`, `max_stderr_bytes`, revision/pathspec caps. | Read if enabled | 3 | None intended. |
| `shell.git_diff` | `read` | `worktree`, `staged`, `range`, `stat`, `name_only` | External diff, textconv, unsafe revisions, unsafe pathspecs. | `max_diff_bytes`, `max_stdout_bytes`, `max_stderr_bytes`, revision/pathspec caps. | Read if enabled | 4 | None intended. |
| `shell.git_show` | `read` | `summary`, `stat`, `patch` | Broad object reads, arbitrary formats, unsafe revisions, unsafe pathspecs. | `max_diff_bytes`, `max_stdout_bytes`, `max_stderr_bytes`, revision/pathspec caps. | Read if enabled | 4 | None intended. |
| `shell.git_blame` | `read` | Bounded line range for one repo path. | External contents, textconv, submodule recursion, unsafe paths. | Line range, path, `max_stdout_bytes`, and `max_stderr_bytes` caps. | Read if enabled | 4 | None intended. |
| `shell.git_grep` | `read` | Bounded repository search. | Pager use, `--no-index`, submodule recursion, unsafe patterns or paths. | `max_grep_matches`, pattern/path caps, `max_stdout_bytes`, `max_stderr_bytes`. | Read if enabled | 4 | None intended. |
| `shell.git_stash_list`, `shell.git_stash_show` | `read` | Bounded stash listing, stat, or patch display. | Reflog walking outside typed stash forms, external diff, textconv. | `max_log_count`, `max_diff_bytes`, `max_stdout_bytes`, `max_stderr_bytes`. | Read if enabled | 4 | None intended. |
| `shell.git_add`, `shell.git_restore`, `shell.git_checkout`, `shell.git_switch`, `shell.git_reset`, `shell.git_rm`, `shell.git_mv`, `shell.git_stash_push`, `shell.git_stash_apply` | `worktree` | Typed local working-tree/index forms. | Hooks, prompts, network, unsafe refs/pathspecs, unsupported destructive reset forms without history capability. | Pathspec/revision caps, commit-message caps where used, stdout/stderr caps. | Capability gated | 5 | Local files and index can change. |
| `shell.git_commit`, branch/tag mutation, `shell.git_merge`, `shell.git_rebase`, `shell.git_cherry_pick`, `shell.git_revert`, `shell.git_reset`, `shell.git_clean`, stash pop/drop | `history` | Typed history/ref forms. | Editor, signing, hooks, prompts, unsafe refs, unsupported destructive forms without confirmations. | Revision/pathspec caps, commit-message caps, stdout/stderr caps. | Capability gated | 6 | Commits, refs, working tree, index, and destructive history can change. |
| `shell.git_fetch`, `shell.git_pull`, `shell.git_push`, `shell.git_clone`, `shell.git_remote_*`, `shell.git_submodule_update` | `remote` | Typed remote/ref forms. | Disallowed protocols/hosts, credentials by default, force/mirror/prune/custom helpers, unsafe refspecs, submodule update unless explicitly allowed. | Refspec, URL, stdout/stderr, timeout, and path caps. | Remote-policy gated | 7 | Network, remote state, local remote config, and for pull/submodule local state can change. |

Display projections include the Git action, target, cwd, repository root,
mode, path count, caps, status, truncation, redacted display argv, and audit
metadata keys. Policy denials are returned as tool results and are intended to
be actionable, for example:

```text
shell.git_commit requires capability history; configured capabilities: read.
```

Common failure modes:

| Failure | Result |
| --- | --- |
| Git executable is unavailable | `command_unavailable` result; install Git or choose a shell backend image/profile that includes it. |
| `cwd` is not a repository | `repo_not_found`; set `workspace_root` and `cwd` to an existing repository or use `shell.git_clone` with a remote profile. |
| Tool not enabled | `tool.disabled`/strict `flow.tool_disabled`; enable the exact `shell.git_*` tool and configure matching capability. |
| Capability missing | `capability_required`; add the required capability only if the workflow is allowed to perform that class of action. |
| Path outside repository or denied pathspec | `pathspec_denied` or repository-boundary denial; use repo-relative paths inside `workspace_root`. |
| Revision rejected or not found | `revision_denied`, `revision_not_found`, or `ambiguous_revision`; use bounded ref names, `HEAD`, or validated commit ids. |
| Remote protocol or host denied | `remote_protocol_denied` or `remote_host_denied`; add trusted protocol and host allowlists. |
| Credential-bearing URL denied | `credential_denied`; remove credentials or enable explicit credential policy through trusted settings. |
| Timeout | `timeout`; increase `max_timeout_seconds` and per-call `timeout_seconds` only for trusted workloads. |
| Output truncated | Successful or failed result with truncation metadata; narrow paths/modes or raise output caps deliberately. |

## Database Tools

Database tools share configured SQLAlchemy settings. Keep database agents
read-only unless the workflow explicitly requires mutation.

```toml
[tool]
enable = ["database"]

[tool.database]
dsn = "postgresql+asyncpg://user:password@localhost:5432/app"
read_only = true
allowed_commands = "select"
```

A typical data agent should inspect tables and relationships before running
SQL. Use `--tools-confirm` when connecting an agent to production data.

For production read-only agents, prefer explicit database tools such as
`database.tables`, `database.inspect`, `database.relationships`,
`database.sample`, `database.plan`, and `database.run` instead of enabling the
whole `database` namespace. Enabling `database` also exposes operational tools
such as `database.kill`; SQL `allowed_commands` constrains SQL execution but
does not make operational tools harmless.

## Browser Tools

`browser.open` renders a page and returns Markdown. It can optionally search
the rendered content before returning it to reduce context size.

```sh
echo "Summarize the latest release page." \
  | avalan agent run \
      --engine-uri "ai://env:OPENAI_API_KEY@openai/gpt-4o-mini" \
      --tool "browser.open" \
      --tool-browser-search \
      --tool-browser-search-context 10
```

Browser output becomes model context. Be careful with authenticated pages,
internal systems, and large pages.

## Memory Tools

Memory tools are read/list oriented:

- `memory.message.read(search)` searches prior user messages.
- `memory.read(namespace, search)` retrieves permanent memory partitions.
- `memory.list(namespace)` lists stored memory entries.
- `memory.stores()` lists configured stores.

Use [MEMORIES.md](MEMORIES.md) for indexing, namespaces, and storage setup.

## Search Strategy

Search in Avalan is a choice of retrieval surface:

| Surface | Use |
| --- | --- |
| `browser.open` | Retrieve and search known URLs. |
| `shell.rg` | Search workspace files. |
| `memory.message.read` | Search prior user messages. |
| `memory.read` | Search indexed permanent memory. |
| `database.run` or `database.sample` | Search structured data. |
| `mcp.call` | Call an external web or enterprise search service. |
| `a2a.call` | Delegate research to another agent. |

For open-ended internet search, prefer a real search provider exposed through
MCP or a specialist A2A research agent.

## Custom Tools

Custom tools subclass `Tool`. Avalan derives tool schemas from type hints and
docstrings, excluding implicit `context` parameters.

```python
from avalan.tool import Tool


class LookupCustomerTool(Tool):
    """Look up a customer by email address.

    Args:
        email: Customer email address.

    Returns:
        Customer profile fields available to the agent.
    """

    async def __call__(self, email: str) -> dict[str, str]:
        assert email
        return {"email": email, "tier": "enterprise"}
```

Keep docstrings accurate. Agents use them when selecting tools.

## Reasoning Models

Reasoning models can emit hidden or visible thinking content. Avalan can parse
reasoning tags, display reasoning, start generation inside a thinking block,
limit reasoning token output, or request a provider-generated reasoning
summary from an adapter that explicitly supports it.

```sh
echo "What is (4 + 6) and then that result times 5, divided by 2?" \
  | avalan model run "ai://local/openai/gpt-oss-20b" \
      --backend mlx \
      --max-new-tokens 1024 \
      --display-reasoning
```

Useful controls:

- `--start-thinking` when a model assumes reasoning starts immediately.
- `--reasoning-tag think` or `--reasoning-tag channel` for parser mode.
- `--reasoning-effort none|minimal|low|medium|high|xhigh|max` for providers
  that support it.
- `--reasoning-summary auto|concise|detailed` for an explicitly supported
  provider-generated summary. Agent runs also accept the alias
  `--run-reasoning-summary`.
- `--reasoning-max-new-tokens` and `--reasoning-stop-on-max-new-tokens` to
  bound long reasoning traces.
- `--no-reasoning` when reasoning parsing should be disabled.

The summary request and `--display-reasoning` are independent. Requesting a
summary does not display it, and displaying reasoning does not request a
summary. Basic and Fancy hide reasoning by default; statistics alone do not
reveal it. In a non-interactive run, explicitly displayed reasoning is written
to stderr while the final answer stays on stdout. `--quiet` overrides even an
explicit `--display-reasoning`, suppresses diagnostics and recording, and
leaves answer-only stdout; it does not cancel the summary request.

Avalan keeps several concepts deliberately separate:

- native reasoning text is typed `native_text`;
- provider-generated summaries are typed `summary` and may have multiple
  ordered parts;
- encrypted OpenAI reasoning is opaque `store=false` replay state;
- assistant commentary is not synthesized by this feature; and
- tool calls, results, and narration remain tool lifecycle data.

Raw OpenAI reasoning tokens are not exposed. Summary text remains private and
is excluded from answer text, tool arguments, memory, and generic telemetry.
An explicit unsupported summary fails before provider dispatch instead of
falling back to native reasoning. Provider `reasoning_tokens` usage is token
accounting, not a summary part, chunk, or character count. See
[MODELS.md](MODELS.md#reasoning-controls) for SDK, TOML, CLI, and Responses
request examples.

## ReACT and Tool Formats

ReACT interleaves model reasoning and tool use. Avalan supports multiple tool
formats, including `json`, `react`, `bracket`, `openai`, `harmony`, and
`dsml`.

```sh
echo "Use the page to explain what avalan does." \
  | avalan agent run \
      --engine-uri "NousResearch/Hermes-3-Llama-3.1-8B" \
      --backend mlx \
      --tool-format react \
      --tool "browser.open" \
      --maximum-tool-cycles 4 \
      --display-tools
```

Use the format expected by the model family. For example, OpenAI GPT-OSS style
local runs often use `harmony`, while DS4 native tool calls use `dsml`.

## Safety and Control

- Expose only the tools needed for the task.
- Provider-native inline compaction is optional agent-run state, not a local
  summary. Keep its encrypted provider item opaque: do not inspect, print, or
  log it. It continues provider state across tool cycles only on the exact
  supported Responses transports; unsupported endpoints fail closed. Configure
  it with `[run.compaction]`, `--run-compaction`, or typed
  `InlineCompaction`; see [MODELS.md](MODELS.md#provider-native-inline-compaction-for-agent-runs).
- Use `--tools-confirm` for tools that can mutate state, query sensitive data,
  browse authenticated sessions, call remote services, or spend money.
- Set `--maximum-tool-cycles N` to cap model/tool loops, or use
  `--maximum-tool-cycles unlimited` to remove only the numeric cycle cap.
- Repeated same-name/same-argument tool calls execute by default. Use
  `--block-repeated-tool-calls` to restore repeated-call and duplicate
  observation guards.
- Prefer read-only database settings and narrow `allowed_commands`.
- For read-only database agents, enable explicit database tools and exclude
  `database.kill`.
- Scope shell tools to a trusted `workspace_root`; opt into media tools,
  absolute paths, symlinks, hidden files, and executable paths deliberately.
- Treat read-only shell Git output as sensitive repository data, and keep Git
  capabilities, command allowlists, remote allowlists, and output caps narrow.
- Treat MCP and A2A endpoints as network trust boundaries; pin or allowlist
  remote `uri` and `name` values in code for production agents.
- Log tool events safely. Avoid storing secrets, raw file bytes, or sensitive
  tool arguments in production logs.

## Choosing the Boundary

- Use a tool for one capability.
- Use MCP when that capability is hosted as a remote tool server.
- Use A2A when the remote capability is a full agent with status and artifacts.
- Use an agent when the model needs instructions, tools, memory, and serving.
- Use a flow when deterministic orchestration or branching matters.
- Use a task when work needs contracts, file delivery, queueing, storage, or
  durable status.

## Related Documentation

- [AGENT_GUIDE.md](AGENT_GUIDE.md) - Agent configuration and serving.
- [MEMORIES.md](MEMORIES.md) - Memory tools and retrieval.
- [FLOWS.md](FLOWS.md) - Tool calls inside multi-step workflows.
- [TASKS.md](TASKS.md) - Durable task execution.
- [CLI.md](CLI.md) - Complete CLI flags.
