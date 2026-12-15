import { cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { McpServer } from "@agentclientprotocol/sdk/unstable";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import { ToolCallId } from "@deepseek-ai/dsh-llm";
import { SessionId } from "@deepseek-ai/dsh-session";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mountMcpServers, parseMcpServers, sameMcpServers } from "../src/mcp_servers.ts";
import { createInitializeResponse } from "../src/protocol.ts";
import { bootRuntime } from "../src/runtime.ts";
import { connectDurableSessionAgent } from "../src/server.ts";
import { DurableSessionAgent } from "../src/sessions.ts";
import { createMemorySubagentBindingStore } from "../src/subagent_bindings.ts";
import { startMcpHttpFixture, type McpHttpFixture } from "./fixtures/mcp_http_server.ts";

const TOOL = "mcp__sesori__secret_word";
const cleanups: (() => Promise<void>)[] = [];
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
  vi.restoreAllMocks();
});

function http(args: { url: string; token: string; name?: string }): McpServer {
  return {
    type: "http",
    name: args.name ?? "sesori",
    url: args.url,
    headers: [{ name: "Authorization", value: `Bearer ${args.token}` }],
  };
}

describe("parseMcpServers", () => {
  const cwd = "/work/project";

  it("maps http entries to streamable-http with a header dictionary", () => {
    expect(
      parseMcpServers({
        cwd,
        mcpServers: [
          {
            type: "http",
            name: "sesori",
            url: "http://127.0.0.1:4000/mcp",
            headers: [
              { name: "Authorization", value: "Bearer secret-token" },
              { name: "X-Extra", value: "1" },
            ],
          },
        ],
      }),
    ).toEqual([
      {
        transport: "streamable-http",
        serverName: "sesori",
        url: "http://127.0.0.1:4000/mcp",
        headers: { Authorization: "Bearer secret-token", "X-Extra": "1" },
      },
    ]);
  });

  it("maps stdio entries, with or without a type, using the session cwd", () => {
    const stdio = { name: "local", command: "/usr/bin/tool", args: ["--serve"], env: [{ name: "TOKEN", value: "v" }] };
    const expected = {
      transport: "stdio",
      serverName: "local",
      command: "/usr/bin/tool",
      args: ["--serve"],
      env: { TOKEN: "v" },
      cwd,
    };
    expect(parseMcpServers({ cwd, mcpServers: [stdio] })).toEqual([expected]);
    expect(parseMcpServers({ cwd, mcpServers: [{ ...stdio, type: "stdio" }] })).toEqual([expected]);
    expect(parseMcpServers({ cwd, mcpServers: [] })).toEqual([]);
  });

  it.each([
    ["sse", [{ type: "sse", name: "s", url: "http://127.0.0.1/mcp", headers: [] }], "SSE MCP servers are not supported"],
    ["acp", [{ type: "acp", name: "s", serverId: "x" }], "unsupported MCP server transport"],
    ["a bad name", [{ type: "http", name: "has space", url: "http://127.0.0.1/mcp", headers: [] }], "name must match"],
    ["a long name", [{ type: "http", name: "x".repeat(33), url: "http://127.0.0.1/mcp", headers: [] }], "name must match"],
    [
      "duplicate names",
      [
        { type: "http", name: "sesori", url: "http://127.0.0.1/a", headers: [] },
        { name: "sesori", command: "/bin/x", args: [], env: [] },
      ],
      "duplicate MCP server name",
    ],
    ["a non-http url", [{ type: "http", name: "s", url: "file:///etc/passwd", headers: [] }], "http or https"],
    ["an invalid url", [{ type: "http", name: "s", url: "not a url", headers: [] }], "not a valid URL"],
    ["an oversized url", [{ type: "http", name: "s", url: `http://h/${"a".repeat(5000)}`, headers: [] }], "bounded"],
    ["an empty command", [{ name: "s", command: "", args: [], env: [] }], "command"],
    ["non-string args", [{ name: "s", command: "/bin/x", args: [1], env: [] }], "args"],
    ["null args", [{ name: "s", command: "/bin/x", args: null, env: [] }], "args"],
    ["null env", [{ name: "s", command: "/bin/x", args: [], env: null }], "env"],
  ])("rejects %s", (_label, mcpServers, message) => {
    expect(() => parseMcpServers({ cwd, mcpServers })).toThrow(message);
  });

  it("rejects bad or duplicate headers and env entries without echoing their values", () => {
    const secret = "Bearer very-secret-value";
    const cases: unknown[] = [
      { type: "http", name: "s", url: "http://h/mcp", headers: [{ name: "Bad Header", value: secret }] },
      {
        type: "http",
        name: "s",
        url: "http://h/mcp",
        headers: [
          { name: "Authorization", value: secret },
          { name: "authorization", value: secret },
        ],
      },
      { type: "http", name: "s", url: "http://h/mcp", headers: [{ name: "X", value: `${secret}\0` }] },
      { type: "http", name: "s", url: "http://h/mcp", headers: [{ name: "X", value: `${secret}\r\nX-Injected: 1` }] },
      { type: "http", name: "s", url: "http://h/mcp", headers: [{ name: "X", value: `${secret}\u0001` }] },
      { name: "s", command: "/bin/x", args: [], env: [{ name: "1BAD", value: secret }] },
      { type: "http", name: "s", url: "http://h/mcp", headers: Array.from({ length: 65 }, () => ({ name: "X", value: secret })) },
    ];
    for (const server of cases) {
      let error: unknown;
      try {
        parseMcpServers({ cwd, mcpServers: [server] });
      } catch (caught) {
        error = caught;
      }
      expect(error).toBeDefined();
      expect(JSON.stringify(error)).not.toContain("very-secret-value");
      expect(String(error)).not.toContain("very-secret-value");
    }
  });

  it("rolls back the clients that applied when another fails to mount", async () => {
    const disposed: string[] = [];
    const fiber = (name: string, outcome: Promise<void>) =>
      Object.assign(outcome.then(() => undefined), { dispose: async () => void disposed.push(name) });
    const agentContext = {
      plugin: (_plugin: unknown, config: { serverName: string }) =>
        fiber(config.serverName, config.serverName === "bad" ? Promise.reject(new Error("mount failed")) : Promise.resolve()),
    } as unknown as Context;
    const servers = parseMcpServers({
      cwd,
      mcpServers: [
        { type: "http", name: "good", url: "http://h/mcp", headers: [] },
        { type: "http", name: "bad", url: "http://h/mcp", headers: [] },
      ],
    });
    await expect(mountMcpServers({ agentContext, servers })).rejects.toThrow("mount failed");
    expect(disposed.sort()).toEqual(["bad", "good"]);

    // A client that throws before returning its fiber still rolls back the ones before it.
    disposed.length = 0;
    const throwing = {
      plugin: (_plugin: unknown, config: { serverName: string }) => {
        if (config.serverName === "bad") throw new Error("plugin threw");
        return fiber(config.serverName, Promise.resolve());
      },
    } as unknown as Context;
    await expect(mountMcpServers({ agentContext: throwing, servers })).rejects.toThrow("plugin threw");
    expect(disposed).toEqual(["good"]);
  });

  it("treats header or env order as the same configuration", () => {
    const a = parseMcpServers({ cwd, mcpServers: [{ type: "http", name: "s", url: "http://h/mcp", headers: [
      { name: "A", value: "1" }, { name: "B", value: "2" },
    ] }] });
    const b = parseMcpServers({ cwd, mcpServers: [{ type: "http", name: "s", url: "http://h/mcp", headers: [
      { name: "B", value: "2" }, { name: "A", value: "1" },
    ] }] });
    const c = parseMcpServers({ cwd, mcpServers: [{ type: "http", name: "s", url: "http://h/mcp", headers: [
      { name: "A", value: "1" }, { name: "B", value: "3" },
    ] }] });
    expect(sameMcpServers(a, b)).toBe(true);
    expect(sameMcpServers(a, c)).toBe(false);
    const stdio = (env: { name: string; value: string }[]) =>
      parseMcpServers({ cwd, mcpServers: [{ name: "s", command: "/bin/x", args: [], env }] });
    expect(sameMcpServers(stdio([{ name: "A", value: "1" }, { name: "B", value: "2" }]), stdio([{ name: "B", value: "2" }, { name: "A", value: "1" }]))).toBe(true);
    expect(sameMcpServers(stdio([{ name: "A", value: "1" }]), stdio([{ name: "A", value: "2" }]))).toBe(false);
  });

  it("caps the number of servers", () => {
    const many = Array.from({ length: 33 }, (_, index) => ({ name: `s${index}`, command: "/bin/x", args: [], env: [] }));
    expect(() => parseMcpServers({ cwd, mcpServers: many })).toThrow("bounded list");
  });
});

it("advertises http MCP servers but not SSE", () => {
  expect(createInitializeResponse().agentCapabilities?.mcpCapabilities).toEqual({ http: true, sse: false });
});

function logText(arg: unknown): string {
  if (arg instanceof Error) return `${arg.message} ${arg.stack ?? ""} ${logText(arg.cause)}`;
  if (typeof arg === "string") return arg;
  try {
    return JSON.stringify(arg) ?? String(arg);
  } catch {
    return String(arg);
  }
}

async function harness() {
  const dir = await mkdtemp(join(tmpdir(), "mcp-servers-"));
  const home = join(dir, "home");
  const project = join(dir, "project");
  // A workspace root apart from the session cwd, so a server launched in the wrong folder shows.
  const workspace = join(dir, "workspace");
  await cp(new URL("./fixtures/dsh-home", import.meta.url), home, { recursive: true });
  await mkdir(project);
  await mkdir(workspace);
  const previous = process.env.DSH_HOME;
  process.env.DSH_HOME = home;
  cleanups.push(async () => {
    if (previous === undefined) delete process.env.DSH_HOME;
    else process.env.DSH_HOME = previous;
    await rm(dir, { recursive: true, force: true });
  });
  const context = await bootRuntime({ stateDir: join(dir, "state"), workspaceRoot: workspace });
  const diagnostics: string[] = [];
  // Everything the DeepSeek runtime logs too, so token checks cover the MCP client's own logs.
  context.logger.exporter({
    levels: { base: 3 },
    export: (message) => diagnostics.push(message.args.map(logText).join(" ")),
  });
  let input!: ReadableStreamDefaultController<never>;
  const { agent: adapter } = connectDurableSessionAgent({
    createAgent: (client) =>
      new DurableSessionAgent({
        context,
        connection: client,
        diagnostics: { write: (message) => diagnostics.push(message) },
        bindings: createMemorySubagentBindingStore(),
      }),
    stream: {
      readable: new ReadableStream({ start(controller) { input = controller; } }),
      writable: new WritableStream(),
    },
  });
  // No model runs here: every agent step parks until it is cancelled.
  context.on("agent/pre-step", async ({ signal }) => {
    if (!signal.aborted) await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
    throw signal.reason;
  });
  cleanups.push(async () => {
    input.close();
    await adapter.dispose();
    await context.fiber.dispose();
  });
  const agentOf = (sessionId: string): Agent => {
    const agent = context.agents.get(SessionId(sessionId));
    if (agent === undefined) throw new Error(`session ${sessionId} is not live`);
    return agent;
  };
  const call = async (agent: Agent, name = TOOL) => {
    const batch = await context.tools.execute({
      agent,
      signal: new AbortController().signal,
      calls: [{ type: "tool-call", id: ToolCallId(crypto.randomUUID()), name, arguments: "{}" }],
    });
    return JSON.stringify(batch.results[0]?.result);
  };
  return { context, adapter, project, diagnostics, agentOf, call };
}

async function fixture(args: Parameters<typeof startMcpHttpFixture>[0]): Promise<McpHttpFixture> {
  const server = await startMcpHttpFixture(args);
  cleanups.push(() => server.close());
  return server;
}

const callsWith = (server: McpHttpFixture, token: string) =>
  server.requests.filter((request) => request.method === "tools/call" && request.authorization === `Bearer ${token}`).length;

describe("session-scoped MCP servers", () => {
  it("lets concurrent sessions each mount their own `sesori` server without colliding", async () => {
    const h = await harness();
    const alpha = await fixture({ secret: "ALPHA-7731", tokens: ["token-a"] });
    const bravo = await fixture({ secret: "BRAVO-4410", tokens: ["token-b"] });
    const [a, b] = await Promise.all([
      h.adapter.newSession({ cwd: h.project, mcpServers: [http({ url: alpha.url, token: "token-a" })] }),
      h.adapter.newSession({ cwd: h.project, mcpServers: [http({ url: bravo.url, token: "token-b" })] }),
    ]);
    const plain = await h.adapter.newSession({ cwd: h.project, mcpServers: [] });

    expect(h.context.tools.get(TOOL, h.agentOf(a.sessionId))).toBeDefined();
    expect(h.context.tools.get(TOOL, h.agentOf(b.sessionId))).toBeDefined();
    expect(h.context.tools.get(TOOL, h.agentOf(plain.sessionId))).toBeUndefined();
    expect(h.context.tools.get(TOOL)).toBeUndefined();

    expect(await h.call(h.agentOf(a.sessionId))).toContain("ALPHA-7731");
    expect(await h.call(h.agentOf(b.sessionId))).toContain("BRAVO-4410");
    expect(callsWith(alpha, "token-a")).toBe(1);
    expect(callsWith(bravo, "token-b")).toBe(1);
    expect([...alpha.requests, ...bravo.requests].every((request) => request.authorization !== undefined)).toBe(true);

    // Closing one session tears down only its own connection.
    await expect.poll(() => alpha.openStreams()).toBe(1);
    await h.adapter.closeSession({ sessionId: a.sessionId });
    await expect.poll(() => alpha.openStreams()).toBe(0);
    expect(bravo.openStreams()).toBe(1);
    expect(await h.call(h.agentOf(b.sessionId))).toContain("BRAVO-4410");
    expect(callsWith(bravo, "token-b")).toBe(2);
    expect(h.diagnostics.join("")).not.toContain("token-");
  });

  it("reconnects with the fresh token on session/load, both after close and while resident", async () => {
    const h = await harness();
    const server = await fixture({ secret: "SECRET", tokens: ["old-token", "new-token", "newest-token"] });
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: [http({ url: server.url, token: "old-token" })] });
    expect(await h.call(h.agentOf(sessionId))).toContain("SECRET");

    // Resident load with a rotated token remounts in place.
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [http({ url: server.url, token: "new-token" })] });
    expect(await h.call(h.agentOf(sessionId))).toContain("SECRET");
    expect(callsWith(server, "new-token")).toBe(1);
    await expect.poll(() => server.openStreams()).toBe(1);

    // An identical list still restarts the client, so one that gave up reconnecting gets its tools back.
    const initializes = server.requests.filter((request) => request.method === "initialize").length;
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [http({ url: server.url, token: "new-token" })] });
    expect(server.requests.filter((request) => request.method === "initialize").length).toBe(initializes + 1);
    expect(await h.call(h.agentOf(sessionId))).toContain("SECRET");
    await expect.poll(() => server.openStreams()).toBe(1);

    // A load after close rebuilds the Agent with the list it is given.
    await h.adapter.closeSession({ sessionId });
    await expect.poll(() => server.openStreams()).toBe(0);
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [http({ url: server.url, token: "newest-token" })] });
    expect(await h.call(h.agentOf(sessionId))).toContain("SECRET");
    expect(callsWith(server, "newest-token")).toBe(1);
    expect(callsWith(server, "old-token")).toBe(1);
    expect(callsWith(server, "new-token")).toBe(2);

    // Loading without servers removes the tools.
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [] });
    expect(h.context.tools.get(TOOL, h.agentOf(sessionId))).toBeUndefined();
    await expect.poll(() => server.openStreams()).toBe(0);
  });

  it("lets delegated sub-agents use the session's MCP tools", async () => {
    const h = await harness();
    const server = await fixture({ secret: "PARENT-SECRET", tokens: ["parent-token", "rotated-token"] });
    const { sessionId } = await h.adapter.newSession({
      cwd: h.project,
      mcpServers: [http({ url: server.url, token: "parent-token" })],
    });
    const root = h.agentOf(sessionId);
    const started: SessionId[] = [];
    h.context.on("subagent/start", ({ id }) => {
      started.push(id);
    });
    const controller = new AbortController();
    const launched = await h.context.tools.execute({
      agent: root,
      signal: controller.signal,
      calls: [{
        type: "tool-call",
        id: ToolCallId(crypto.randomUUID()),
        name: "subagent",
        arguments: JSON.stringify({ description: "child", prompt: "wait" }),
      }],
    });
    expect(launched.results[0]?.result.isError).not.toBe(true);
    const childId = started.at(-1);
    if (childId === undefined) throw new Error("the delegation started no child");
    const child = h.agentOf(String(childId));

    // Deliberate: the child inherits its parent's scoped MCP registrations and calls the same server.
    expect(h.context.tools.get(TOOL, child)).toBeDefined();
    expect(await h.call(child)).toContain("PARENT-SECRET");
    expect(callsWith(server, "parent-token")).toBe(1);

    // A rotated token is refused while the child is mid-turn, so no tool call loses its connection,
    // and an unchanged list leaves the running child's connection alone.
    const rotated = [http({ url: server.url, token: "rotated-token" })];
    await expect(h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: rotated })).rejects.toThrow("sub-agent is running");
    const initializes = server.requests.filter((request) => request.method === "initialize").length;
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [http({ url: server.url, token: "parent-token" })] });
    expect(server.requests.filter((request) => request.method === "initialize").length).toBe(initializes + 1);
    expect(await h.call(child)).toContain("PARENT-SECRET");

    // Stopping the tree disposes the child, which closes its connection and drops it from the remount set.
    await h.adapter.extMethod("deepseek/session/stop", { kind: "session", sessionId });
    await expect.poll(() => h.context.agents.get(childId)).toBeUndefined();
    await expect.poll(() => server.openStreams()).toBe(1);
    await h.adapter.extMethod("deepseek/session/stop", { kind: "session", sessionId });
  });

  it("counts a sub-agent started before the first server when a load adds one", async () => {
    const h = await harness();
    const server = await fixture({ secret: "LATE-SECRET", tokens: ["late-token"] });
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: [] });
    const root = h.agentOf(sessionId);
    const started: SessionId[] = [];
    h.context.on("subagent/start", ({ id }) => {
      started.push(id);
    });
    await h.context.tools.execute({
      agent: root,
      signal: new AbortController().signal,
      calls: [{
        type: "tool-call",
        id: ToolCallId(crypto.randomUUID()),
        name: "subagent",
        arguments: JSON.stringify({ description: "child", prompt: "wait" }),
      }],
    });
    const childId = started.at(-1);
    if (childId === undefined) throw new Error("the delegation started no child");
    const servers = [http({ url: server.url, token: "late-token" })];

    // The child is part of the tree even with nothing inherited, so it is not silently left without the tools.
    await expect(h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: servers })).rejects.toThrow("sub-agent is running");
    expect(h.context.tools.get(TOOL, root)).toBeUndefined();

    await h.adapter.extMethod("deepseek/session/stop", { kind: "session", sessionId });
    await expect.poll(() => h.context.agents.get(childId)).toBeUndefined();
    // The child's end wakes the root; stop that turn too.
    await h.adapter.extMethod("deepseek/session/stop", { kind: "session", sessionId });
    await expect.poll(() => root.status).toBe("idle");
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: servers });
    expect(await h.call(root)).toContain("LATE-SECRET");
  });

  // Since DeepSeek Harness 0.3.0 a batch resolves its tool entries before `tools/execute`, so a call that starts
  // while the old client is gone can no longer reach the new one. The gate still keeps it off the closing connection.
  it("holds a tool call that starts during a remount until the new client is up, then fails it cleanly", async () => {
    const h = await harness();
    let hold: PromiseWithResolvers<void> | undefined;
    const server = await fixture({
      secret: "HELD-SECRET",
      tokens: ["held-token"],
      beforeInitialize: () => hold?.promise ?? Promise.resolve(),
    });
    const servers = [http({ url: server.url, token: "held-token" })];
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: servers });
    const root = h.agentOf(sessionId);
    expect(await h.call(root)).toContain("HELD-SECRET");

    const initializes = () => server.requests.filter((request) => request.method === "initialize");
    const before = initializes().length;
    hold = Promise.withResolvers<void>();
    const load = h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: servers });
    // The old client is closed and the new one is waiting on `initialize`.
    await expect.poll(() => initializes().length).toBe(before + 1);
    let answered = false;
    const call = h.call(root).then((result) => {
      answered = true;
      return result;
    });
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(answered).toBe(false);

    hold.resolve();
    await load;
    expect(await call).toContain("UNKNOWN_TOOL");
    expect(await h.call(root)).toContain("HELD-SECRET");
    const calls = server.requests.filter((request) => request.method === "tools/call");
    expect(calls.at(-1)?.session).toBe(initializes().at(-1)?.session);
  });

  it("leaves nothing mounted when a remount fails, and a later load restores the tools", async () => {
    const h = await harness();
    const server = await fixture({ secret: "RETRY-SECRET", tokens: ["retry-token"] });
    const servers = [http({ url: server.url, token: "retry-token" })];
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: servers });
    const root = h.agentOf(sessionId);
    const plugin = root.ctx.plugin;
    root.ctx.plugin = (() => {
      throw new Error("mount refused");
    }) as typeof plugin;
    await expect(h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: servers })).rejects.toThrow();
    expect(h.context.tools.get(TOOL, root)).toBeUndefined();
    await expect.poll(() => server.openStreams()).toBe(0);

    root.ctx.plugin = plugin;
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: servers });
    expect(await h.call(root)).toContain("RETRY-SECRET");
  });

  it("keeps session/new working when a server is unreachable", async () => {
    const h = await harness();
    const gone = await startMcpHttpFixture({ secret: "unused", tokens: ["t"] });
    await gone.close();
    const { sessionId } = await h.adapter.newSession({
      cwd: h.project,
      mcpServers: [http({ url: gone.url, token: "unreachable-token" })],
    });
    expect(h.context.tools.get(TOOL, h.agentOf(sessionId))).toBeUndefined();
    // The sink holds the MCP client's own failure log, so the check below covers it.
    await expect.poll(() => h.diagnostics.some((line) => line.includes("connection attempt failed"))).toBe(true);
    expect(h.diagnostics.join("")).not.toContain("unreachable-token");
  });

  it("rejects invalid entries at session/new and session/load", async () => {
    const h = await harness();
    const sse = { type: "sse", name: "sesori", url: "http://127.0.0.1/mcp", headers: [] } as McpServer;
    await expect(h.adapter.newSession({ cwd: h.project, mcpServers: [sse] })).rejects.toThrow();
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: [] });
    await expect(
      h.adapter.loadSession({
        sessionId,
        cwd: h.project,
        mcpServers: [
          http({ url: "http://127.0.0.1/a", token: "x" }),
          http({ url: "http://127.0.0.1/b", token: "y" }),
        ],
      }),
    ).rejects.toThrow();
  });

  it("mounts stdio servers in the session cwd with their env", async () => {
    const h = await harness();
    const stdio = {
      name: "sesori",
      command: process.execPath,
      args: [fileURLToPath(new URL("./fixtures/mcp_stdio_server.mjs", import.meta.url))],
      env: [{ name: "FIXTURE_SECRET", value: "STDIO-SECRET" }],
    };
    const { sessionId } = await h.adapter.newSession({ cwd: h.project, mcpServers: [stdio] });
    const output = await h.call(h.agentOf(sessionId));
    expect(output).toContain("STDIO-SECRET");
    // The output is JSON, so Windows path separators arrive escaped.
    const cwdTail = join(basename(dirname(h.project)), basename(h.project));
    expect(output).toContain(JSON.stringify(cwdTail).slice(1, -1));

    // The server process exits when a reload replaces it and when the session closes.
    const pidOf = (text: string) => Number(/pid=(\d+)/u.exec(text)?.[1]);
    const alive = (pid: number) => {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    };
    const first = pidOf(output);
    await h.adapter.loadSession({ sessionId, cwd: h.project, mcpServers: [stdio] });
    await expect.poll(() => alive(first)).toBe(false);
    const second = pidOf(await h.call(h.agentOf(sessionId)));
    expect(second).not.toBe(first);
    await h.adapter.closeSession({ sessionId });
    await expect.poll(() => alive(second)).toBe(false);
  });
});
