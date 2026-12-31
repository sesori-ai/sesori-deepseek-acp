import type { SessionNotification } from "@agentclientprotocol/sdk/unstable";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent, AgentHandle, AgentOptions, ModelSelection } from "@deepseek-ai/dsh-agent";
import { CommandId } from "@deepseek-ai/dsh-commands";
import { LlmAttemptId, type StreamChunk } from "@deepseek-ai/dsh-llm";
import { approveEscalation } from "@deepseek-ai/dsh-sandbox";
import {
  SESSION_FORMAT_VERSION,
  SessionId,
  SessionLogOffset,
  type SessionEvent,
  type SessionHeader,
} from "@deepseek-ai/dsh-session";
import { describe, expect, it, vi } from "vitest";
import { DurableSessionAgent, sandboxEscalation, type AcpClientConnection } from "../src/sessions.ts";
import { createMemorySubagentBindingStore, type SubagentBindingStore } from "../src/subagent_bindings.ts";

interface SessionServices {
  context: Context;
  headers: SessionHeader[];
  inspections: Map<string, { meta: SessionHeader; events: readonly SessionEvent[] }>;
  live: Map<string, AgentHandle>;
  create: ReturnType<typeof vi.fn>;
  resume: ReturnType<typeof vi.fn>;
  flush: ReturnType<typeof vi.fn>;
  drainDescendants: ReturnType<typeof vi.fn>;
  observe: ReturnType<typeof vi.fn>;
  updates: SessionNotification[];
  diagnostics: string[];
  extNotifications: { method: string; params: Record<string, unknown> }[];
  requestPermission: ReturnType<typeof vi.fn>;
  extensionRequest: ReturnType<typeof vi.fn>;
  extNotification: ReturnType<typeof vi.fn>;
  sessionUpdate: ReturnType<typeof vi.fn>;
  invoke(name: string, ...args: unknown[]): unknown;
  askQuestion(request: unknown): Promise<unknown>;
  contextServices: Map<string, unknown>;
  bindings: SubagentBindingStore;
  agent: DurableSessionAgent;
}

function header(args: { id: string; cwd: string; createdAt?: number }): SessionHeader {
  return {
    version: SESSION_FORMAT_VERSION,
    id: SessionId(args.id),
    cwd: args.cwd,
    createdAt: args.createdAt ?? 1,
    isSeeded: false,
  };
}

function events(): SessionEvent[] {
  return [
    {
      type: "user/message",
      seq: 0,
      time: 10,
      surfaceOp: "append",
      data: {
        id: "user-1",
        role: "user",
        source: { kind: "user" },
        content: [{ type: "text", text: "question" }],
      },
    },
    {
      type: "assistant/message",
      seq: 1,
      time: 20,
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "assistant-1",
          role: "assistant",
          source: { kind: "model", provider: "synthetic", model: "synthetic" },
          content: [
            { type: "reasoning", text: "thought" },
            { type: "text", text: "answer" },
          ],
        },
      },
    },
  ] as unknown as SessionEvent[];
}

function emitAssistantChunk(args: {
  state: SessionServices;
  agent: Agent;
  turn: number;
  step: number;
  chunk: StreamChunk;
  time?: number;
}): void {
  const attemptId = LlmAttemptId(`test-attempt-${crypto.randomUUID()}`);
  args.state.invoke("agent/assistant-stream", {
    agent: args.agent,
    frame: { type: "start", attemptId, revision: 1, turn: args.turn, step: args.step },
  });
  args.state.invoke("agent/assistant-stream", {
    agent: args.agent,
    frame: { type: "chunk", attemptId, revision: 1, index: 0, time: args.time ?? Date.now(), chunk: args.chunk },
  });
  args.state.invoke("agent/assistant-stream", {
    agent: args.agent,
    frame: { type: "end", attemptId, revision: 1, index: 1, outcome: { kind: "abandoned" } },
  });
}

function services(): SessionServices {
  const headers: SessionHeader[] = [];
  const inspections = new Map<string, { meta: SessionHeader; events: readonly SessionEvent[] }>();
  const live = new Map<string, AgentHandle>();
  const listeners = new Map<string, ((...args: never[]) => unknown)[]>();
  const contextServices = new Map<string, unknown>();
  let context: Context;
  const makeHandle = async (
    meta: SessionHeader,
    sessionEvents: readonly SessionEvent[],
    setup?: (context: Context, agent: Agent) => void | Promise<void>,
    options: AgentOptions = {},
  ): Promise<AgentHandle> => {
    const storedEvents = [...sessionEvents];
    // Like dsh's AgentModel: the latest recorded selection, else the route fallback.
    const recordedSelection = () =>
      storedEvents.findLast((event) => event.type === ("model/selection" as SessionEvent["type"]))?.data as
        | ModelSelection
        | undefined;
    const agent = {
      id: meta.id,
      model: {
        current: () =>
          recordedSelection() ??
          (options.provider !== undefined && options.model !== undefined
            ? {
                provider: options.provider,
                model: options.model,
                ...(options.reasoningEffort === undefined ? {} : { reasoningEffort: options.reasoningEffort }),
              }
            : undefined),
        select: vi.fn((selection: ModelSelection) => {
          agent.session.append("model/selection", { ...selection });
        }),
      },
      session: {
        id: meta.id,
        header: meta,
        inheritedEventCount: SessionLogOffset(0),
        events: storedEvents,
        isOwnSeq: () => true,
        requestHeader: () => undefined,
        append: (type: string, data: unknown) => {
          const event = { type, seq: storedEvents.length, time: Date.now(), data } as unknown as SessionEvent;
          storedEvents.push(event);
          (context as unknown as { __emit(name: string, ...args: unknown[]): void }).__emit("session/event", agent.session, event);
          return event;
        },
      },
      status: "idle",
      followup: vi.fn((message: unknown) => {
        for (const listener of listeners.get("agent/inbox/claimed") ?? []) listener({ agent, message, turn: 1 } as never);
      }),
      cancel: vi.fn(),
      whenIdle: vi.fn(async () => undefined),
    };
    const agentContext = Object.assign(Object.create(context), { agent });
    Object.assign(agent, { ctx: agentContext });
    await setup?.(agentContext as Context, agent as unknown as Agent);
    const handle = {
      agent,
      dispose: vi.fn(async () => {
        live.delete(String(meta.id));
      }),
    } as unknown as AgentHandle;
    live.set(String(meta.id), handle);
    return handle;
  };
  const create = vi.fn(async (options: {
    sessionId: string;
    meta: { cwd: string };
    agentOptions?: AgentOptions;
    setup?: (context: Context, agent: Agent) => void;
  }) => {
    return makeHandle(header({ id: options.sessionId, cwd: options.meta.cwd }), [], options.setup, options.agentOptions);
  });
  const resume = vi.fn(async (options: {
    resumeSessionId: string;
    agentOptions?: AgentOptions;
    setup?: (context: Context, agent: Agent) => void;
  }) => {
    const inspection = inspections.get(options.resumeSessionId);
    if (inspection === undefined) throw new Error("not found");
    return makeHandle(inspection.meta, inspection.events, options.setup, options.agentOptions);
  });
  const flush = vi.fn(async () => true);
  const drainDescendants = vi.fn(async () => undefined);
  const observe = vi.fn(async (id: string) => {
    // Live-preferred like the real query service: a resident session is read in place.
    const resident = (live.get(String(id))?.agent as { session?: { header: SessionHeader; events: SessionEvent[] } } | undefined)?.session;
    if (resident !== undefined) {
      return {
        source: "live" as const,
        header: resident.header,
        inheritedEventCount: SessionLogOffset(0),
        events: [...resident.events],
        cursor: -1 as const,
        retain: vi.fn(),
        [Symbol.dispose]: vi.fn(),
      };
    }
    const inspection = inspections.get(String(id));
    const meta = inspection?.meta ?? headers.find((candidate) => candidate.id === id);
    if (meta === undefined) {
      throw Object.assign(new Error("session not found"), { code: "SESSION_QUERY_SESSION_NOT_FOUND" });
    }
    return {
      source: "prepared" as const,
      header: meta,
      inheritedEventCount: SessionLogOffset(0),
      events: inspection?.events ?? [],
      cursor: -1 as const,
      retain: vi.fn(),
      [Symbol.dispose]: vi.fn(),
    };
  });
  context = {
    on: (name: string, listener: (...args: never[]) => unknown) => {
      listeners.set(name, [...(listeners.get(name) ?? []), listener]);
      return () => {
        listeners.set(name, (listeners.get(name) ?? []).filter((candidate) => candidate !== listener));
      };
    },
    agents: {
      create,
      resume,
      get: (id: string) => live.get(id)?.agent,
    },
    sessions: { flush },
    subagents: { drainDescendants },
    llm: {
      listProviders: () => [],
      listModels: async () => [],
      resolveModelInfo: async () => {
        throw new Error("model unavailable");
      },
    },
    agentDefaultModel: { currentSelection: () => ({ provider: "synthetic", model: "synthetic" }) },
    commands: { list: () => [], find: () => undefined },
    sessionTitle: {
      rename: (session: { append(type: string, data: unknown): unknown }, title: string) => {
        session.append("session/title", { title, messageSeqs: [], source: { kind: "user" } });
        return { title, seq: 0, updatedAt: Date.now() };
      },
    },
    sessionPersistence: {
      list: vi.fn(async () => headers.map((header) => ({ header, revision: "synthetic-revision" }))),
    },
    sessionQuery: { observeSession: observe },
    get: (name: string) => contextServices.get(name) ?? (context as unknown as Record<string, unknown>)[name],
    __emit: (name: string, ...args: unknown[]) => {
      for (const listener of listeners.get(name) ?? []) listener(...(args as never[]));
    },
  } as unknown as Context;
  const updates: SessionNotification[] = [];
  const extNotifications: { method: string; params: Record<string, unknown> }[] = [];
  const requestPermission = vi.fn(async () => ({ outcome: { outcome: "cancelled" } }));
  const extensionRequest = vi.fn(async () => ({ answers: [] }));
  const sessionUpdate = vi.fn(async (notification: SessionNotification) => {
    updates.push(notification);
  });
  const extNotification = vi.fn(async (method: string, params: Record<string, unknown>) => {
    extNotifications.push({ method, params });
  });
  const connection = {
    sessionUpdate,
    requestPermission,
    extMethod: extensionRequest,
    extNotification,
  } as unknown as AcpClientConnection;
  const diagnostics: string[] = [];
  const bindings = createMemorySubagentBindingStore();
  const agent = new DurableSessionAgent({
    context,
    connection,
    diagnostics: { write: (message) => diagnostics.push(message) },
    bindings,
  });
  return {
    context,
    headers,
    inspections,
    live,
    create,
    resume,
    flush,
    drainDescendants,
    observe,
    updates,
    diagnostics,
    extNotifications,
    requestPermission,
    extensionRequest,
    extNotification,
    sessionUpdate,
    invoke: (name, ...args) => listeners.get(name)?.at(-1)?.(...(args as never[])),
    askQuestion: (request) => {
      const answerer = listeners.get("user-questions/request")?.at(-1);
      if (answerer === undefined) throw new Error("question provider is unavailable");
      return Promise.resolve(answerer(request as never, (() => Promise.reject(new Error("no provider"))) as never));
    },
    contextServices,
    bindings,
    agent,
  };
}

describe("durable ACP sessions", () => {
  it("creates two independently owned sessions and closes without deleting persistence", async () => {
    const state = services();
    const first = await state.agent.newSession({ cwd: "/project-a", mcpServers: [] });
    const second = await state.agent.newSession({ cwd: "/project-b", mcpServers: [] });

    expect(first.sessionId).not.toBe(second.sessionId);
    expect(state.live.size).toBe(2);
    expect((await state.agent.listSessions({})).sessions).toEqual([]);

    await state.agent.closeSession({ sessionId: first.sessionId });
    await state.agent.closeSession({ sessionId: first.sessionId });
    expect(state.live.has(first.sessionId)).toBe(false);
    expect(state.live.has(second.sessionId)).toBe(true);
    expect(state.headers).toEqual([]);
    await state.agent.dispose();
    expect(state.live.size).toBe(0);
  });

  it("awaits native descendant drain before disposing a root handle", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const drained = Promise.withResolvers<void>();
    state.drainDescendants.mockReturnValueOnce(drained.promise);

    const closing = state.agent.closeSession({ sessionId: created.sessionId });
    await expect.poll(() => state.drainDescendants).toHaveBeenCalledWith([handle.agent]);
    expect(handle.dispose).not.toHaveBeenCalled();

    drained.resolve();
    await expect(closing).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledOnce();
  });

  it("keeps native descendant drain failures observable and retains the root for retry", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    state.drainDescendants.mockRejectedValueOnce(new Error("native drain sentinel"));

    await expect(state.agent.closeSession({ sessionId: created.sessionId })).rejects.toThrow(
      "unable to close DeepSeek session",
    );
    expect(handle.dispose).not.toHaveBeenCalled();
    expect(state.live.get(created.sessionId)).toBe(handle);
    expect(state.diagnostics.join("\n")).toContain("native drain sentinel");

    await expect(state.agent.closeSession({ sessionId: created.sessionId })).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledOnce();
  });

  it("retains ownership when close disposal fails so the caller can retry", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId);
    if (handle === undefined) throw new Error("test handle was not created");
    vi.mocked(handle.dispose).mockRejectedValueOnce(new Error("synthetic disposal failure"));

    await expect(state.agent.closeSession({ sessionId: created.sessionId })).rejects.toThrow(
      "unable to close DeepSeek session",
    );
    await expect(state.agent.closeSession({ sessionId: created.sessionId })).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledTimes(2);
    expect(state.live.has(created.sessionId)).toBe(false);
  });

  it("rejects close after owner disposal", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId);
    if (handle === undefined) throw new Error("test handle was not created");

    await state.agent.dispose();

    expect(() => state.agent.closeSession({ sessionId: created.sessionId })).toThrow(
      "the ACP session owner has been disposed",
    );
    expect(handle.dispose).toHaveBeenCalledOnce();
  });

  it("rejects unsupported setup before creating an agent", async () => {
    const state = services();

    await expect(state.agent.newSession({ cwd: "relative", mcpServers: [] })).rejects.toThrow(
      "cwd must be an absolute bounded path",
    );
    await expect(
      state.agent.newSession({ cwd: "/project", mcpServers: [{} as never] }),
    ).rejects.toThrow("MCP server name must match");
    await expect(
      state.agent.newSession({
        cwd: "/project",
        mcpServers: [],
        additionalDirectories: ["/other"],
      }),
    ).rejects.toThrow("additional directories are not supported");
    expect(state.create).not.toHaveBeenCalled();
  });

  it("makes owner disposal wait for pending session creation cleanup", async () => {
    const state = services();
    const createStarted = Promise.withResolvers<void>();
    const releaseCreate = Promise.withResolvers<void>();
    const dispose = vi.fn(async () => {
      throw new Error("synthetic creation cleanup failure");
    });
    state.create.mockImplementationOnce(async (options: { sessionId: string; meta: { cwd: string } }) => {
      createStarted.resolve();
      await releaseCreate.promise;
      return {
        agent: { session: { id: SessionId(options.sessionId) } },
        dispose,
      } as unknown as AgentHandle;
    });

    const creating = state.agent.newSession({ cwd: "/project", mcpServers: [] });
    await createStarted.promise;
    let disposalCompleted = false;
    const ownerDisposal = state.agent.dispose().then(() => {
      disposalCompleted = true;
    });
    await new Promise<void>((resolve) => {
      setImmediate(resolve);
    });
    expect(disposalCompleted).toBe(false);

    releaseCreate.resolve();
    await expect(creating).rejects.toThrow("unable to create DeepSeek session");
    await expect(ownerDisposal).rejects.toThrow("synthetic creation cleanup failure");
    expect(dispose).toHaveBeenCalledOnce();
  });

  it("lists cold materialized sessions without resuming them", async () => {
    const state = services();
    state.headers.push(
      header({ id: "older", cwd: "/project-a", createdAt: 10 }),
      header({ id: "newer", cwd: "/project-b", createdAt: 20 }),
    );

    const listed = await state.agent.listSessions({});
    expect(listed.sessions.map((session) => session.sessionId)).toEqual(["newer", "older"]);
    expect(listed.sessions[0]?._meta).toEqual({
      "sesori.ai/deepseek": { createdAt: 20 },
    });
    expect(state.resume).not.toHaveBeenCalled();
    await expect(state.agent.listSessions({ cwd: "relative" })).rejects.toThrow(
      "cwd filter must be an absolute bounded path",
    );
  });

  it("lists only bounded headers and accepts omitted persisted titles", async () => {
    const state = services();
    for (let index = 0; index < 101; index += 1) {
      const meta = header({ id: `titled-${String(index).padStart(3, "0")}`, cwd: "/project", createdAt: index });
      state.headers.push(meta);
      state.inspections.set(String(meta.id), {
        meta,
        events: [{
          type: "session/title",
          seq: 0,
          time: index + 1_000,
          data: { title: `Title ${index}`, messageSeqs: [], source: { kind: "user" } },
        }] as unknown as SessionEvent[],
      });
    }

    const listed = await state.agent.listSessions({});

    expect(listed.sessions).toHaveLength(100);
    expect(listed.sessions[0]).not.toHaveProperty("title");
    expect(state.observe).not.toHaveBeenCalled();
    expect(state.resume).not.toHaveBeenCalled();
  });

  it("paginates session headers with an opaque stable cursor", async () => {
    const state = services();
    for (let index = 0; index < 101; index += 1) {
      state.headers.push(
        header({ id: `session-${String(index).padStart(3, "0")}`, cwd: "/project", createdAt: 1 }),
      );
    }

    const first = await state.agent.listSessions({});
    expect(first.sessions).toHaveLength(100);
    expect(first.nextCursor).toEqual(expect.any(String));
    const second = await state.agent.listSessions({ cursor: first.nextCursor as string });
    expect(second.sessions.map((session) => session.sessionId)).toEqual(["session-100"]);
    await expect(state.agent.listSessions({ cursor: "not-a-cursor" })).rejects.toThrow(
      "invalid session list cursor",
    );
  });

  it("paginates canonically equivalent but distinct Unicode session ids", async () => {
    const state = services();
    for (let index = 0; index < 99; index += 1) {
      state.headers.push(
        header({ id: `a-${String(index).padStart(3, "0")}`, cwd: "/project", createdAt: 1 }),
      );
    }
    state.headers.push(
      header({ id: "\u00e9", cwd: "/project", createdAt: 1 }),
      header({ id: "e\u0301", cwd: "/project", createdAt: 1 }),
    );

    const first = await state.agent.listSessions({});
    const second = await state.agent.listSessions({ cursor: first.nextCursor as string });
    const ids = [...first.sessions, ...second.sessions].map((session) => session.sessionId);

    expect(ids).toHaveLength(101);
    expect(new Set(ids).size).toBe(101);
  });

  it("fails loudly when persistence reports duplicate session identities", async () => {
    const state = services();
    state.headers.push(
      header({ id: "duplicate", cwd: "/project" }),
      header({ id: "duplicate", cwd: "/project" }),
    );

    await expect(state.agent.listSessions({})).rejects.toThrow("unable to list DeepSeek sessions");
    expect(state.diagnostics.join("\n")).toContain("duplicate persisted session id");
  });

  it("resumes a cold session and replays stable message identities before returning", async () => {
    const state = services();
    const meta = header({ id: "cold", cwd: "/project" });
    const sessionEvents = events();
    state.headers.push(meta);
    state.inspections.set("cold", { meta, events: sessionEvents });

    await expect(
      state.agent.loadSession({
        sessionId: "cold",
        cwd: "/project",
        mcpServers: [],
      }),
    ).resolves.toEqual({ configOptions: [] });

    expect(state.resume).toHaveBeenCalledOnce();
    const projectedAssistantId = (state.updates[1]?.update as { messageId?: string } | undefined)?.messageId;
    expect(projectedAssistantId).toEqual(expect.stringMatching(/^deepseek-assistant-/));
    expect(state.updates).toEqual([
      {
        sessionId: "cold",
        _meta: { "sesori.ai/deepseek": { messageCreatedAt: 10 } },
        update: {
          sessionUpdate: "user_message_chunk",
          messageId: "user-1",
          content: { type: "text", text: "question" },
        },
      },
      {
        sessionId: "cold",
        _meta: { "sesori.ai/deepseek": { messageCreatedAt: 20 } },
        update: {
          sessionUpdate: "agent_thought_chunk",
          messageId: projectedAssistantId,
          content: { type: "text", text: "thought" },
        },
      },
      {
        sessionId: "cold",
        _meta: { "sesori.ai/deepseek": { messageCreatedAt: 20 } },
        update: {
          sessionUpdate: "agent_message_chunk",
          messageId: projectedAssistantId,
          content: { type: "text", text: "answer" },
        },
      },
      {
        sessionId: "cold",
        update: { sessionUpdate: "available_commands_update", availableCommands: [] },
      },
    ]);

    await state.agent.loadSession({ sessionId: "cold", cwd: "/project", mcpServers: [] });
    expect(state.resume).toHaveBeenCalledOnce();
  });

  it("rejects resident replay while a prompt is active", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const prompt = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    await expect(
      state.agent.loadSession({ sessionId: created.sessionId, cwd: "/project", mcpServers: [] }),
    ).rejects.toThrow("cannot load a session while its prompt is active");

    await state.agent.cancel({ sessionId: created.sessionId });
    await expect(prompt).resolves.toEqual({ stopReason: "cancelled" });
  });

  it("rejects prompt admission while resident replay is active", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const residentEvents = (handle.agent.session as unknown as { events: SessionEvent[] }).events;
    residentEvents.push({
      type: "user/message",
      seq: 0,
      time: 1,
      surfaceOp: "append",
      data: {
        id: "user-1",
        role: "user",
        source: { kind: "user" },
        content: [{ type: "text", text: "question" }],
      },
    } as unknown as SessionEvent);
    const replayOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await replayOutput.promise;
    });
    const loading = state.agent.loadSession({
      sessionId: created.sessionId,
      cwd: "/project",
      mcpServers: [],
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);

    await expect(
      state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "too soon" }] }),
    ).rejects.toThrow("session load is in progress");

    replayOutput.resolve();
    await loading;
  });

  it("disposes a resumed handle when shutdown wins the load race", async () => {
    const state = services();
    const meta = header({ id: "raced", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("raced", { meta, events: [] });
    const resumed = Promise.withResolvers<void>();
    const release = Promise.withResolvers<void>();
    const dispose = vi.fn(async () => {
      state.live.delete("raced");
    });
    const handle = {
      agent: { session: { id: meta.id, header: meta, events: [] } },
      dispose,
    } as unknown as AgentHandle;
    state.resume.mockImplementationOnce(async (options) => {
      resumed.resolve();
      await release.promise;
      await options.setup?.(Object.assign(Object.create(state.context), { agent: handle.agent }));
      state.live.set("raced", handle);
      return handle;
    });

    const loading = state.agent.loadSession({
      sessionId: "raced",
      cwd: "/project",
      mcpServers: [],
    });
    await resumed.promise;
    let disposalCompleted = false;
    const disposal = state.agent.dispose().then(() => {
      disposalCompleted = true;
    });
    await new Promise<void>((resolve) => {
      setImmediate(resolve);
    });
    expect(disposalCompleted).toBe(false);
    release.resolve();

    await expect(loading).rejects.toThrow("unable to load DeepSeek session");
    await disposal;
    expect(dispose).toHaveBeenCalledOnce();
    expect(state.live.has("raced")).toBe(false);
  });

  it("cleans up when owner disposal wins during loaded config discovery", async () => {
    const state = services();
    const meta = header({ id: "load-config-race", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("load-config-race", { meta, events: [] });
    const lookup = Promise.withResolvers<unknown>();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: () => lookup.promise,
      resolveModelInfo: async () => ({}),
    });

    const loading = state.agent.loadSession({ sessionId: "load-config-race", cwd: "/project", mcpServers: [] });
    await expect.poll(() => state.resume.mock.calls.length).toBe(1);
    const disposal = state.agent.dispose();
    lookup.resolve([{ id: "model", name: "Model" }]);

    await expect(loading).rejects.toThrow("unable to load DeepSeek session");
    await disposal;
    expect(state.live.has("load-config-race")).toBe(false);
  });

  it("reports failed resumed-handle cleanup through owner disposal", async () => {
    const state = services();
    const meta = header({ id: "failed-cleanup", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("failed-cleanup", { meta, events: [] });
    const resumed = Promise.withResolvers<void>();
    const release = Promise.withResolvers<void>();
    const dispose = vi.fn(async () => {
      throw new Error("synthetic load cleanup failure");
    });
    const handle = {
      agent: { session: { id: meta.id, header: meta, events: [] } },
      dispose,
    } as unknown as AgentHandle;
    state.resume.mockImplementationOnce(async (options) => {
      resumed.resolve();
      await release.promise;
      await options.setup?.(Object.assign(Object.create(state.context), { agent: handle.agent }));
      state.live.set("failed-cleanup", handle);
      return handle;
    });

    const loading = state.agent.loadSession({
      sessionId: "failed-cleanup",
      cwd: "/project",
      mcpServers: [],
    });
    await resumed.promise;
    const ownerDisposal = state.agent.dispose();
    release.resolve();

    await expect(loading).rejects.toThrow("unable to load DeepSeek session");
    await expect(ownerDisposal).rejects.toThrow("synthetic load cleanup failure");
    expect(state.diagnostics.join("\n")).toContain("synthetic load cleanup failure");
  });

  it("degrades command enumeration failure while loading", async () => {
    const state = services();
    const meta = header({ id: "load-cleanup", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("load-cleanup", { meta, events: [] });
    state.contextServices.set("commands", {
      list: () => {
        throw new Error("synthetic command failure");
      },
    });
    const originalResume = state.resume.getMockImplementation() as (...args: unknown[]) => Promise<AgentHandle>;
    state.resume.mockImplementationOnce(async (...args: unknown[]) => {
      const handle = await originalResume(...args);
      vi.mocked(handle.dispose).mockRejectedValueOnce(new Error("synthetic load cleanup failure"));
      return handle;
    });

    await expect(
      state.agent.loadSession({ sessionId: "load-cleanup", cwd: "/project", mcpServers: [] }),
    ).resolves.toEqual({ configOptions: [] });
    expect(state.live.has("load-cleanup")).toBe(true);
    expect(state.diagnostics.join("\n")).toContain("commands/list category=unavailable");
    expect(state.diagnostics.join("\n")).not.toContain("synthetic command failure");
  });

  it("makes close wait for an in-flight load ownership transition", async () => {
    const state = services();
    const meta = header({ id: "closing-load", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("closing-load", { meta, events: [] });
    const resumed = Promise.withResolvers<void>();
    const release = Promise.withResolvers<void>();
    const dispose = vi.fn(async () => {
      state.live.delete("closing-load");
    });
    const handle = {
      agent: { session: { id: meta.id, header: meta, events: [] } },
      dispose,
    } as unknown as AgentHandle;
    state.resume.mockImplementationOnce(async (options) => {
      resumed.resolve();
      await release.promise;
      await options.setup?.(Object.assign(Object.create(state.context), { agent: handle.agent }));
      state.live.set("closing-load", handle);
      return handle;
    });

    const loading = state.agent.loadSession({
      sessionId: "closing-load",
      cwd: "/project",
      mcpServers: [],
    });
    await resumed.promise;
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: "closing-load" }).then(() => {
      closeCompleted = true;
    });
    await Promise.resolve();
    expect(closeCompleted).toBe(false);

    release.resolve();
    await loading;
    await closing;
    expect(dispose).toHaveBeenCalledOnce();
    expect(state.live.has("closing-load")).toBe(false);
  });

  it("shares an in-flight close transition between concurrent callers", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId);
    if (handle === undefined) throw new Error("test handle was not created");
    const disposeStarted = Promise.withResolvers<void>();
    const releaseDispose = Promise.withResolvers<void>();
    vi.mocked(handle.dispose).mockImplementationOnce(async () => {
      disposeStarted.resolve();
      await releaseDispose.promise;
      state.live.delete(created.sessionId);
    });

    const first = state.agent.closeSession({ sessionId: created.sessionId });
    await disposeStarted.promise;
    let secondCompleted = false;
    const second = state.agent.closeSession({ sessionId: created.sessionId }).then(() => {
      secondCompleted = true;
    });
    await Promise.resolve();
    expect(secondCompleted).toBe(false);

    releaseDispose.resolve();
    await Promise.all([first, second]);
    expect(handle.dispose).toHaveBeenCalledOnce();
  });

  it("reports an in-flight close failure through owner disposal", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId);
    if (handle === undefined) throw new Error("test handle was not created");
    const disposeStarted = Promise.withResolvers<void>();
    const releaseDispose = Promise.withResolvers<void>();
    vi.mocked(handle.dispose).mockImplementationOnce(async () => {
      disposeStarted.resolve();
      await releaseDispose.promise;
      throw new Error("synthetic close failure");
    });

    const closing = state.agent.closeSession({ sessionId: created.sessionId });
    await disposeStarted.promise;
    const ownerDisposal = state.agent.dispose();
    releaseDispose.resolve();

    await expect(closing).rejects.toThrow("unable to close DeepSeek session");
    await expect(ownerDisposal).rejects.toThrow("unable to close DeepSeek session");
    expect(state.diagnostics.join("\n")).toContain("synthetic close failure");
  });

  it("makes load wait for an in-flight close transition", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId);
    if (handle === undefined) throw new Error("test handle was not created");
    const meta = header({ id: created.sessionId, cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set(created.sessionId, { meta, events: [] });
    const disposeStarted = Promise.withResolvers<void>();
    const releaseDispose = Promise.withResolvers<void>();
    vi.mocked(handle.dispose).mockImplementationOnce(async () => {
      disposeStarted.resolve();
      await releaseDispose.promise;
      state.live.delete(created.sessionId);
    });

    const closing = state.agent.closeSession({ sessionId: created.sessionId });
    await disposeStarted.promise;
    const loading = state.agent.loadSession({
      sessionId: created.sessionId,
      cwd: "/project",
      mcpServers: [],
    });
    let loadSettled = false;
    void loading.then(
      () => {
        loadSettled = true;
      },
      () => {
        loadSettled = true;
      },
    );
    await new Promise<void>((resolve) => {
      setImmediate(resolve);
    });
    expect(loadSettled).toBe(false);

    releaseDispose.resolve();
    await closing;
    await expect(loading).resolves.toEqual({ configOptions: [] });
    expect(state.resume).toHaveBeenCalledOnce();
  });

  it("diagnoses cleanup failure when a newly created handle cannot be adopted", async () => {
    const state = services();
    const dispose = vi.fn(async () => {
      throw new Error("synthetic cleanup failure");
    });
    state.create.mockResolvedValueOnce({
      agent: { session: { id: SessionId("mismatched") } },
      dispose,
    } as unknown as AgentHandle);

    await expect(state.agent.newSession({ cwd: "/project", mcpServers: [] })).rejects.toThrow(
      "unable to create DeepSeek session",
    );
    expect(dispose).toHaveBeenCalledOnce();
    expect(state.diagnostics.join("\n")).toContain("session/new cleanup");
    expect(state.diagnostics.join("\n")).toContain("synthetic cleanup failure");
  });

  it("removes a failed new session record after cleaning up its handle", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => {
        throw new Error("synthetic catalog failure");
      },
    });

    await expect(state.agent.newSession({ cwd: "/project", mcpServers: [] })).rejects.toThrow(
      "unable to create DeepSeek session",
    );
    const sessionId = state.create.mock.calls[0]![0].sessionId as string;
    const handle = await state.create.mock.results[0]!.value as AgentHandle;
    expect(state.live.has(sessionId)).toBe(false);

    await expect(state.agent.closeSession({ sessionId })).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledOnce();
  });

  it("cleans up when owner disposal wins after new-session output", async () => {
    const state = services();
    const output = Promise.withResolvers<void>();
    state.contextServices.set("commands", {
      list: () => [{ name: "compact", description: "Compact" }],
    });
    state.sessionUpdate.mockReturnValueOnce(output.promise);
    const creating = state.agent.newSession({ cwd: "/project", mcpServers: [] });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);

    const disposal = state.agent.dispose();
    output.resolve();

    await expect(creating).rejects.toThrow("unable to create DeepSeek session");
    await disposal;
    expect(state.live.size).toBe(0);
  });

  it("retains an adopted new session when failure cleanup disposal fails", async () => {
    const state = services();
    state.contextServices.set("commands", {
      list: () => [{ name: "compact", description: "Compact" }],
    });
    const commandUpdate = Promise.withResolvers<void>();
    state.sessionUpdate.mockReturnValueOnce(commandUpdate.promise);
    const creating = state.agent.newSession({ cwd: "/project", mcpServers: [] });
    await expect.poll(() => state.live.size).toBe(1);
    const [sessionId, handle] = [...state.live.entries()][0]!;
    vi.mocked(handle.dispose).mockRejectedValueOnce(new Error("synthetic cleanup failure"));
    commandUpdate.reject(new Error("synthetic command update failure"));

    await expect(creating).rejects.toThrow("unable to create DeepSeek session");
    await expect(state.agent.closeSession({ sessionId })).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledTimes(2);
  });

  it("rejects control characters in session ids before diagnostics", async () => {
    const state = services();

    for (const sessionId of ["forged\nlog", "forged\u0085log"]) {
      await expect(
        state.agent.loadSession({ sessionId, cwd: "/project", mcpServers: [] }),
      ).rejects.toThrow("invalid session id");
    }
    expect(state.diagnostics).toEqual([]);
  });

  it("reads paginated detached history without creating or resuming an agent", async () => {
    const state = services();
    const meta = header({ id: "history", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("history", { meta, events: events() });

    const page = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "history",
      maxMessages: 1,
    });
    expect(page.hasMore).toBe(true);
    expect(page.nextBeforeSeq).toBe(1);
    expect(page.updates).toHaveLength(2);
    expect(state.create).not.toHaveBeenCalled();
    expect(state.resume).not.toHaveBeenCalled();

    const previous = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "history",
      beforeSeq: 1,
      maxMessages: 1,
    });
    expect(previous).toMatchObject({ hasMore: false });
    expect(previous.updates).toHaveLength(1);
  });

  it("counts command results as history message boundaries", async () => {
    const state = services();
    const meta = header({ id: "command-history", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("command-history", {
      meta,
      events: [
        ...events(),
        {
          type: "command/done",
          seq: 2,
          time: 30,
          data: { commandId: CommandId("command-1"), kind: "success", text: "Compacted" },
        } as SessionEvent,
      ],
    });

    const page = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "command-history",
      maxMessages: 1,
    });

    expect(page.hasMore).toBe(true);
    expect(page.nextBeforeSeq).toBe(2);
    expect(page.updates).toEqual([
      expect.objectContaining({ update: expect.objectContaining({ content: { type: "text", text: "Compacted" } }) }),
    ]);
  });

  it("rejects cwd conflicts and unknown required history events", async () => {
    const state = services();
    const meta = header({ id: "conflict", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("conflict", {
      meta,
      events: [
        {
          type: "future/required",
          seq: 0,
          time: 1,
          data: {},
        } as unknown as SessionEvent,
      ],
    });

    await expect(
      state.agent.loadSession({ sessionId: "conflict", cwd: "/wrong", mcpServers: [] }),
    ).rejects.toThrow("cwd does not match persisted session");
    await expect(
      state.agent.extMethod("deepseek/session/history", { sessionId: "conflict" }),
    ).rejects.toThrow("unable to read DeepSeek session history");
    await expect(
      state.agent.loadSession({ sessionId: "conflict", cwd: "/project", mcpServers: [] }),
    ).rejects.toThrow("unable to load DeepSeek session");
    expect(state.resume).not.toHaveBeenCalled();
    expect(state.diagnostics.join("\n")).toContain("unsupported required event");
  });

  it("skips unknown history events only when the writer marked them ignorable", async () => {
    const state = services();
    const meta = header({ id: "future", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("future", {
      meta,
      events: [
        ...events(),
        {
          type: "future/informational",
          seq: 2,
          time: 30,
          data: {},
          ignorable: true,
        } as unknown as SessionEvent,
      ],
    });

    const response = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "future",
    });
    expect(response.updates).toHaveLength(3);
  });

  it("streams token output before turn completion and replays the same deterministic assistant id", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
      _meta: { "sesori.ai/deepseek": { messageId: "caller-message-1" } },
    });
    const emitted = (state.context as unknown as { __emit(name: string, ...args: unknown[]): void }).__emit;
    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 2,
      chunk: { type: "text-delta", index: 0, text: "live" },
    });
    await expect.poll(() => state.updates.length).toBe(1);
    const liveId = (state.updates[0]!.update as { messageId?: string }).messageId;
    expect(liveId).toEqual(expect.stringMatching(/^deepseek-assistant-/));
    emitted("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });
    await expect(completion).resolves.toEqual({ stopReason: "end_turn" });
    expect(vi.mocked(handle.agent.followup)).toHaveBeenCalledWith(
      expect.objectContaining({ id: "caller-message-1" }),
    );

    const replayState = services();
    const meta = header({ id: created.sessionId, cwd: "/project" });
    replayState.headers.push(meta);
    replayState.inspections.set(created.sessionId, {
      meta,
      events: [{
        type: "assistant/message",
        seq: 1,
        time: 1,
        surfaceOp: "append",
        data: {
          turn: 1,
          step: 2,
          message: {
            id: "upstream-random-id",
            role: "assistant",
            source: { kind: "model", provider: "synthetic", model: "synthetic" },
            content: [{ type: "text", text: "live" }],
          },
        },
      }] as unknown as SessionEvent[],
    });
    const replay = await replayState.agent.extMethod("deepseek/session/history", { sessionId: created.sessionId });
    expect(((replay.updates as SessionNotification[])[0]?.update as { messageId?: string } | undefined)?.messageId).toBe(liveId);
  });

  it("keeps live message creation metadata on first contributing events", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const session = state.live.get(created.sessionId)!.agent.session;

    const liveAgent = state.live.get(created.sessionId)!.agent;
    emitAssistantChunk({
      state,
      agent: liveAgent,
      turn: 1,
      step: 1,
      time: 100,
      chunk: { type: "text-delta", index: 0, text: "first" },
    });
    emitAssistantChunk({
      state,
      agent: liveAgent,
      turn: 1,
      step: 1,
      time: 200,
      chunk: { type: "text-delta", index: 0, text: "later" },
    });
    await expect.poll(() => state.updates.length).toBe(2);
    const collidingCallId = (state.updates[0]?.update as { messageId?: string } | undefined)?.messageId;
    if (collidingCallId === undefined) throw new Error("assistant update has no message id");
    state.invoke("session/event", session, {
      type: "tool/call",
      time: 300,
      data: { turn: 1, step: 1, callId: collidingCallId, name: "edit", arguments: "{}" },
    });
    state.invoke("session/event", session, {
      type: "tool/result",
      time: 400,
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "result-1",
          role: "tool",
          source: { kind: "tool", callId: collidingCallId, tool: "edit" },
          toolCallId: collidingCallId,
          content: [],
        },
      },
    });
    await expect.poll(() => state.updates.length).toBe(4);

    expect(state.updates.map((update) => update._meta)).toEqual([
      { "sesori.ai/deepseek": { messageCreatedAt: 100 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 100 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 300 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 300 } },
    ]);
  });

  it("reads replay timestamps from durable assistant streams and keeps tool call metadata", async () => {
    const state = services();
    const meta = header({ id: "timestamp-replay", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("timestamp-replay", {
      meta,
      events: [
        {
          type: "assistant/message",
          seq: 0,
          time: 300,
          surfaceOp: "append",
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "assistant-1",
              role: "assistant",
              source: { kind: "model", provider: "synthetic", model: "synthetic" },
              content: [{ type: "text", text: "complete" }],
            },
            stream: [{ type: "text-chunks", time0: 200, index: 0, dt: [0], texts: ["first", "later"] }],
          },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 400,
          data: { turn: 1, step: 1, callId: "call-1", name: "edit", arguments: "{}" },
        },
        {
          type: "tool/result",
          seq: 2,
          time: 500,
          surfaceOp: "append",
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "result-1",
              role: "tool",
              source: { kind: "tool", callId: "call-1", tool: "edit" },
              toolCallId: "call-1",
              content: [],
            },
          },
        },
        {
          type: "assistant/message",
          seq: 3,
          time: 700,
          surfaceOp: "append",
          data: {
            turn: 2,
            step: 1,
            message: {
              id: "assistant-2",
              role: "assistant",
              source: { kind: "model", provider: "synthetic", model: "synthetic" },
              content: [{ type: "text", text: "non-streamed" }],
            },
            stream: [],
          },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "timestamp-replay",
    });
    expect((response.updates as SessionNotification[]).map((update) => update._meta)).toEqual([
      { "sesori.ai/deepseek": { messageCreatedAt: 200 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 400 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 400 } },
      { "sesori.ai/deepseek": { messageCreatedAt: 700 } },
    ]);
  });

  it("returns max-token settlement with exact turn usage", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: {
        type: "usage",
        usage: {
          inputTokens: 10,
          outputTokens: 4,
          cacheReadTokens: 2,
          reasoningTokens: 1,
        },
      },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "max-tokens" } },
    });

    await expect(completion).resolves.toEqual({
      stopReason: "max_tokens",
      usage: {
        inputTokens: 10,
        outputTokens: 4,
        cachedReadTokens: 2,
        thoughtTokens: 1,
        totalTokens: 16,
      },
    });
  });

  it("exposes opaque catalogs and applies exact model and reasoning selections", async () => {
    const state = services();
    const secret = "SENTINEL_PROVIDER_CREDENTIAL";
    state.contextServices.set("llm", {
      listProviders: () => [
        { id: "gateway/東京", name: "Gateway 東京" },
        { id: "broken", name: "Broken" },
      ],
      listModels: async (provider: string) => {
        if (provider === "broken") throw new Error(secret);
        return [
          { provider, id: "models/code/pro", name: "Code / Pro" },
          { provider, id: "模型/vision", name: "Vision 模型" },
        ];
      },
      resolveModelInfo: async (provider: string, model: string) => ({
        provider,
        id: model,
        name: model,
        inputModalities: model.includes("vision") ? ["text", "image"] : ["text"],
        reasoning: {
          efforts: [
            { id: "low", name: "Low" },
            { id: "high", name: "High" },
          ],
          defaultEffort: "high",
        },
      }),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "gateway/東京", model: "models/code/pro", reasoningEffort: "low" }),
    });
    state.contextServices.set("commands", {
      list: () => [{ name: "compact", description: "Compact context" }],
      find: () => undefined,
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    const providers = catalog.providers as { id: string; models: { id: string; upstreamModelId: string; supportsImages: boolean }[] }[];
    expect(providers).toHaveLength(1);
    expect(providers[0]?.models.map((model) => model.upstreamModelId)).toEqual([
      "models/code/pro",
      "模型/vision",
    ]);
    expect(providers[0]?.models.every((model) => model.id.startsWith("v1") && !model.id.includes("/"))).toBe(true);
    expect(providers[0]?.models[1]?.supportsImages).toBe(true);
    expect(catalog.failures).toEqual([
      { providerId: "broken", category: "unavailable", message: "Provider catalog unavailable" },
    ]);
    expect(JSON.stringify(catalog)).not.toContain(secret);
    expect(state.diagnostics).toContain(
      "sesori-deepseek-acp: deepseek/catalog provider provider=\"broken\" category=unavailable\n",
    );
    expect(state.diagnostics.join("\n")).not.toContain(secret);

    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    expect(created.configOptions?.map((option) => option.id)).toEqual([
      "deepseek.model",
      "deepseek.reasoning_effort",
    ]);
    const nextModel = providers[0]!.models[1]!.id;
    const selected = await state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: nextModel,
    });
    expect(selected.configOptions[0]?.currentValue).toBe(nextModel);
    const reasoning = await state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.reasoning_effort",
      value: "low",
    });
    expect(reasoning.configOptions[1]?.currentValue).toBe("low");
    await expect(
      state.agent.setSessionConfigOption!({
        sessionId: created.sessionId,
        configId: "deepseek.reasoning_effort",
        value: "invented",
      }),
    ).rejects.toThrow("unknown DeepSeek reasoning effort");
  });

  it("omits malformed and excess providers before catalog fan-out", async () => {
    const state = services();
    const listModels = vi.fn(async (provider: string) => [{ id: "model", name: provider }]);
    const descriptors = [
      { id: "", name: "Blank" },
      { id: "x".repeat(257), name: "Oversized" },
      ...Array.from({ length: 64 }, (_, index) => ({ id: `provider-${index}`, name: `Provider ${index}` })),
    ];
    Object.defineProperty(descriptors, 66, {
      get: () => {
        throw new Error("excess provider inspected");
      },
    });
    state.contextServices.set("llm", {
      listProviders: () => descriptors,
      listModels,
      resolveModelInfo: async () => ({}),
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });

    expect(catalog.providers).toHaveLength(64);
    expect(catalog.failures).toEqual([]);
    expect(listModels).toHaveBeenCalledTimes(64);
    expect(listModels).not.toHaveBeenCalledWith("");
    expect(listModels).not.toHaveBeenCalledWith("x".repeat(257));
    expect(listModels).not.toHaveBeenCalledWith("provider-64");
    expect(state.diagnostics.join("\n")).toContain("provider-descriptors category=invalid");
    expect(state.diagnostics.join("\n")).not.toContain("x".repeat(257));
  });

  it("sanitizes default selection failures in catalog and session diagnostics", async () => {
    const state = services();
    const secret = "SENTINEL_DEFAULT_MODEL_CREDENTIAL";
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => {
        throw new Error(secret);
      },
    });
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: async () => [{ id: "model", name: "Model" }],
      resolveModelInfo: async () => ({}),
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    await expect(state.agent.newSession({ cwd: "/project", mcpServers: [] })).rejects.toThrow(
      "unable to create DeepSeek session",
    );

    expect(catalog.defaultSelectionId).toBeNull();
    expect(state.diagnostics.join("\n")).toContain("default-selection category=unavailable");
    expect(state.diagnostics.join("\n")).toContain("default model selection unavailable");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("sanitizes provider enumeration failures", async () => {
    const state = services();
    const secret = "SENTINEL_PROVIDER_ENUMERATION";
    state.contextServices.set("llm", {
      listProviders: () => {
        throw new Error(secret);
      },
    });

    await expect(state.agent.extMethod("deepseek/catalog", { cwd: "/project" })).rejects.toThrow();

    expect(state.diagnostics.join("\n")).toContain("deepseek/catalog providers category=unavailable");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("classifies a provider with more than 256 models as unavailable", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [
        { id: "oversized", name: "Oversized" },
        { id: "working", name: "Working" },
      ],
      listModels: async (provider: string) => provider === "oversized"
        ? Array.from({ length: 257 }, (_, index) => ({ id: `model-${index}`, name: `Model ${index}` }))
        : [{ id: "model", name: "Model" }],
      resolveModelInfo: async () => ({}),
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });

    expect(catalog.providers).toEqual([expect.objectContaining({ id: "working" })]);
    expect(catalog.failures).toEqual([
      { providerId: "oversized", category: "unavailable", message: "Provider catalog unavailable" },
    ]);
  });

  it("classifies nested provider schema violations independently", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "broken", name: "Broken" }, { id: "working", name: "Working" }],
      listModels: async () => [{ id: "model", name: "Model" }],
      resolveModelInfo: async (provider: string) => provider === "broken"
        ? { reasoning: { efforts: [{ id: "low" }, { id: "low" }], defaultEffort: "low" } }
        : {},
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });

    expect(catalog.providers).toEqual([expect.objectContaining({ id: "working" })]);
    expect(catalog.failures).toEqual([
      { providerId: "broken", category: "unavailable", message: "Provider catalog unavailable" },
    ]);
  });

  it("classifies a provider with oversized generated selection ids as unavailable", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [
        { id: "oversized", name: "Oversized" },
        { id: "working", name: "Working" },
      ],
      listModels: async (provider: string) => [{ id: provider === "oversized" ? "x".repeat(512) : "model", name: "Model" }],
      resolveModelInfo: async () => ({}),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "working", model: "model" }),
    });

    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });

    expect(catalog.providers).toEqual([expect.objectContaining({ id: "working" })]);
    expect(catalog.failures).toEqual([
      { providerId: "oversized", category: "unavailable", message: "Provider catalog unavailable" },
    ]);
  });

  it("degrades config options when current selection exceeds opaque bounds", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [
        { id: "oversized", name: "Oversized" },
        { id: "working", name: "Working" },
      ],
      listModels: async (provider: string) => [{ id: provider === "oversized" ? "x".repeat(512) : "model", name: "Model" }],
      resolveModelInfo: async () => ({}),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "oversized", model: "x".repeat(512) }),
    });

    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const loaded = await state.agent.loadSession({ sessionId: created.sessionId, cwd: "/project", mcpServers: [] });

    expect(created.configOptions).toEqual([]);
    expect(loaded.configOptions).toEqual([]);
    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    expect(catalog).toMatchObject({
      defaultSelectionId: null,
      providers: [expect.objectContaining({ id: "working" })],
      failures: [{ providerId: "oversized", category: "unavailable", message: "Provider catalog unavailable" }],
    });
  });

  it("rejects oversized opaque model selections before decoding", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const oversized = `v1${"A".repeat(511)}`;
    const from = vi.spyOn(Buffer, "from");

    await expect(
      state.agent.setSessionConfigOption!({
        sessionId: created.sessionId,
        configId: "deepseek.model",
        value: oversized,
      }),
    ).rejects.toThrow("unknown DeepSeek model selection");

    expect(from.mock.calls.some(([value]) => value === oversized.slice(2))).toBe(false);
    from.mockRestore();
  });

  it("keeps config options usable when selected model is absent from a partial catalog", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "surviving", name: "Surviving" }],
      listModels: async () => [{ id: "available", name: "Available" }],
      resolveModelInfo: async () => ({ reasoning: { efforts: [{ id: "low" }], defaultEffort: "low" } }),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "missing", model: "selected", reasoningEffort: "high" }),
    });

    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });

    expect(created.configOptions).toEqual([
      expect.objectContaining({ id: "deepseek.model", currentValue: expect.any(String) }),
    ]);
  });

  it("reuses the fetched catalog when returning a changed config selection", async () => {
    const state = services();
    const listProviders = vi.fn(() => [{ id: "provider", name: "Provider" }]);
    state.contextServices.set("llm", {
      listProviders,
      listModels: async () => [{ id: "first", name: "First" }, { id: "second", name: "Second" }],
      resolveModelInfo: async () => ({}),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "provider", model: "first" }),
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    const nextModel = (catalog.providers as { models: { id: string }[] }[])[0]!.models[1]!.id;
    listProviders.mockClear();

    await state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: nextModel,
    });

    expect(listProviders).toHaveBeenCalledOnce();
  });

  it("rejects config mutation while a prompt is in flight before and after catalog lookup", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const execution = Promise.withResolvers<unknown>();
    state.contextServices.set("commands", {
      list: () => [{ name: "hold", description: "Hold" }],
      find: () => ({}),
      execute: () => execution.promise,
    });
    const prompting = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "/hold" }],
    });
    await Promise.resolve();

    await expect(state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: "unknown",
    })).rejects.toThrow("a prompt is in flight for this session");

    execution.resolve({});
    state.invoke("command/done", state.live.get(created.sessionId)!.agent, { kind: "completed" });
    await prompting;

    const lookup = Promise.withResolvers<unknown>();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: () => lookup.promise,
      resolveModelInfo: async () => ({}),
    });
    const changing = state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: "unknown",
    });
    await Promise.resolve();
    const secondExecution = Promise.withResolvers<unknown>();
    state.contextServices.set("commands", {
      list: () => [{ name: "hold", description: "Hold" }],
      find: () => ({}),
      execute: () => secondExecution.promise,
    });
    const secondPrompt = state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "/hold" }] });
    await Promise.resolve();
    lookup.resolve([]);

    await expect(changing).rejects.toThrow("a prompt is in flight for this session");
    secondExecution.resolve({});
    state.invoke("command/done", state.live.get(created.sessionId)!.agent, { kind: "completed" });
    await secondPrompt;
  });

  it("rejects config mutation while session load starts during catalog lookup", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const lookup = Promise.withResolvers<unknown>();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: () => lookup.promise,
      resolveModelInfo: async () => ({}),
    });
    const changing = state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: "unknown",
    });
    await Promise.resolve();
    const replayOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(() => replayOutput.promise);
    const loading = state.agent.loadSession({ sessionId: created.sessionId, cwd: "/project", mcpServers: [] });
    lookup.resolve([]);

    await expect(changing).rejects.toThrow("session load is in progress");
    replayOutput.resolve();
    await loading;
  });

  it("rejects config mutation when ownership changes during catalog lookup", async () => {
    const state = services();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: async () => [{ id: "first", name: "First" }, { id: "second", name: "Second" }],
      resolveModelInfo: async () => ({}),
    });
    state.contextServices.set("agentDefaultModel", {
      currentSelection: () => ({ provider: "provider", model: "first" }),
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    const nextModel = (catalog.providers as { models: { id: string }[] }[])[0]!.models[1]!.id;
    const lookup = Promise.withResolvers<unknown>();
    state.contextServices.set("llm", {
      listProviders: () => [{ id: "provider", name: "Provider" }],
      listModels: () => lookup.promise,
      resolveModelInfo: async () => ({}),
    });
    const changing = state.agent.setSessionConfigOption!({
      sessionId: created.sessionId,
      configId: "deepseek.model",
      value: nextModel,
    });
    await Promise.resolve();
    await state.agent.closeSession({ sessionId: created.sessionId });
    lookup.resolve([{ id: "second", name: "Second" }]);

    await expect(changing).rejects.toThrow("unknown session");
  });

  it("degrades malformed command discovery without leaking diagnostics", async () => {
    const state = services();
    const secret = "SENTINEL_COMMAND_DISCOVERY";
    state.contextServices.set("commands", {
      list: () => [{ name: "bad command", description: secret }],
      find: () => undefined,
    });

    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const catalog = await state.agent.extMethod("deepseek/catalog", { cwd: "/project" });
    state.invoke("commands/change");
    await expect.poll(() => state.updates.length).toBe(1);

    expect(created.configOptions).toEqual([]);
    expect(catalog.commands).toEqual([]);
    expect(state.updates.at(-1)).toMatchObject({
      update: { sessionUpdate: "available_commands_update", availableCommands: [] },
    });
    expect(state.diagnostics.join("\n")).toContain("commands/list category=unavailable");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("sanitizes command enumeration exceptions across session paths", async () => {
    const state = services();
    const secret = "SENTINEL_COMMAND_ENUMERATION";
    state.contextServices.set("commands", {
      list: () => {
        throw new Error(secret);
      },
      find: () => undefined,
    });

    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    await state.agent.loadSession({ sessionId: created.sessionId, cwd: "/project", mcpServers: [] });
    state.invoke("commands/change");
    await Promise.resolve();

    expect(state.diagnostics.join("\n")).toContain("commands/list category=unavailable");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("clears stale commands when a loaded session has none", async () => {
    const state = services();
    const meta = header({ id: "no-commands", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("no-commands", { meta, events: [] });

    await state.agent.loadSession({ sessionId: "no-commands", cwd: "/project", mcpServers: [] });

    expect(state.updates).toContainEqual({
      sessionId: "no-commands",
      update: { sessionUpdate: "available_commands_update", availableCommands: [] },
    });
  });

  it("routes only exact advertised slash commands away from the model", async () => {
    const state = services();
    const execute = vi.fn(async (agent: Agent, _line: string) => {
      agent.session.append("command/done", {
        commandId: CommandId("command-1"),
        kind: "success",
        text: "Compacted",
      });
      return { commandId: "command-1", result: { kind: "success", text: "Compacted" } };
    });
    state.contextServices.set("commands", {
      list: () => [{ name: "compact", description: "Compact context" }],
      find: (_agent: Agent, name: string) => (name === "compact" ? {} : undefined),
      execute,
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    state.updates.length = 0;

    await expect(
      state.agent.prompt({
        sessionId: created.sessionId,
        prompt: [
          { type: "text", text: "/compact now" },
          { type: "image", data: "not-base64", mimeType: "image/png" },
        ],
      }),
    ).rejects.toThrow("invalid image base64");
    expect(execute).not.toHaveBeenCalled();

    await expect(
      state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "/compact now" }] }),
    ).resolves.toEqual({ stopReason: "end_turn" });
    expect(execute).toHaveBeenCalledOnce();
    expect(handle.agent.followup).not.toHaveBeenCalled();
    expect(state.updates).toContainEqual({
      sessionId: created.sessionId,
      _meta: { "sesori.ai/deepseek": { messageCreatedAt: expect.any(Number) } },
      update: expect.objectContaining({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "Compacted" },
      }),
    });

    const prose = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "/compacting is ordinary prose" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });
    await expect(prose).resolves.toEqual({ stopReason: "end_turn" });
    expect(execute).toHaveBeenCalledOnce();
  });

  it("sanitizes command execution errors in diagnostics", async () => {
    const state = services();
    const secret = "SENTINEL_COMMAND_ARGUMENT";
    state.contextServices.set("commands", {
      list: () => [{ name: "login", description: "Login" }],
      find: () => ({}),
      execute: async () => {
        throw new Error(`login failed for ${secret}`);
      },
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });

    await expect(
      state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: `/login ${secret}` }] }),
    ).rejects.toThrow("turn output failed");

    expect(state.diagnostics).toContain(
      `sesori-deepseek-acp: session/command session=${created.sessionId} command="login" category=execution_failed\n`,
    );
    expect(state.diagnostics.join("\n")).not.toContain(secret);
    expect(state.diagnostics.join("\n")).not.toContain("login failed for");
  });

  it("settles cancellation when a command ignores its abort signal", async () => {
    const state = services();
    const execution = Promise.withResolvers<unknown>();
    state.contextServices.set("commands", {
      list: () => [{ name: "hang", description: "Hang" }],
      find: () => ({}),
      execute: () => execution.promise,
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const prompt = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "/hang" }],
    });
    await Promise.resolve();

    await state.agent.cancel({ sessionId: created.sessionId });
    await expect(prompt).resolves.toEqual({ stopReason: "cancelled" });
  });

  it("renames live and cold sessions through the title owner", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: created.sessionId,
        title: "Live title",
      }),
    ).resolves.toEqual({ title: "Live title" });
    expect(state.updates.at(-1)).toMatchObject({
      sessionId: created.sessionId,
      update: { sessionUpdate: "session_info_update", title: "Live title" },
    });

    const meta = header({ id: "cold-rename", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("cold-rename", { meta, events: [] });
    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: "cold-rename",
        title: "Cold title",
      }),
    ).resolves.toEqual({ title: "Cold title" });
    expect(state.resume).toHaveBeenCalledWith(expect.objectContaining({ resumeSessionId: "cold-rename" }));
    expect(state.live.has("cold-rename")).toBe(false);
  });

  it("blocks concurrent operations during cold rename inspection", async () => {
    const state = services();
    const meta = header({ id: "rename-inspecting", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("rename-inspecting", { meta, events: [] });
    const inspection = Promise.withResolvers<{
      source: "prepared";
      header: SessionHeader;
      inheritedEventCount: ReturnType<typeof SessionLogOffset>;
      events: readonly SessionEvent[];
      cursor: -1;
      retain: ReturnType<typeof vi.fn>;
      [Symbol.dispose]: ReturnType<typeof vi.fn>;
    }>();
    state.observe.mockReturnValueOnce(inspection.promise);
    const renaming = state.agent.extMethod("deepseek/session/rename", {
      sessionId: "rename-inspecting",
      title: "Cold title",
    });
    await expect.poll(() => state.observe.mock.calls.length).toBe(1);

    await expect(
      state.agent.prompt({ sessionId: "rename-inspecting", prompt: [{ type: "text", text: "question" }] }),
    ).rejects.toThrow("session load is in progress");
    inspection.resolve({
      source: "prepared",
      header: meta,
      inheritedEventCount: SessionLogOffset(0),
      events: [],
      cursor: -1,
      retain: vi.fn(),
      [Symbol.dispose]: vi.fn(),
    });
    await expect(renaming).resolves.toEqual({ title: "Cold title" });
  });

  it("clears cold rename transition after inspection failure so retry works", async () => {
    const state = services();
    const meta = header({ id: "rename-retry", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("rename-retry", { meta, events: [] });
    state.observe.mockRejectedValueOnce(new Error("synthetic inspect failure"));

    await expect(
      state.agent.extMethod("deepseek/session/rename", { sessionId: "rename-retry", title: "First" }),
    ).rejects.toThrow("unable to rename DeepSeek session");
    await expect(
      state.agent.extMethod("deepseek/session/rename", { sessionId: "rename-retry", title: "Second" }),
    ).resolves.toEqual({ title: "Second" });
  });

  it("validates cold rename persistence before resuming", async () => {
    const state = services();
    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: "unlisted-rename",
        title: "Cold title",
      }),
    ).rejects.toThrow("unknown session");
    expect(state.resume).not.toHaveBeenCalled();
  });

  it("returns a persisted live rename when queued update delivery fails", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    state.sessionUpdate.mockRejectedValueOnce(new Error("synthetic live rename update failure"));

    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: created.sessionId,
        title: "Persisted live title",
      }),
    ).resolves.toEqual({ title: "Persisted live title" });
    expect(state.diagnostics.join("\n")).toContain("session/title update");
    expect(state.diagnostics.join("\n")).toContain("synthetic live rename update failure");
  });

  it("keeps live rename updates ordered without failing a concurrent prompt", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const first = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(() => first.promise);
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "answer" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "session/title",
      data: { title: "Persisted live title" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);

    state.sessionUpdate.mockRejectedValueOnce(new Error("synthetic live title update failure"));
    first.resolve();

    await expect(completion).resolves.toEqual({ stopReason: "end_turn" });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(2);
    expect(state.sessionUpdate.mock.calls[1]?.[0]).toMatchObject({
      update: { sessionUpdate: "session_info_update", title: "Persisted live title" },
    });
    expect(state.diagnostics.join("\n")).toContain("session/title update");
  });

  it("returns a persisted cold rename when update delivery fails", async () => {
    const state = services();
    const meta = header({ id: "rename-update-failure", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("rename-update-failure", { meta, events: [] });
    state.sessionUpdate.mockRejectedValueOnce(new Error("synthetic rename update failure"));

    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: "rename-update-failure",
        title: "Persisted title",
      }),
    ).resolves.toEqual({ title: "Persisted title" });
    expect(state.live.has("rename-update-failure")).toBe(false);
    expect(state.diagnostics.join("\n")).toContain("deepseek/session/rename update session=rename-update-failure");
    expect(state.diagnostics.join("\n")).toContain("synthetic rename update failure");
  });

  it("retains a cold rename handle when disposal fails so close can retry", async () => {
    const state = services();
    const meta = header({ id: "rename-cleanup", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("rename-cleanup", { meta, events: [] });
    const originalResume = state.resume.getMockImplementation() as (...args: unknown[]) => Promise<AgentHandle>;
    state.resume.mockImplementationOnce(async (...args: unknown[]) => {
      const handle = await originalResume(...args);
      vi.mocked(handle.dispose).mockRejectedValueOnce(new Error("synthetic rename cleanup failure"));
      return handle;
    });

    await expect(
      state.agent.extMethod("deepseek/session/rename", {
        sessionId: "rename-cleanup",
        title: "Cold title",
      }),
    ).rejects.toThrow("unable to release renamed DeepSeek session");
    const handle = state.live.get("rename-cleanup")!;

    await expect(state.agent.closeSession({ sessionId: "rename-cleanup" })).resolves.toEqual({});
    expect(handle.dispose).toHaveBeenCalledTimes(2);
    expect(state.live.has("rename-cleanup")).toBe(false);
  });

  it("keeps command updates ordered without failing an active prompt", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const first = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(() => first.promise);
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    state.invoke("commands/change");
    state.invoke("commands/change");
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    first.reject(new Error("synthetic command update failure"));
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(2);
    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });

    await expect(completion).resolves.toEqual({ stopReason: "end_turn" });
    expect(state.diagnostics.join("\n")).toContain("session/commands update");
  });

  it("keeps later output moving after one client update fails", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const emitted = (state.context as unknown as { __emit(name: string, ...args: unknown[]): void }).__emit;
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    state.sessionUpdate.mockRejectedValueOnce(new Error("synthetic output failure"));

    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "first" },
    });
    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "second" },
    });
    emitted("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });

    await expect(completion).rejects.toThrow("turn output failed");
    expect(state.sessionUpdate).toHaveBeenCalledTimes(2);
    expect((state.updates[0]?.update as { content?: { text?: string } } | undefined)?.content?.text).toBe("second");
  });

  it("projects assistant images, presenter diffs, plans, titles, and compaction status", async () => {
    const state = services();
    state.contextServices.set("attachments", {
      readImage: vi.fn(async () => ({ data: Buffer.from("image"), ref: { mediaType: "image/png" } })),
    });
    state.contextServices.set("tools", {
      get: () => ({
        presentCall: () => ({
          card: "diff",
          title: "Edit file.txt",
          diffs: [{ path: "file.txt", oldText: "old", newText: "new" }],
        }),
        presentResult: () => ({
          card: "diff",
          title: "Edited file.txt",
          diffs: [{ path: "file.txt", oldText: "old", newText: "new" }],
        }),
      }),
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const completion = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    state.invoke("session/event", handle.agent.session, {
      type: "assistant/message",
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "assistant",
          role: "assistant",
          source: { kind: "model", provider: "synthetic", model: "synthetic" },
          content: [{ type: "image", attachment: { id: "image" } }],
        },
      },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 1, callId: "call-1", name: "edit", arguments: "{}" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "result",
          role: "tool",
          source: { kind: "tool", callId: "call-1", tool: "edit" },
          toolCallId: "call-1",
          content: [],
          isError: false,
        },
      },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "todo/write",
      data: { todos: [{ content: "Ship it", status: "in_progress" }] },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "session/title",
      data: { title: "New title" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "compaction/start",
      data: { compactionId: "compact-1", turn: 1 },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "llm/retry",
      data: { retry: 1, maxRetries: 3 },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "compaction/end",
      data: { compactionId: "compact-1", turn: 1 },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "completed" } },
    });

    await expect(completion).resolves.toEqual({ stopReason: "end_turn" });
    expect(state.updates.map((notification) => notification.update.sessionUpdate)).toEqual([
      "agent_message_chunk",
      "tool_call",
      "tool_call_update",
      "plan",
      "session_info_update",
    ]);
    expect((state.updates[1]!.update as { content?: unknown[] }).content).toEqual([
      { type: "diff", path: "file.txt", oldText: "old", newText: "new" },
    ]);
    expect(state.extNotifications.map((item) => item.params.kind)).toEqual([
      "compaction_started",
      "retry",
      "compaction_completed",
    ]);
  });

  it("replays presenter diffs, plans, and titles through the same standard updates", async () => {
    const state = services();
    state.contextServices.set("tools", {
      get: () => ({
        presentCall: () => ({
          card: "diff",
          title: "Edit file.txt",
          diffs: [{ path: "file.txt", oldText: "old", newText: "new" }],
        }),
        presentResult: () => ({
          card: "diff",
          title: "Edited file.txt",
          diffs: [{ path: "file.txt", oldText: "old", newText: "new" }],
        }),
      }),
    });
    const meta = header({ id: "rich-replay", cwd: "/project" });
    state.headers.push(meta);
    state.inspections.set("rich-replay", {
      meta,
      events: [
        {
          type: "user/message",
          seq: 0,
          time: 1,
          surfaceOp: "append",
          data: {
            id: "user-1",
            role: "user",
            source: { kind: "user" },
            content: [{ type: "text", text: "question" }],
          },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 2,
          data: { turn: 1, step: 1, callId: "call-1", name: "edit", arguments: "{}" },
        },
        {
          type: "tool/result",
          seq: 2,
          time: 3,
          surfaceOp: "append",
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "result",
              role: "tool",
              source: { kind: "tool", callId: "call-1", tool: "edit" },
              toolCallId: "call-1",
              content: [],
            },
          },
        },
        {
          type: "todo/write",
          seq: 3,
          time: 4,
          data: { todos: [{ content: "Ship it", status: "completed" }] },
        },
        { type: "session/title", seq: 4, time: 5, data: { title: "Done" } },
      ] as unknown as SessionEvent[],
    });

    const replay = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "rich-replay",
    });
    const updates = replay.updates as SessionNotification[];
    expect(updates.map((notification) => notification.update.sessionUpdate)).toEqual([
      "user_message_chunk",
      "tool_call",
      "tool_call_update",
      "plan",
      "session_info_update",
    ]);
    expect((updates[1]!.update as { content?: unknown[] }).content).toEqual([
      { type: "diff", path: "file.txt", oldText: "old", newText: "new" },
    ]);
  });

  it("passes on the sandbox mode and reason the harness asks for", async () => {
    // The harness's own code writes the sentence, so a new wording fails here.
    const reasons: string[] = [];
    for (const host of [undefined, { name: "build-box", directory: "/work: a" }]) {
      await approveEscalation(
        {
          requestedMode: "danger-full-access",
          effectiveMode: "workspace-write",
          justification: "Copy it: to\nthe desktop",
          subject: "command",
          ...(host === undefined ? {} : { host }),
        },
        {
          approver: {
            request: async ({ reason }) => {
              reasons.push(reason);
              return "allowed-once" as const;
            },
          },
          agent: {},
          toolName: "bash",
          callId: "call-1",
        },
      );
    }
    expect(reasons).toHaveLength(2);
    for (const reason of reasons) {
      const metadata = sandboxEscalation(reason)._meta?.["sesori.ai/deepseek"];
      expect(metadata).toMatchObject({ sandboxEscalation: { mode: "danger-full-access" } });
    }
    expect(sandboxEscalation(reasons[0])._meta).toEqual({
      "sesori.ai/deepseek": {
        sandboxEscalation: { mode: "danger-full-access", reason: "Copy it: to\nthe desktop" },
      },
    });

    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const agent = state.live.get(created.sessionId)!.agent;
    state.requestPermission.mockResolvedValue({ outcome: { outcome: "selected", optionId: "allow-once" } });
    for (const reason of [reasons[0], "a hook asks", undefined]) {
      await state.invoke("approval/request", { agent, callId: "call-1", toolName: "bash", reason }, async () => "unavailable");
    }
    expect(state.requestPermission.mock.calls.map(([request]) => request._meta !== undefined)).toEqual([true, false, false]);
  });

  it("reports a shell step's exit code", async () => {
    const state = services();
    state.contextServices.set("tools", {
      get: () => ({ presentResult: () => ({ card: "terminal", output: "no such file", exitCode: 2 }) }),
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 1, callId: "call-1", name: "bash", arguments: "{}" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "result",
          role: "tool",
          source: { kind: "tool", callId: "call-1", tool: "bash" },
          toolCallId: "call-1",
          content: [],
          isError: false,
        },
      },
    });
    await expect
      .poll(() => state.updates.map(({ update }) => update))
      .toContainEqual(expect.objectContaining({ toolCallId: "call-1", rawOutput: { exitCode: 2 } }));
  });

  it("round trips owned approvals and structured questions", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    state.requestPermission.mockResolvedValueOnce({
      outcome: { outcome: "selected", optionId: "allow-once" },
    });

    await expect(
      state.invoke(
        "approval/request",
        { agent: handle.agent, callId: "call-1", toolName: "edit" },
        async () => "unavailable",
      ),
    ).resolves.toBe("allowed-once");
    expect(state.requestPermission).toHaveBeenCalledWith(
      expect.objectContaining({ sessionId: created.sessionId }),
    );

    state.extensionRequest.mockResolvedValueOnce({
      answers: [{ questionId: "q1", selectedLabels: ["Approve"] }],
    });
    await expect(
      state.askQuestion({
        agent: handle.agent,
        questions: [
          {
            id: "q1",
            question: "Proceed?",
            options: [{ label: "Approve" }, { label: "Reject" }],
            intent: { kind: "plan-review", approve: "Approve" },
          },
        ],
      }),
    ).resolves.toEqual({ answers: [{ id: "q1", selected: ["Approve"] }] });
    expect(state.extensionRequest).toHaveBeenCalledWith(
      "deepseek/ask_user_question",
      expect.objectContaining({ sessionId: created.sessionId }),
    );
  });

  it("settles an aborted question without waiting for a late client answer", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const answer = Promise.withResolvers<Record<string, unknown>>();
    state.extensionRequest.mockReturnValueOnce(answer.promise);
    const controller = new AbortController();
    const asking = state.askQuestion({
      agent: handle.agent,
      signal: controller.signal,
      questions: [{ id: "q1", question: "Proceed?" }],
    });
    await expect.poll(() => state.extensionRequest.mock.calls.length).toBe(1);

    controller.abort(new Error("synthetic question abort"));
    await expect(asking).rejects.toThrow("synthetic question abort");
    answer.resolve({ answers: [{ questionId: "q1", selectedLabels: [], customAnswer: "Later" }] });
  });

  it("does not send pre-aborted questions and orders questions after prior output", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const alreadyAborted = new AbortController();
    alreadyAborted.abort(new Error("question already withdrawn"));
    await expect(
      state.askQuestion({
        agent: handle.agent,
        signal: alreadyAborted.signal,
        questions: [{ id: "q1", question: "Obsolete?" }],
      }),
    ).rejects.toThrow("question already withdrawn");
    expect(state.extensionRequest).not.toHaveBeenCalled();

    const output = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await output.promise;
    });
    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "Context first" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    state.extensionRequest.mockResolvedValueOnce({
      answers: [{ questionId: "q2", selectedLabels: [], customAnswer: "Answer" }],
    });
    const asking = state.askQuestion({
      agent: handle.agent,
      questions: [{ id: "q2", question: "Then ask?" }],
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(state.extensionRequest).not.toHaveBeenCalled();

    output.resolve();
    await expect(asking).resolves.toEqual({
      answers: [{ id: "q2", selected: [], custom: "Answer" }],
    });
  });

  it("waits for tool presentation and aborts an obsolete permission request", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const output = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await output.promise;
    });
    const answer = Promise.withResolvers<{ outcome: { outcome: "cancelled" } }>();
    state.requestPermission.mockReturnValueOnce(answer.promise);
    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 1, callId: "call-1", name: "edit", arguments: "{}" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    const controller = new AbortController();
    const approval = state.invoke(
      "approval/request",
      { agent: handle.agent, callId: "call-1", toolName: "edit", signal: controller.signal },
      async () => "unavailable",
    ) as Promise<unknown>;
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(state.requestPermission).not.toHaveBeenCalled();

    output.resolve();
    await expect.poll(() => state.requestPermission.mock.calls.length).toBe(1);
    controller.abort(new Error("synthetic approval abort"));
    await expect(approval).resolves.toBe("unavailable");
    answer.resolve({ outcome: { outcome: "cancelled" } });

    const laterOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await laterOutput.promise;
    });
    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 2, callId: "call-2", name: "edit", arguments: "{}" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(2);
    const earlyAbort = new AbortController();
    const obsolete = state.invoke(
      "approval/request",
      { agent: handle.agent, callId: "call-2", toolName: "edit", signal: earlyAbort.signal },
      async () => "unavailable",
    ) as Promise<unknown>;
    earlyAbort.abort(new Error("approval withdrawn before presentation"));
    await expect(obsolete).resolves.toBe("unavailable");
    laterOutput.resolve();
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(state.requestPermission).toHaveBeenCalledTimes(1);
  });

  it("does not log malformed raw tool arguments", async () => {
    const state = services();
    state.contextServices.set("tools", { get: () => ({ presentCall: () => undefined }) });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const secret = "SENTINEL_RAW_TOOL_ARGUMENT";

    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 1, callId: "call-secret", name: "edit", arguments: secret },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);

    expect(state.diagnostics.join("\n")).toContain("tool arguments are not valid JSON");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("does not log payloads included in tool presenter errors", async () => {
    const state = services();
    const secret = "SENTINEL_PRESENTER_PAYLOAD";
    state.contextServices.set("tools", {
      get: () => ({
        presentCall: () => {
          throw new Error(secret);
        },
        presentResult: () => {
          throw new Error(secret);
        },
      }),
    });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    state.invoke("session/event", handle.agent.session, {
      type: "tool/call",
      data: { turn: 1, step: 1, callId: "call-secret", name: "edit", arguments: "{}" },
    });
    state.invoke("session/event", handle.agent.session, {
      type: "tool/result",
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "result-secret",
          role: "tool",
          source: { kind: "tool", callId: "call-secret", tool: "edit" },
          toolCallId: "call-secret",
          content: [{ type: "text", text: secret }],
        },
      },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(2);

    expect(state.diagnostics.join("\n")).toContain("tool call presenter failed");
    expect(state.diagnostics.join("\n")).toContain("tool result presenter failed");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("makes close drain pending prompt output and unregisters the question provider", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const output = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await output.promise;
    });
    const prompt = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    emitAssistantChunk({
      state,
      agent: handle.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "pending" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: created.sessionId }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    output.resolve();
    await closing;
    await expect(prompt).resolves.toEqual({ stopReason: "cancelled" });
    await state.agent.dispose();
    expect(() => state.askQuestion({ agent: handle.agent, questions: [] })).toThrow(
      "question provider is unavailable",
    );
  });

  it("rejects a concurrent prompt and cancels exact session admission", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const idle = Promise.withResolvers<void>();
    vi.mocked(handle.agent.whenIdle).mockReturnValue(idle.promise);
    const pending = state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "one" }] });
    await expect(
      state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "two" }] }),
    ).rejects.toThrow("already in flight");
    await state.agent.cancel({ sessionId: created.sessionId });
    idle.resolve();
    await expect(pending).resolves.toEqual({ stopReason: "cancelled" });
  });

  it("sanitizes agent execution errors in diagnostics", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const secret = "provider request and tool output";
    const pending = state.agent.prompt({ sessionId: created.sessionId, prompt: [{ type: "text", text: "question" }] });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    state.invoke("agent/error", { agent: handle.agent, turn: 1, error: new Error(secret) });

    await expect(pending).rejects.toThrow("turn output failed");
    expect(state.diagnostics.join("\n")).toContain("session agent category=execution-failed");
    expect(state.diagnostics.join("\n")).not.toContain(secret);
  });

  it("cancels image admission before the message is queued", async () => {
    const state = services();
    const saved = Promise.withResolvers<readonly unknown[]>();
    const saveImages = vi.fn(() => saved.promise);
    state.contextServices.set("attachments", { saveImages });
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const pending = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "image", data: "aW1hZ2U=", mimeType: "image/png" }],
    });
    await expect.poll(() => saveImages.mock.calls.length).toBe(1);

    await state.agent.cancel({ sessionId: created.sessionId });
    await expect(pending).resolves.toEqual({ stopReason: "cancelled" });
    expect(handle.agent.followup).not.toHaveBeenCalled();
    saved.resolve([{ id: "saved-image" }]);
  });

  it.each([
    ["blocked", "refusal"],
    ["aborted", "cancelled"],
  ] as const)("maps %s turn settlement to %s", async (kind, stopReason) => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const pending = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);

    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: {
        turn: 1,
        reason: kind === "aborted" ? { kind, reason: { kind: "user" } } : { kind },
      },
    });

    await expect(pending).resolves.toEqual({ stopReason });
  });

  it("ends a content-refused turn as refusal after its explanation, live and replayed", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const pending = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    const message = "DeepSeek refused to answer under its content safety review: image 1 was blocked";
    const turnEnd = {
      type: "turn/end",
      seq: 5,
      time: 50,
      data: { turn: 1, reason: { kind: "error", error: { code: "CONTENT_REFUSED", message } } },
    } as unknown as SessionEvent;

    state.invoke("session/event", handle.agent.session, turnEnd);

    await expect(pending).resolves.toEqual({ stopReason: "refusal" });
    const chunks = () => state.updates.filter((item) => item.update.sessionUpdate === "agent_message_chunk");
    const [live] = chunks();
    expect(chunks()).toHaveLength(1);
    expect(live).toMatchObject({
      sessionId: created.sessionId,
      update: { messageId: expect.stringMatching(/^deepseek-refusal-/), content: { type: "text", text: message } },
    });

    (handle.agent.session as unknown as { events: SessionEvent[] }).events.push(turnEnd);
    state.updates.length = 0;
    await state.agent.loadSession({ sessionId: created.sessionId, cwd: "/project", mcpServers: [] });
    expect(chunks()).toEqual([expect.objectContaining({ update: live?.update })]);
  });

  it("settles a content-refused prompt when its explanation cannot be sent", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const handle = state.live.get(created.sessionId)!;
    const pending = state.agent.prompt({
      sessionId: created.sessionId,
      prompt: [{ type: "text", text: "question" }],
    });
    await expect.poll(() => vi.mocked(handle.agent.followup).mock.calls.length).toBe(1);
    state.sessionUpdate.mockRejectedValueOnce(new Error("client went away"));

    state.invoke("session/event", handle.agent.session, {
      type: "turn/end",
      data: { turn: 1, reason: { kind: "error", error: { code: "CONTENT_REFUSED", message: "refused" } } },
    });

    await expect(pending).rejects.toThrow();
    expect(state.diagnostics.join("\n")).toContain("client went away");
  });

  it("replays tool identity and status without exposing raw arguments or results", async () => {
    const state = services();
    const meta = header({ id: "tools", cwd: "/project" });
    const sentinel = "SENTINEL_RAW_TOOL_CONTENT";
    state.headers.push(meta);
    state.inspections.set("tools", {
      meta,
      events: [
        {
          type: "assistant/message",
          seq: 0,
          time: 1,
          surfaceOp: "append",
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "assistant-tool",
              role: "assistant",
              source: { kind: "model", provider: "synthetic", model: "synthetic" },
              content: [
                { type: "tool-call", id: "call-1", name: "read_file", arguments: sentinel },
              ],
            },
          },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 2,
          data: { turn: 1, step: 1, callId: "call-1", name: "read_file", arguments: sentinel },
        },
        {
          type: "tool/result",
          seq: 2,
          time: 3,
          surfaceOp: "append",
          sourceEventSeqs: [1],
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "tool-result-1",
              role: "tool",
              source: { kind: "tool", callId: "call-1", tool: "read_file" },
              toolCallId: "call-1",
              content: [{ type: "text", text: sentinel }],
            },
          },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", {
      sessionId: "tools",
      maxMessages: 1,
    });
    expect(JSON.stringify(response)).not.toContain(sentinel);
    expect(response.updates).toEqual([
      {
        sessionId: "tools",
        _meta: { "sesori.ai/deepseek": { messageCreatedAt: 2 } },
        update: {
          sessionUpdate: "tool_call",
          toolCallId: "call-1",
          title: "read_file",
          status: "in_progress",
        },
      },
      {
        sessionId: "tools",
        _meta: { "sesori.ai/deepseek": { messageCreatedAt: 2 } },
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId: "call-1",
          status: "completed",
        },
      },
    ]);
  });
});

describe("sub-agent lifecycle", () => {
  async function rootWithChild(state: SessionServices, childId: string): Promise<{ root: AgentHandle; child: AgentHandle }> {
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const root = state.live.get(created.sessionId)!;
    const child = await state.context.agents.create({ sessionId: SessionId(childId), meta: { cwd: "/project" } });
    (child.agent.session.header as { parentSession?: SessionId }).parentSession = root.agent.id;
    return { root, child };
  }

  function subagentCall(state: SessionServices, root: AgentHandle, args: { callId: string; name: string; arguments: Record<string, unknown> }): void {
    state.invoke("session/event", root.agent.session, {
      type: "tool/call",
      time: 5,
      data: { turn: 1, step: 1, callId: args.callId, name: args.name, arguments: JSON.stringify(args.arguments) },
    });
  }

  async function executeDelegation(state: SessionServices, root: AgentHandle, args: { callId: string; name: string; arguments: Record<string, unknown> }, start: () => void): Promise<void> {
    await state.invoke(
      "tools/execute",
      { callId: args.callId, name: args.name, arguments: args.arguments, agent: root.agent, signal: new AbortController().signal },
      async () => {
        await Promise.resolve();
        start();
        return { isError: false, content: [] };
      },
    );
  }

  it("correlates a foreground child to its executing call, streams its transcript, and ends it in order", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-1");
    const prompt = "SENTINEL_CHILD_PROMPT";
    const call = { callId: "call-1", name: "subagent", arguments: { description: "Probe child", prompt, run_in_background: false } };
    subagentCall(state, root, call);
    await executeDelegation(state, root, call, () => {
      state.invoke("subagent/start", { runId: "run-1", provider: "spawn", id: child.agent.id, local: true });
      emitAssistantChunk({
        state,
        agent: child.agent,
        turn: 1,
        step: 1,
        chunk: { type: "text-delta", index: 0, text: "child text" },
      });
      state.invoke("subagent/end", {
        runId: "run-1",
        provider: "spawn",
        id: child.agent.id,
        local: true,
        stopReason: "completed",
        lastAssistantMessage: [{ type: "text", text: "  child answer  " }],
      });
    });
    await expect.poll(() => state.extNotifications.length).toBe(2);

    expect(state.extNotifications).toEqual([
      {
        method: "deepseek/subagent",
        params: { kind: "started", sessionId: String(root.agent.id), childSessionId: "child-1", toolCallId: "call-1", label: "Probe child", prompt, mode: "foreground" },
      },
      {
        method: "deepseek/subagent",
        params: { kind: "ended", sessionId: String(root.agent.id), childSessionId: "child-1", stopReason: "completed", summary: "child answer" },
      },
    ]);
    expect(state.updates.map((notification) => [notification.sessionId, notification.update.sessionUpdate])).toEqual([
      [String(root.agent.id), "tool_call"],
      ["child-1", "agent_message_chunk"],
    ]);
    expect(JSON.stringify(state.extNotifications)).toContain(prompt);
    expect(state.diagnostics.join("\n")).not.toContain(prompt);
    await expect(state.bindings.load({ parentId: String(root.agent.id) })).resolves.toEqual(new Map([["call-1", "child-1"]]));
  });

  it("fails closed without leaking malformed, blank, or non-scalar delegation prompts", async () => {
    const sentinel = "SENTINEL_PRIVATE_SUBAGENT_PROMPT";
    for (const [index, prompt] of [
      undefined,
      "   ",
      { private: sentinel },
      "\ud800",
      `${"p".repeat(32_768)}\ud800`,
    ].entries()) {
      const state = services();
      const { root, child } = await rootWithChild(state, `child-invalid-${index}`);
      await executeDelegation(
        state,
        root,
        {
          callId: `call-invalid-${index}`,
          name: "subagent",
          arguments: { description: "Invalid child", ...(prompt === undefined ? {} : { prompt }) },
        },
        () => {
          state.invoke("subagent/start", {
            runId: `run-invalid-${index}`,
            provider: "spawn",
            id: child.agent.id,
            local: true,
          });
        },
      );

      expect(state.extNotifications).toEqual([]);
      expect(state.diagnostics.join("\n")).toContain("sub-agent start without an executing delegation call");
      expect(state.diagnostics.join("\n")).not.toContain(sentinel);
    }
  });

  it("truncates the live tile prompt on complete Unicode scalar boundaries", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-long-prompt");
    const prompt = `  ${"p".repeat(32_767)}😀suffix  `;
    await executeDelegation(
      state,
      root,
      { callId: "call-long-prompt", name: "subagent", arguments: { description: "Long prompt", prompt } },
      () => {
        state.invoke("subagent/start", {
          runId: "run-long-prompt",
          provider: "spawn",
          id: child.agent.id,
          local: true,
        });
      },
    );

    const projectedPrompt = state.extNotifications[0]?.params.prompt;
    if (typeof projectedPrompt !== "string") throw new Error("expected a projected sub-agent prompt");
    expect(projectedPrompt).toBe(`${"p".repeat(32_767)}😀`);
    expect([...projectedPrompt]).toHaveLength(32_768);
    expect(/[\uD800-\uDFFF]/u.test(projectedPrompt)).toBe(false);
    expect(projectedPrompt).not.toMatch(/\s$/u);
  });

  it("removes trailing whitespace exposed by the prompt truncation boundary", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-boundary-whitespace");
    const visible = `${"p".repeat(32_766)}😀`;
    await executeDelegation(
      state,
      root,
      {
        callId: "call-boundary-whitespace",
        name: "subagent",
        arguments: { description: "Boundary whitespace", prompt: `${visible} \t suffix` },
      },
      () => {
        state.invoke("subagent/start", {
          runId: "run-boundary-whitespace",
          provider: "spawn",
          id: child.agent.id,
          local: true,
        });
      },
    );

    const projectedPrompt = state.extNotifications[0]?.params.prompt;
    expect(projectedPrompt).toBe(visible);
    expect(typeof projectedPrompt === "string" && !/\s$/u.test(projectedPrompt)).toBe(true);
  });

  it("normalizes outer prompt whitespace identically for live and replay", async () => {
    const rawPrompt = " \n  delegated 😀 prompt \t ";
    const expectedPrompt = "delegated 😀 prompt";
    const live = services();
    const { root, child } = await rootWithChild(live, "child-normalized-prompt");
    await executeDelegation(
      live,
      root,
      {
        callId: "call-normalized-prompt",
        name: "subagent",
        arguments: { description: "Normalized prompt", prompt: rawPrompt },
      },
      () => {
        live.invoke("subagent/start", {
          runId: "run-normalized-prompt",
          provider: "spawn",
          id: child.agent.id,
          local: true,
        });
      },
    );

    const replay = services();
    const meta = header({ id: "normalized-replay", cwd: "/project", createdAt: 1 });
    replay.headers.push(meta);
    replay.inspections.set("normalized-replay", {
      meta,
      events: [
        {
          type: "user/message",
          seq: 0,
          time: 0,
          surfaceOp: "append",
          data: {
            id: "normalized-user",
            role: "user",
            source: { kind: "user" },
            content: [{ type: "text", text: "delegate" }],
          },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 1,
          data: {
            turn: 1,
            step: 1,
            callId: "call-normalized-prompt",
            name: "subagent",
            arguments: JSON.stringify({ description: "Normalized prompt", prompt: rawPrompt }),
          },
        },
      ] as unknown as SessionEvent[],
    });
    const response = await replay.agent.extMethod("deepseek/session/history", { sessionId: "normalized-replay" });
    const replayPrompt = (response.updates as SessionNotification[])
      .map(
        (notification) =>
          (notification._meta as
            | { "sesori.ai/deepseek"?: { subagent?: { prompt?: unknown } } }
            | undefined)?.["sesori.ai/deepseek"]?.subagent?.prompt,
      )
      .find((prompt) => prompt !== undefined);
    const livePrompt = live.extNotifications[0]?.params.prompt;

    expect([livePrompt, replayPrompt]).toEqual([expectedPrompt, expectedPrompt]);
    for (const prompt of [livePrompt, replayPrompt]) {
      expect(typeof prompt === "string" && !/[\uD800-\uDFFF]/u.test(prompt) && !/\s$/u.test(prompt)).toBe(true);
    }
  });

  it("delivers a child's started notification before its first transcript update", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-ordered");
    const call = {
      callId: "call-ordered",
      name: "subagent",
      arguments: { description: "Ordered child", prompt: "p", run_in_background: false },
    };
    subagentCall(state, root, call);
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    const startDelivery = Promise.withResolvers<void>();
    state.extNotification.mockImplementationOnce(async (method: string, params: Record<string, unknown>) => {
      state.extNotifications.push({ method, params });
      await startDelivery.promise;
    });

    await executeDelegation(state, root, call, () => {
      state.invoke("subagent/start", { runId: "run-ordered", provider: "spawn", id: child.agent.id, local: true });
      emitAssistantChunk({
        state,
        agent: child.agent,
        turn: 1,
        step: 1,
        chunk: { type: "text-delta", index: 0, text: "child text" },
      });
    });
    await expect.poll(() => state.extNotification.mock.calls.length).toBe(1);
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(state.updates).toHaveLength(1);

    startDelivery.resolve();
    await expect.poll(() => state.updates.length).toBe(2);
    expect(state.updates[1]!.sessionId).toBe("child-ordered");
  });

  it("preserves pending adopted output when the child's start arrives later", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-adopted-first");
    const adoptedOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await adoptedOutput.promise;
    });
    emitAssistantChunk({
      state,
      agent: child.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "early text" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    const call = {
      callId: "call-adopted-first",
      name: "subagent",
      arguments: { description: "Adopted child", prompt: "p", run_in_background: false },
    };
    await executeDelegation(state, root, call, () => {
      state.invoke("subagent/start", { runId: "run-adopted-first", provider: "spawn", id: child.agent.id, local: true });
    });
    expect(state.extNotification).not.toHaveBeenCalled();
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: String(root.agent.id) }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    adoptedOutput.resolve();
    await closing;
    expect(state.extNotifications).toEqual([
      {
        method: "deepseek/subagent",
        params: {
          kind: "started",
          sessionId: String(root.agent.id),
          childSessionId: "child-adopted-first",
          toolCallId: "call-adopted-first",
          label: "Adopted child",
          prompt: "p",
          mode: "foreground",
        },
      },
    ]);
  });

  it("reads an active child's history from its resident session", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-history");
    const call = {
      callId: "call-history",
      name: "subagent",
      arguments: { description: "History child", prompt: "p", run_in_background: false },
    };
    subagentCall(state, root, call);
    await executeDelegation(state, root, call, () => {
      state.invoke("subagent/start", { runId: "run-history", provider: "spawn", id: child.agent.id, local: true });
    });
    const residentEvent = {
      type: "assistant/message",
      seq: 0,
      time: 10,
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "child-answer",
          role: "assistant",
          source: { kind: "model", provider: "synthetic", model: "synthetic" },
          content: [{ type: "text", text: "resident child text" }],
        },
      },
    } as unknown as SessionEvent;
    (child.agent.session as unknown as { events: SessionEvent[] }).events.push(residentEvent);
    state.invoke("session/event", child.agent.session, residentEvent);

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "child-history" });

    expect((response.updates as SessionNotification[]).map((notification) => notification.update.sessionUpdate)).toEqual([
      "agent_message_chunk",
    ]);
    expect(JSON.stringify(response)).toContain("resident child text");
  });

  it("retains settled child history until its session flush completes", async () => {
    const state = services();
    const { child } = await rootWithChild(state, "child-flushing");
    state.invoke("subagent/start", { runId: "run-flushing", provider: "spawn", id: child.agent.id, local: true });
    const residentEvent = {
      type: "assistant/message",
      seq: 0,
      time: 10,
      surfaceOp: "append",
      data: {
        turn: 1,
        step: 1,
        message: {
          id: "flushing-answer",
          role: "assistant",
          source: { kind: "model", provider: "synthetic", model: "synthetic" },
          content: [{ type: "text", text: "not persisted yet" }],
        },
      },
    } as unknown as SessionEvent;
    (child.agent.session as unknown as { events: SessionEvent[] }).events.push(residentEvent);
    state.invoke("session/event", child.agent.session, residentEvent);
    const flushed = Promise.withResolvers<boolean>();
    state.flush.mockReturnValueOnce(flushed.promise);

    state.invoke("subagent/end", {
      runId: "run-flushing",
      provider: "spawn",
      id: child.agent.id,
      local: true,
      stopReason: "completed",
    });
    await expect.poll(() => state.flush.mock.calls.length).toBe(1);
    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "child-flushing" });

    expect(JSON.stringify(response)).toContain("not persisted yet");
    flushed.resolve(true);
    await new Promise<void>((resolve) => setImmediate(resolve));
  });

  it("makes root close drain pending child transcript output", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-closing");
    const call = {
      callId: "call-closing",
      name: "subagent",
      arguments: { description: "Closing child", prompt: "p", run_in_background: false },
    };
    subagentCall(state, root, call);
    await executeDelegation(state, root, call, () => {
      state.invoke("subagent/start", { runId: "run-closing", provider: "spawn", id: child.agent.id, local: true });
    });
    await expect.poll(() => state.extNotifications.length).toBe(1);
    const childOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await childOutput.promise;
    });
    emitAssistantChunk({
      state,
      agent: child.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "pending" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(2);
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: String(root.agent.id) }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    childOutput.resolve();
    await closing;
    expect(closeCompleted).toBe(true);
  });

  it("makes root close collect and drain active nested descendants", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-nested-close");
    state.invoke("subagent/start", { runId: "run-parent-close", provider: "spawn", id: child.agent.id, local: true });
    const grandchild = await state.context.agents.create({
      sessionId: SessionId("grandchild-nested-close"),
      meta: { cwd: "/project" },
    });
    (grandchild.agent.session.header as { parentSession?: SessionId }).parentSession = child.agent.id;
    state.invoke("subagent/start", { runId: "run-grandchild-close", provider: "spawn", id: grandchild.agent.id, local: true });
    const nestedOutput = Promise.withResolvers<void>();
    state.sessionUpdate.mockImplementationOnce(async (notification: SessionNotification) => {
      state.updates.push(notification);
      await nestedOutput.promise;
    });
    emitAssistantChunk({
      state,
      agent: grandchild.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "pending" },
    });
    await expect.poll(() => state.sessionUpdate.mock.calls.length).toBe(1);
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: String(root.agent.id) }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    nestedOutput.resolve();
    await closing;
    // The native drain detaches the descendant's live session.
    await grandchild.dispose();
    await expect(
      state.agent.extMethod("deepseek/session/history", { sessionId: "grandchild-nested-close" }),
    ).rejects.toThrow("unknown session");
  });

  it("preserves another root's children when its concurrent close fails", async () => {
    const state = services();
    const { root: successfulRoot, child: successfulChild } = await rootWithChild(state, "child-successful-close");
    const failingCreated = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const failingRoot = state.live.get(failingCreated.sessionId)!;
    const failingChild = await state.context.agents.create({
      sessionId: SessionId("child-failing-close"),
      meta: { cwd: "/project" },
    });
    (failingChild.agent.session.header as { parentSession?: SessionId }).parentSession = failingRoot.agent.id;
    state.invoke("subagent/start", { runId: "run-successful-close", provider: "spawn", id: successfulChild.agent.id, local: true });
    state.invoke("subagent/start", { runId: "run-failing-close", provider: "spawn", id: failingChild.agent.id, local: true });
    const disposeStarted = Promise.withResolvers<void>();
    const releaseDispose = Promise.withResolvers<void>();
    vi.mocked(failingRoot.dispose).mockImplementationOnce(async () => {
      disposeStarted.resolve();
      await releaseDispose.promise;
      throw new Error("synthetic disposal failure");
    });
    const failingClose = expect(
      state.agent.closeSession({ sessionId: failingCreated.sessionId }),
    ).rejects.toThrow("unable to close DeepSeek session");
    await disposeStarted.promise;

    await state.agent.closeSession({ sessionId: String(successfulRoot.agent.id) });
    releaseDispose.resolve();
    await failingClose;

    // A child still registered under the failed root remains a valid stop target.
    await expect(state.agent.extMethod("deepseek/session/stop", {
      kind: "child", sessionId: String(failingRoot.agent.id), childSessionId: "child-failing-close",
    })).resolves.toEqual({ workKept: true });
  });

  it("announces both pinned delegation tools as background children by default", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-bg");
    const other = await state.context.agents.create({ sessionId: SessionId("child-fork"), meta: { cwd: "/project" } });
    (other.agent.session.header as { parentSession?: SessionId }).parentSession = root.agent.id;
    const background = { callId: "call-bg", name: "subagent", arguments: { description: "Background child", prompt: "p" } };
    const fork = { callId: "call-fork", name: "subagent_fork", arguments: { description: "Forked child", prompt: "p" } };
    subagentCall(state, root, background);
    subagentCall(state, root, fork);
    await executeDelegation(state, root, background, () => {
      state.invoke("subagent/start", { runId: "run-bg", provider: "spawn", id: child.agent.id, local: true });
    });
    await executeDelegation(state, root, fork, () => {
      state.invoke("subagent/start", { runId: "run-fork", provider: "fork", id: other.agent.id, local: true });
    });
    await expect.poll(() => state.extNotifications.length).toBe(2);

    expect(state.extNotifications.map((item) => item.params)).toEqual([
      expect.objectContaining({ kind: "started", childSessionId: "child-bg", toolCallId: "call-bg", prompt: "p", mode: "background" }),
      expect.objectContaining({ kind: "started", childSessionId: "child-fork", toolCallId: "call-fork", prompt: "p", mode: "background" }),
    ]);
  });

  it("logs a start without an executing delegation call and still streams the child", async () => {
    const state = services();
    const { child } = await rootWithChild(state, "child-resumed");
    state.invoke("subagent/start", { runId: "run-2", provider: "spawn", id: child.agent.id, local: true });
    emitAssistantChunk({
      state,
      agent: child.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "resumed text" },
    });
    state.invoke("subagent/end", {
      runId: "run-2",
      provider: "spawn",
      id: child.agent.id,
      local: true,
      stopReason: "completed",
    });
    await expect.poll(() => state.updates.length).toBe(1);
    await new Promise<void>((resolve) => setImmediate(resolve));

    expect(state.extNotifications).toEqual([]);
    expect(state.updates[0]!.sessionId).toBe("child-resumed");
    expect(state.diagnostics.join("")).toContain("sub-agent start without an executing delegation call");
  });

  it("projects events of a descendant it never saw start by walking parentSession", async () => {
    const state = services();
    const { root, child } = await rootWithChild(state, "child-quiet");
    const grandchild = await state.context.agents.create({ sessionId: SessionId("grandchild-quiet"), meta: { cwd: "/project" } });
    (grandchild.agent.session.header as { parentSession?: SessionId }).parentSession = child.agent.id;
    emitAssistantChunk({
      state,
      agent: grandchild.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "deep text" },
    });
    await expect.poll(() => state.updates.length).toBe(1);

    expect(state.updates[0]!.sessionId).toBe("grandchild-quiet");
    expect(String(root.agent.id)).not.toBe("grandchild-quiet");
  });

  it("adopts descendants deeper than sixteen parent sessions", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    let parentId = SessionId(created.sessionId);
    let deepest: Agent | undefined;
    for (let depth = 1; depth <= 20; depth += 1) {
      const descendant = await state.context.agents.create({
        sessionId: SessionId(`deep-child-${depth}`),
        meta: { cwd: "/project" },
      });
      (descendant.agent.session.header as { parentSession?: SessionId }).parentSession = parentId;
      parentId = descendant.agent.id;
      deepest = descendant.agent;
    }
    if (deepest === undefined) throw new Error("test hierarchy was not created");

    emitAssistantChunk({
      state,
      agent: deepest,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "deep text" },
    });
    await expect.poll(() => state.updates.length).toBe(1);

    expect(state.updates[0]!.sessionId).toBe("deep-child-20");
  });

  it("rejects cyclic parent chains while adopting descendants", async () => {
    const state = services();
    await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const first = await state.context.agents.create({ sessionId: SessionId("cycle-first"), meta: { cwd: "/project" } });
    const second = await state.context.agents.create({ sessionId: SessionId("cycle-second"), meta: { cwd: "/project" } });
    (first.agent.session.header as { parentSession?: SessionId }).parentSession = second.agent.id;
    (second.agent.session.header as { parentSession?: SessionId }).parentSession = first.agent.id;

    emitAssistantChunk({
      state,
      agent: first.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "dropped" },
    });

    expect(state.updates).toEqual([]);
  });

  it("ignores children of agents this connection does not own", async () => {
    const state = services();
    const foreign = await state.context.agents.create({ sessionId: SessionId("foreign-child"), meta: { cwd: "/project" } });
    (foreign.agent.session.header as { parentSession?: SessionId }).parentSession = SessionId("foreign-root");
    state.invoke("subagent/start", { runId: "run-3", provider: "spawn", id: foreign.agent.id, local: true });
    emitAssistantChunk({
      state,
      agent: foreign.agent,
      turn: 1,
      step: 1,
      chunk: { type: "text-delta", index: 0, text: "dropped" },
    });
    state.invoke("subagent/end", { runId: "run-3", provider: "spawn", id: foreign.agent.id, local: true, stopReason: "completed" });
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(state.extNotifications).toEqual([]);
    expect(state.updates).toEqual([]);
  });

  it("folds delegation identity and settlement into the parent's replayed tool calls", async () => {
    const state = services();
    const meta = header({ id: "parent", cwd: "/project", createdAt: 1 });
    state.headers.push(meta);
    const toolResult = (args: { seq: number; time: number; callId: string; text: string }) => ({
      type: "tool/result",
      seq: args.seq,
      time: args.time,
      surfaceOp: "append",
      sourceEventSeqs: [args.seq - 1],
      data: {
        turn: 1,
        step: 1,
        message: {
          id: `result-${args.callId}`,
          role: "tool",
          source: { kind: "tool", callId: args.callId },
          toolCallId: args.callId,
          content: [{ type: "text", text: args.text }],
        },
      },
    });
    state.inspections.set("parent", {
      meta,
      events: [
        {
          type: "user/message",
          seq: 0,
          time: 1,
          surfaceOp: "append",
          data: { id: "user-1", role: "user", source: { kind: "user" }, content: [{ type: "text", text: "delegate" }] },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 10,
          data: { turn: 1, step: 1, callId: "call-bg", name: "subagent", arguments: JSON.stringify({ description: "Background child", prompt: "background prompt" }) },
        },
        toolResult({ seq: 2, time: 12, callId: "call-bg", text: "started subagent bg-child" }),
        {
          type: "tool/call",
          seq: 3,
          time: 100,
          data: { turn: 1, step: 1, callId: "call-fork", name: "subagent_fork", arguments: JSON.stringify({ description: "Fork child", prompt: "fork prompt" }) },
        },
        toolResult({ seq: 4, time: 200, callId: "call-fork", text: "started subagent fork-child" }),
        {
          type: "user/message",
          seq: 5,
          time: 300,
          surfaceOp: "append",
          data: {
            id: "notice-1",
            role: "user",
            source: {
              kind: "subagent-settled",
              form: "notice",
              summary: "Background subagent bg-child was stopped before it finished.",
              senderSessionId: "bg-child",
            },
            content: [{ type: "text", text: "SENTINEL_SETTLEMENT_CONTENT" }],
          },
        },
        {
          type: "user/message",
          seq: 6,
          time: 400,
          surfaceOp: "append",
          data: {
            id: "notice-2",
            role: "user",
            source: {
              kind: "subagent-settled",
              form: "notice",
              summary: "Subagent fork-child finished and will do no further work unless you send it more.",
              senderSessionId: "fork-child",
            },
            content: [{ type: "text", text: "SENTINEL_SETTLEMENT_CONTENT" }],
          },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "parent" });
    const subagentMeta = (notification: SessionNotification) =>
      (notification._meta as { "sesori.ai/deepseek": { subagent?: unknown } })["sesori.ai/deepseek"].subagent;
    expect(JSON.stringify(response)).not.toContain("SENTINEL_SETTLEMENT_CONTENT");
    expect((response.updates as SessionNotification[]).map((notification) => [notification.update.sessionUpdate, subagentMeta(notification)])).toEqual([
      ["user_message_chunk", undefined],
      ["tool_call", { label: "Background child", prompt: "background prompt", mode: "background" }],
      ["tool_call_update", { label: "Background child", prompt: "background prompt", mode: "background", childSessionId: "bg-child" }],
      ["tool_call", { label: "Fork child", prompt: "fork prompt", mode: "background" }],
      ["tool_call_update", { label: "Fork child", prompt: "fork prompt", mode: "background", childSessionId: "fork-child" }],
      ["tool_call_update", { label: "Background child", prompt: "background prompt", mode: "background", childSessionId: "bg-child", ended: { stopReason: "aborted" } }],
      ["tool_call_update", { label: "Fork child", prompt: "fork prompt", mode: "background", childSessionId: "fork-child", ended: { stopReason: "completed" } }],
    ]);
  });

  it("resolves named child starts through the parent catalog and keeps the exact settlement reason", async () => {
    const state = services();
    const meta = header({ id: "named-parent", cwd: "/project", createdAt: 1 });
    state.headers.push(meta);
    state.inspections.set("named-parent", {
      meta,
      events: [
        {
          type: "user/message",
          seq: 0,
          time: 1,
          surfaceOp: "append",
          data: { id: "user-named", role: "user", source: { kind: "user" }, content: [{ type: "text", text: "delegate" }] },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 10,
          data: { turn: 1, step: 1, callId: "call-named", name: "subagent_fork", arguments: JSON.stringify({ description: "Named child", prompt: "named prompt" }) },
        },
        {
          type: "subagent/catalog",
          seq: 2,
          time: 11,
          data: { version: 3, childId: "child-session", childCreatedAt: 11, name: "agent-1", mode: "continuable", label: "Named child" },
        },
        {
          type: "tool/result",
          seq: 3,
          time: 12,
          surfaceOp: "append",
          sourceEventSeqs: [1],
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "result-named",
              role: "tool",
              source: { kind: "tool", callId: "call-named" },
              toolCallId: "call-named",
              content: [{ type: "text", text: "started subagent agent-1" }],
            },
          },
        },
        {
          type: "user/message",
          seq: 4,
          time: 20,
          surfaceOp: "append",
          data: {
            id: "notice-named",
            role: "user",
            source: {
              kind: "subagent-settled",
              form: "notice",
              summary: "Background subagent agent-1 finished. It cannot receive follow-up messages.",
              stopReason: "completed",
              senderSessionId: "child-session",
            },
            content: [{ type: "text", text: "done" }],
          },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "named-parent" });
    const subagents = (response.updates as SessionNotification[]).map(
      (notification) => (notification._meta as { "sesori.ai/deepseek": { subagent?: unknown } })["sesori.ai/deepseek"].subagent,
    );
    expect(subagents).toEqual([
      undefined,
      { label: "Named child", prompt: "named prompt", mode: "background" },
      { label: "Named child", prompt: "named prompt", mode: "background", childSessionId: "child-session" },
      { label: "Named child", prompt: "named prompt", mode: "background", childSessionId: "child-session", ended: { stopReason: "completed" } },
    ]);
  });
});

describe("sub-agent lifecycle follow-ups", () => {
  it("retains a settled child and drains its nested lifecycle tail", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const root = state.live.get(created.sessionId)!;
    const child = await state.context.agents.create({ sessionId: SessionId("mid"), meta: { cwd: "/project" } });
    (child.agent.session.header as { parentSession?: SessionId }).parentSession = root.agent.id;
    const grandchild = await state.context.agents.create({ sessionId: SessionId("leaf"), meta: { cwd: "/project" } });
    (grandchild.agent.session.header as { parentSession?: SessionId }).parentSession = child.agent.id;
    await state.invoke(
      "tools/execute",
      {
        callId: "call-mid",
        name: "subagent",
        arguments: { description: "Middle", prompt: "p" },
        agent: root.agent,
        signal: new AbortController().signal,
      },
      async () => {
        state.invoke("subagent/start", { runId: "r1", provider: "spawn", id: child.agent.id, local: true });
      },
    );
    await state.invoke(
      "tools/execute",
      {
        callId: "call-leaf",
        name: "subagent",
        arguments: { description: "Leaf", prompt: "p" },
        agent: child.agent,
        signal: new AbortController().signal,
      },
      async () => {
        state.invoke("subagent/start", { runId: "r2", provider: "spawn", id: grandchild.agent.id, local: true });
      },
    );
    state.invoke("subagent/end", { runId: "r1", provider: "spawn", id: child.agent.id, local: true, stopReason: "completed" });

    // The settled middle child stays registered while its grandchild runs.
    await expect(state.agent.extMethod("deepseek/session/stop", {
      kind: "child", sessionId: "mid", childSessionId: "leaf",
    })).resolves.toEqual({ workKept: true });
    await expect.poll(() => state.extNotifications.length).toBe(3);
    const nestedEndDelivery = Promise.withResolvers<void>();
    state.extNotification.mockImplementationOnce(async (method: string, params: Record<string, unknown>) => {
      state.extNotifications.push({ method, params });
      await nestedEndDelivery.promise;
    });
    state.invoke("subagent/end", { runId: "r2", provider: "spawn", id: grandchild.agent.id, local: true, stopReason: "aborted" });
    await expect.poll(() => state.extNotification.mock.calls.length).toBe(4);
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: String(root.agent.id) }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    nestedEndDelivery.resolve();
    await closing;
    expect(
      state.extNotifications
        .filter((item) => item.params.kind === "ended")
        .map((item) => [item.params.sessionId, item.params.childSessionId]),
    ).toEqual([
      [String(root.agent.id), "mid"],
      ["mid", "leaf"],
    ]);
  });

  it("marks a failed background launch without a child id as ended", async () => {
    const state = services();
    const meta = header({ id: "failed-background", cwd: "/project", createdAt: 1 });
    state.headers.push(meta);
    state.inspections.set("failed-background", {
      meta,
      events: [
        {
          type: "user/message",
          seq: 0,
          time: 1,
          surfaceOp: "append",
          data: { id: "user", role: "user", source: { kind: "user" }, content: [{ type: "text", text: "go" }] },
        },
        {
          type: "tool/call",
          seq: 1,
          time: 2,
          data: {
            turn: 1,
            step: 1,
            callId: "call-failed",
            name: "subagent",
            arguments: JSON.stringify({ description: "Failed child", prompt: "p" }),
          },
        },
        {
          type: "tool/result",
          seq: 2,
          time: 3,
          surfaceOp: "append",
          sourceEventSeqs: [1],
          data: {
            turn: 1,
            step: 1,
            message: {
              id: "failed-result",
              role: "tool",
              source: { kind: "tool", callId: "call-failed" },
              toolCallId: "call-failed",
              isError: true,
              content: [{ type: "text", text: "unable to start subagent" }],
            },
          },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "failed-background" });
    const folds = (response.updates as SessionNotification[])
      .map((notification) =>
        (notification._meta as { "sesori.ai/deepseek"?: { subagent?: unknown } } | undefined)?.[
          "sesori.ai/deepseek"
        ]?.subagent,
      )
      .filter((fold) => fold !== undefined);

    expect(folds.at(-1)).toEqual({
      label: "Failed child",
      prompt: "p",
      mode: "background",
      ended: { stopReason: "error" },
    });
  });

  it("leaves malformed replay prompts as generic tools without leaking their values", async () => {
    const state = services();
    const meta = header({ id: "invalid-prompts", cwd: "/project", createdAt: 1 });
    const sentinel = "SENTINEL_PRIVATE_REPLAY_PROMPT";
    state.headers.push(meta);
    const call = (seq: number, callId: string, prompt: unknown, includePrompt = true) => ({
      type: "tool/call",
      seq,
      time: seq,
      data: {
        turn: 1,
        step: 1,
        callId,
        name: "subagent",
        arguments: JSON.stringify({ description: "Invalid prompt", ...(includePrompt ? { prompt } : {}) }),
      },
    });
    const result = (seq: number, callId: string) => ({
      type: "tool/result",
      seq,
      time: seq,
      surfaceOp: "append",
      sourceEventSeqs: [seq - 1],
      data: {
        turn: 1,
        step: 1,
        message: {
          id: `result-${callId}`,
          role: "tool",
          source: { kind: "tool", callId },
          toolCallId: callId,
          content: [{ type: "text", text: "failed" }],
        },
      },
    });
    state.inspections.set("invalid-prompts", {
      meta,
      events: [
        call(1, "missing", undefined, false),
        result(2, "missing"),
        call(3, "blank", "   "),
        result(4, "blank"),
        call(5, "malformed", { private: sentinel }),
        result(6, "malformed"),
        call(7, "non-scalar", "\ud800"),
        result(8, "non-scalar"),
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "invalid-prompts" });
    const folds = (response.updates as SessionNotification[])
      .map(
        (notification) =>
          (notification._meta as { "sesori.ai/deepseek"?: { subagent?: unknown } } | undefined)?.[
            "sesori.ai/deepseek"
          ]?.subagent,
      )
      .filter((fold) => fold !== undefined);

    expect(folds).toEqual([]);
    expect(JSON.stringify(response)).not.toContain(sentinel);
    expect(state.diagnostics.join("\n")).not.toContain(sentinel);
  });

  it("folds a settlement whose delegation call sits on an earlier history page", async () => {
    const state = services();
    const meta = header({ id: "paged", cwd: "/project", createdAt: 1 });
    state.headers.push(meta);
    const userMessage = (seq: number, id: string) => ({
      type: "user/message",
      seq,
      time: seq,
      surfaceOp: "append",
      data: { id, role: "user", source: { kind: "user" }, content: [{ type: "text", text: "go" }] },
    });
    state.inspections.set("paged", {
      meta,
      events: [
        userMessage(0, "u1"),
        { type: "tool/call", seq: 1, time: 1, data: { turn: 1, step: 1, callId: "call-bg", name: "subagent", arguments: JSON.stringify({ description: "Paged child", prompt: "p" }) } },
        {
          type: "tool/result",
          seq: 2,
          time: 2,
          surfaceOp: "append",
          sourceEventSeqs: [1],
          data: { turn: 1, step: 1, message: { id: "r1", role: "tool", source: { kind: "tool", callId: "call-bg" }, toolCallId: "call-bg", content: [{ type: "text", text: "started subagent paged-child" }] } },
        },
        userMessage(3, "u2"),
        {
          type: "user/message",
          seq: 4,
          time: 4,
          surfaceOp: "append",
          data: { id: "n1", role: "user", source: { kind: "subagent-settled", form: "notice", summary: "Background subagent paged-child finished and will do no further work unless you send it more.", senderSessionId: "paged-child" }, content: [{ type: "text", text: "closing" }] },
        },
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "paged", maxMessages: 1 });
    expect(response.hasMore).toBe(true);
    expect((response.updates as SessionNotification[]).map((notification) => [notification.update.sessionUpdate, (notification._meta as { "sesori.ai/deepseek"?: { subagent?: unknown } } | undefined)?.["sesori.ai/deepseek"]?.subagent])).toEqual([
      ["user_message_chunk", undefined],
      ["tool_call_update", { label: "Paged child", prompt: "p", mode: "background", childSessionId: "paged-child", ended: { stopReason: "completed" } }],
    ]);
  });
});

describe("sub-agent lifecycle second review", () => {
  it("serializes a registered child's interactions and drains them on close", async () => {
    const state = services();
    const created = await state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const root = state.live.get(created.sessionId)!;
    const child = await state.context.agents.create({ sessionId: SessionId("child-ask"), meta: { cwd: "/project" } });
    (child.agent.session.header as { parentSession?: SessionId }).parentSession = root.agent.id;
    state.invoke("subagent/start", { runId: "r", provider: "spawn", id: child.agent.id, local: true });
    const permissionResponse = Promise.withResolvers<{ outcome: { outcome: "selected"; optionId: string } }>();
    state.requestPermission.mockReturnValueOnce(permissionResponse.promise);
    state.extensionRequest.mockResolvedValueOnce({
      answers: [{ questionId: "q1", selectedLabels: [], customAnswer: "Answer" }],
    });

    const permission = state.invoke(
      "approval/request",
      { agent: child.agent, callId: "call-x" },
      async () => "unavailable",
    ) as Promise<unknown>;
    const question = state.askQuestion({
      agent: child.agent,
      questions: [{ id: "q1", question: "Proceed?" }],
    });
    await expect.poll(() => state.requestPermission.mock.calls.length).toBe(1);
    expect(state.extensionRequest).not.toHaveBeenCalled();
    let closeCompleted = false;
    const closing = state.agent.closeSession({ sessionId: created.sessionId }).then(() => {
      closeCompleted = true;
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(closeCompleted).toBe(false);

    permissionResponse.resolve({ outcome: { outcome: "selected", optionId: "allow-once" } });
    await expect(permission).resolves.toBe("allowed-once");
    await expect(question).resolves.toEqual({
      answers: [{ id: "q1", selected: [], custom: "Answer" }],
    });
    await closing;
    expect(state.requestPermission).toHaveBeenCalledWith(expect.objectContaining({ sessionId: "child-ask" }));
  });

  it("binds replayed foreground children through recorded bindings and keeps their stop reasons", async () => {
    const state = services();
    const meta = header({ id: "mixed", cwd: "/project", createdAt: 1 });
    state.headers.push(meta);
    await state.bindings.record({ parentId: "mixed", toolCallId: "bg", childSessionId: "bg-child" });
    await state.bindings.record({ parentId: "mixed", toolCallId: "fg", childSessionId: "fg-child" });
    const result = (seq: number, callId: string, text: string, isError = false) => ({
      type: "tool/result",
      seq,
      time: seq * 10,
      surfaceOp: "append",
      sourceEventSeqs: [seq - 2],
      data: { turn: 1, step: 1, message: { id: `r-${callId}`, role: "tool", source: { kind: "tool", callId }, toolCallId: callId, isError, content: [{ type: "text", text }] } },
    });
    state.inspections.set("mixed", {
      meta,
      events: [
        { type: "user/message", seq: 0, time: 1, surfaceOp: "append", data: { id: "u", role: "user", source: { kind: "user" }, content: [{ type: "text", text: "go" }] } },
        { type: "tool/call", seq: 1, time: 10, data: { turn: 1, step: 1, callId: "bg", name: "subagent", arguments: JSON.stringify({ description: "Background", prompt: "p" }) } },
        { type: "tool/call", seq: 2, time: 11, data: { turn: 1, step: 1, callId: "fg", name: "subagent", arguments: JSON.stringify({ description: "Foreground", prompt: "p", run_in_background: false }) } },
        result(3, "bg", "started subagent bg-child"),
        result(4, "fg", "subagent run was cancelled\nPartial output before the run ended:\nsecret", true),
      ] as unknown as SessionEvent[],
    });

    const response = await state.agent.extMethod("deepseek/session/history", { sessionId: "mixed" });
    const folds = (response.updates as SessionNotification[]).map((notification) => (notification._meta as { "sesori.ai/deepseek"?: { subagent?: unknown } } | undefined)?.["sesori.ai/deepseek"]?.subagent).filter((fold) => fold !== undefined);
    expect(JSON.stringify(response)).not.toContain("secret");
    expect(folds.at(-1)).toEqual({ label: "Foreground", prompt: "p", mode: "foreground", childSessionId: "fg-child", ended: { stopReason: "aborted" } });
  });
});

describe("sub-agent interrupt", () => {
  async function registered(args: { state: SessionServices; childId: string; background: boolean }) {
    const created = await args.state.agent.newSession({ cwd: "/project", mcpServers: [] });
    const root = args.state.live.get(created.sessionId)!;
    const child = await args.state.context.agents.create({
      sessionId: SessionId(args.childId),
      meta: { cwd: "/project" },
    });
    (child.agent.session.header as { parentSession?: SessionId }).parentSession = root.agent.id;
    await args.state.invoke(
      "tools/execute",
      {
        callId: `call-${args.childId}`,
        name: "subagent",
        arguments: { description: "Child", prompt: "p", run_in_background: args.background },
        agent: root.agent,
        signal: new AbortController().signal,
      },
      async () => {
        args.state.invoke("subagent/start", { runId: `run-${args.childId}`, provider: "spawn", id: child.agent.id, local: true });
      },
    );
    return { root, child };
  }

  it("interrupts a continuable child with user authority scoped to its parent", async () => {
    const state = services();
    const interrupt = vi.fn();
    state.contextServices.set("subagents", { interrupt });
    const { root } = await registered({ state, childId: "child-cont", background: true });

    await expect(state.agent.extMethod("deepseek/subagent/interrupt", { sessionId: String(root.agent.id), childSessionId: "child-cont" })).resolves.toEqual({ result: "interrupted" });
    expect(interrupt).toHaveBeenCalledWith("child-cont", { kind: "user", parentSessionId: root.agent.id });
  });

  it("reports one-shot children as not cancellable and foreign children as unknown", async () => {
    const state = services();
    const interrupt = vi.fn();
    state.contextServices.set("subagents", { interrupt });
    const { root } = await registered({ state, childId: "child-once", background: false });

    await expect(state.agent.extMethod("deepseek/subagent/interrupt", { sessionId: String(root.agent.id), childSessionId: "child-once" })).resolves.toEqual({ result: "not_cancellable" });
    await expect(state.agent.extMethod("deepseek/subagent/interrupt", { sessionId: String(root.agent.id), childSessionId: "nobody" })).resolves.toEqual({ result: "unknown_child" });
    await expect(state.agent.extMethod("deepseek/subagent/interrupt", { sessionId: "other-root", childSessionId: "child-once" })).resolves.toEqual({ result: "unknown_child" });
    await expect(state.agent.extMethod("deepseek/subagent/interrupt", { sessionId: String(root.agent.id) })).rejects.toThrow("invalid DeepSeek sub-agent interrupt request");
    expect(interrupt).not.toHaveBeenCalled();
  });
});
