import { join } from "node:path";
import { Readable, Writable } from "node:stream";
import {
  agent as acpAgent,
  methods,
  ndJsonStream,
  type AgentConnection,
  type AgentContext,
  type Stream,
} from "@agentclientprotocol/sdk/unstable";
import { Context, type Fiber } from "@deepseek-ai/cordis";
import { formatDiagnostic } from "./errors.js";
import {
  bootRuntime,
  RUNTIME_READY_KEY,
  type RuntimeProfileFallbackReporter,
} from "./runtime.js";
import { DurableSessionAgent, type AcpClientConnection } from "./sessions.js";
import { createFileSubagentBindingStore, type SubagentBindingStore } from "./subagent_bindings.js";

export interface DiagnosticWriter {
  write(message: string): unknown;
}

export interface SignalSource {
  once(signal: NodeJS.Signals, listener: () => void): unknown;
  off(signal: NodeJS.Signals, listener: () => void): unknown;
}

export type RuntimeBoot = (args: {
  stateDir: string;
  prepare: (context: Context) => Promise<void> | void;
  onProfileFallback: RuntimeProfileFallbackReporter;
  abortSignal: AbortSignal;
}) => Promise<Context>;

const AcpSdkDiagnostic = {
  ErrorNotification: "Error handling notification",
  InvalidMessage: "Invalid message",
  UnknownResponse: "Got response to unknown request",
} as const;

const acpSdkDiagnostics = new Set<string>(Object.values(AcpSdkDiagnostic));

function installAcpDiagnosticSanitizer(args: { diagnostics: DiagnosticWriter }): () => void {
  const original = console.error;
  const sanitized = (...values: unknown[]): void => {
    const category = values[0];
    if (typeof category === "string" && acpSdkDiagnostics.has(category)) {
      args.diagnostics.write(`sesori-deepseek-acp: acp_sdk: ${category}\n`);
      return;
    }
    original(...values);
  };
  console.error = sanitized;
  return () => {
    if (console.error === sanitized) console.error = original;
  };
}

export interface AcpServer {
  connection: AgentConnection;
  dispose(): Promise<void>;
}

export function acpClientConnection(client: AgentContext): AcpClientConnection {
  return {
    sessionUpdate: (params) => client.notify(methods.client.session.update, params),
    requestPermission: (params) => client.request(methods.client.session.requestPermission, params),
    extMethod: (method, params) => client.request<Record<string, unknown>>(method, params),
    extNotification: (method, params) => client.notify(method, params),
  };
}

/** Connects a durable session agent, created once per connection, to an ACP stream. */
export function connectDurableSessionAgent(args: {
  stream: Stream;
  createAgent: (connection: AcpClientConnection) => DurableSessionAgent;
}): { connection: AgentConnection; agent: DurableSessionAgent } {
  let created: DurableSessionAgent | undefined;
  const current = (): DurableSessionAgent => {
    if (created === undefined) throw new Error("ACP agent is not connected");
    return created;
  };
  const connection = acpAgent({ name: "sesori-deepseek-acp" })
    .onConnect((active) => {
      created = args.createAgent(acpClientConnection(active.client));
    })
    .onRequest(methods.agent.initialize, ({ params }) => current().initialize(params))
    .onRequest(methods.agent.authenticate, ({ params }) => current().authenticate(params))
    .onRequest(methods.agent.session.list, ({ params }) => current().listSessions(params))
    .onRequest(methods.agent.session.new, ({ params }) => current().newSession(params))
    .onRequest(methods.agent.session.load, ({ params }) => current().loadSession(params))
    .onRequest(methods.agent.session.close, ({ params }) => current().closeSession(params))
    .onRequest(methods.agent.session.setConfigOption, ({ params }) => current().setSessionConfigOption(params))
    .onRequest(methods.agent.session.prompt, ({ params }) => current().prompt(params))
    .onNotification(methods.agent.session.cancel, ({ params }) => current().cancel(params))
    .onRequest("*", ({ method, params }) => current().extMethod(method, params as Record<string, unknown>))
    .connect(args.stream);
  return { connection, agent: current() };
}

class RuntimeStartupCancelledError extends Error {
  constructor() {
    super("Runtime startup was cancelled by a termination signal");
    this.name = "RuntimeStartupCancelledError";
  }
}

function causedByRuntimeStartupCancellation(args: { error: unknown }): boolean {
  const seen = new Set<Error>();
  let error = args.error;
  while (error instanceof Error && !seen.has(error)) {
    if (error instanceof RuntimeStartupCancelledError) return true;
    seen.add(error);
    error = error.cause;
  }
  return false;
}

interface AcpOutputGuard {
  output: Writable;
  restore(): void;
}

function guardAcpOutput(args: {
  diagnostics: DiagnosticWriter;
  output: Writable;
}): AcpOutputGuard {
  if (args.output !== process.stdout) return { output: args.output, restore: () => undefined };

  const originalWrite = process.stdout.write;
  const output = new Writable({
    write(chunk, encoding, callback) {
      try {
        originalWrite.call(process.stdout, chunk, encoding, callback);
      } catch (error) {
        callback(error instanceof Error ? error : new Error(String(error)));
      }
    },
  });
  let warningWritten = false;
  const suppressedWrite = ((
    _chunk: string | Uint8Array,
    encodingOrCallback?: BufferEncoding | (() => void),
    callback?: () => void,
  ): boolean => {
    if (!warningWritten) {
      warningWritten = true;
      args.diagnostics.write(
        "sesori-deepseek-acp: warning: unframed runtime stdout was suppressed to preserve ACP framing\n",
      );
    }
    const completion = typeof encodingOrCallback === "function" ? encodingOrCallback : callback;
    if (completion !== undefined) queueMicrotask(completion);
    return true;
  }) as typeof process.stdout.write;
  process.stdout.write = suppressedWrite;
  return {
    output,
    restore: () => {
      if (process.stdout.write === suppressedWrite) process.stdout.write = originalWrite;
    },
  };
}

export function startAcpServer(args: {
  stream: Stream;
  diagnostics: DiagnosticWriter;
  context: Context;
  bindings: SubagentBindingStore;
}): AcpServer {
  const restoreDiagnostics = installAcpDiagnosticSanitizer({ diagnostics: args.diagnostics });
  try {
    const { connection, agent } = connectDurableSessionAgent({
      stream: args.stream,
      createAgent: (client) => new DurableSessionAgent({
        context: args.context,
        connection: client,
        diagnostics: args.diagnostics,
        bindings: args.bindings,
      }),
    });
    void connection.closed.then(restoreDiagnostics, restoreDiagnostics);
    return {
      connection,
      dispose: () => agent.dispose(),
    };
  } catch (error) {
    restoreDiagnostics();
    throw error;
  }
}

interface ServeStdioArguments {
  stateDir: string;
  input: Readable;
  output: Writable;
  diagnostics: DiagnosticWriter;
  signalSource?: SignalSource;
  runtimeBoot?: RuntimeBoot;
}

async function runStdioServer(args: ServeStdioArguments): Promise<void> {
  const input = Readable.toWeb(args.input) as unknown as ReadableStream<Uint8Array>;
  const stream = ndJsonStream(Writable.toWeb(args.output), input);
  const signalSource = args.signalSource ?? process;
  let context: Context | undefined;
  let server: AcpServer | undefined;
  const shutdown = new AbortController();
  const closeInput = (): void => {
    shutdown.abort();
    args.input.destroy();
    if (server === undefined) void context?.fiber.dispose().catch(() => undefined);
  };
  signalSource.once("SIGINT", closeInput);
  signalSource.once("SIGTERM", closeInput);
  let connection: AgentConnection | undefined;
  let transportFiber: Fiber | undefined;
  let transportShutdown: Promise<void> | undefined;
  let operationFailure: unknown;
  try {
    const runRuntime = args.runtimeBoot ?? bootRuntime;
    context = await runRuntime({
      stateDir: args.stateDir,
      abortSignal: shutdown.signal,
      onProfileFallback: ({ error }) => {
        args.diagnostics.write(`sesori-deepseek-acp: warning: ${formatDiagnostic({ error })}\n`);
      },
      prepare: async (bootContext) => {
        context = bootContext;
        if (shutdown.signal.aborted) {
          await bootContext.fiber.dispose();
          throw new RuntimeStartupCancelledError();
        }
        transportFiber = bootContext.inject(
          [RUNTIME_READY_KEY, "agents", "sessionPersistence", "subagents"],
          (transportContext) => {
            server = startAcpServer({
              stream,
              diagnostics: args.diagnostics,
              context: transportContext,
              bindings: createFileSubagentBindingStore({ root: join(args.stateDir, "subagent-bindings") }),
            });
            connection = server.connection;
            const activeServer = server;
            const activeConnection = connection;
            transportContext.effect(
              () => async () => {
                args.input.destroy();
                await activeConnection.closed.catch(() => undefined);
                await activeServer.dispose();
              },
              "sesori.acp",
            );
            transportShutdown = activeConnection.closed
              .then(() => activeServer.dispose(), () => activeServer.dispose())
              .then(
                () => transportContext[Context.root].fiber.dispose(),
                () => transportContext[Context.root].fiber.dispose(),
              );
            void transportShutdown.catch(() => undefined);
          },
        );
      },
    });
    await transportFiber?.await();
    if (connection === undefined) {
      if (!args.input.destroyed) throw new Error("ACP transport did not mount");
    } else {
      await connection.closed;
    }
  } catch (error) {
    if (!causedByRuntimeStartupCancellation({ error })) operationFailure = error;
  }
  args.input.destroy();
  const failures: unknown[] = operationFailure === undefined ? [] : [operationFailure];
  const recordFailure = (error: unknown): void => {
    if (!failures.includes(error)) failures.push(error);
  };
  try {
    await transportShutdown;
  } catch (error) {
    recordFailure(error);
  }
  try {
    await server?.dispose();
  } catch (error) {
    recordFailure(error);
  }
  try {
    await context?.fiber.dispose();
  } catch (error) {
    recordFailure(error);
  }
  signalSource.off("SIGINT", closeInput);
  signalSource.off("SIGTERM", closeInput);
  if (failures.length === 1) throw failures[0];
  if (failures.length > 1) throw new AggregateError(failures, "ACP shutdown failed");
}

export async function serveStdio(args: ServeStdioArguments): Promise<void> {
  const outputGuard = guardAcpOutput({ diagnostics: args.diagnostics, output: args.output });
  try {
    await runStdioServer({ ...args, output: outputGuard.output });
  } finally {
    outputGuard.restore();
  }
}
