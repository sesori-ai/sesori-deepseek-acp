import { RequestError, type McpServer } from "@agentclientprotocol/sdk/unstable";
import type { Context, Fiber } from "@deepseek-ai/cordis";
import * as McpClient from "@deepseek-ai/dsh-mcp-client";

/** Same namespace contract the DeepSeek MCP client enforces for `mcp__<server>__<tool>` names. */
const SERVER_NAME_PATTERN = /^[A-Za-z0-9_-]{1,32}$/u;
const HEADER_NAME_PATTERN = /^[!#$%&'*+.^_`|~0-9A-Za-z-]{1,256}$/u;
const ENV_NAME_PATTERN = /^[A-Za-z_][A-Za-z0-9_]{0,255}$/u;
const MAX_SERVERS = 32;
const MAX_URL_LENGTH = 4096;
const MAX_HEADERS = 64;
const MAX_HEADER_VALUE_LENGTH = 8192;
const MAX_COMMAND_LENGTH = 4096;
const MAX_ARGS = 256;
const MAX_ARG_LENGTH = 32_768;
const MAX_ENV = 256;
const MAX_ENV_VALUE_LENGTH = 32_768;
/** Bounds each server's connect plus initial tool discovery, so an unreachable server cannot stall session setup. */
export const MCP_STARTUP_TIMEOUT_MS = 10_000;

/** One validated ACP MCP server, already shaped as a `@deepseek-ai/dsh-mcp-client` config. */
export type McpServerConfig =
  | {
      transport: "streamable-http";
      serverName: string;
      url: string;
      headers: Record<string, string>;
    }
  | {
      transport: "stdio";
      serverName: string;
      command: string;
      args: string[];
      env: Record<string, string>;
      cwd: string;
    };

function invalid(detail: string): RequestError {
  return RequestError.invalidParams(undefined, detail);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function boundedString(value: unknown, max: number): value is string {
  return typeof value === "string" && value.length <= max && !value.includes("\0");
}

/** Header values allow tab and visible ASCII only: CR, LF and other controls could inject headers. */
const HEADER_VALUE_PATTERN = /^[\t\x20-\x7e]*$/u;

function nameValuePairs(args: {
  value: unknown;
  max: number;
  namePattern: RegExp;
  valuePattern: RegExp | undefined;
  maxValueLength: number;
  label: string;
  caseInsensitive: boolean;
}): Record<string, string> {
  if (!Array.isArray(args.value) || args.value.length > args.max) {
    throw invalid(`MCP server ${args.label} must be a bounded list`);
  }
  const result: Record<string, string> = Object.create(null) as Record<string, string>;
  const seen = new Set<string>();
  for (const entry of args.value as unknown[]) {
    if (
      !isRecord(entry) ||
      typeof entry.name !== "string" ||
      !args.namePattern.test(entry.name) ||
      !boundedString(entry.value, args.maxValueLength) ||
      (args.valuePattern !== undefined && !args.valuePattern.test(entry.value))
    ) {
      // Never echo the entry: header and env values carry credentials.
      throw invalid(`invalid MCP server ${args.label} entry`);
    }
    const key = args.caseInsensitive ? entry.name.toLowerCase() : entry.name;
    if (seen.has(key)) throw invalid(`duplicate MCP server ${args.label} entry`);
    seen.add(key);
    result[entry.name] = entry.value;
  }
  return { ...result };
}

function parseHttpUrl(value: unknown): string {
  if (!boundedString(value, MAX_URL_LENGTH)) throw invalid("MCP server url must be a bounded string");
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw invalid("MCP server url is not a valid URL");
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw invalid("MCP server url must use http or https");
  }
  return value;
}

function parseServer(server: unknown, cwd: string): McpServerConfig {
  if (!isRecord(server)) throw invalid("invalid MCP server entry");
  const { name, type } = server;
  if (typeof name !== "string" || !SERVER_NAME_PATTERN.test(name)) {
    throw invalid("MCP server name must match [A-Za-z0-9_-]{1,32}");
  }
  if (type === "http") {
    return {
      transport: "streamable-http",
      serverName: name,
      url: parseHttpUrl(server.url),
      headers: nameValuePairs({
        value: server.headers,
        max: MAX_HEADERS,
        namePattern: HEADER_NAME_PATTERN,
        valuePattern: HEADER_VALUE_PATTERN,
        maxValueLength: MAX_HEADER_VALUE_LENGTH,
        label: "header",
        caseInsensitive: true,
      }),
    };
  }
  if (type === "sse") throw invalid("SSE MCP servers are not supported; use http");
  if (type !== undefined && type !== "stdio") throw invalid("unsupported MCP server transport");
  if (!boundedString(server.command, MAX_COMMAND_LENGTH) || server.command.length === 0) {
    throw invalid("MCP server command must be a non-empty bounded string");
  }
  const rawArgs = server.args === undefined ? [] : server.args;
  if (
    !Array.isArray(rawArgs) ||
    rawArgs.length > MAX_ARGS ||
    !(rawArgs as unknown[]).every((arg) => boundedString(arg, MAX_ARG_LENGTH))
  ) {
    throw invalid("MCP server args must be a bounded string list");
  }
  return {
    transport: "stdio",
    serverName: name,
    command: server.command,
    args: [...(rawArgs as string[])],
    env: nameValuePairs({
      value: server.env === undefined ? [] : server.env,
      max: MAX_ENV,
      namePattern: ENV_NAME_PATTERN,
      valuePattern: undefined,
      maxValueLength: MAX_ENV_VALUE_LENGTH,
      label: "env",
      caseInsensitive: false,
    }),
    cwd,
  };
}

/**
 * Validate ACP `mcpServers` and map them to DeepSeek MCP client configs.
 * Errors never include header or env values.
 */
export function parseMcpServers(args: { mcpServers: readonly McpServer[] | readonly unknown[]; cwd: string }): McpServerConfig[] {
  if (!Array.isArray(args.mcpServers) || args.mcpServers.length > MAX_SERVERS) {
    throw invalid("MCP server list must be a bounded list");
  }
  const names = new Set<string>();
  return (args.mcpServers as readonly unknown[]).map((server) => {
    const config = parseServer(server, args.cwd);
    if (names.has(config.serverName)) throw invalid("duplicate MCP server name");
    names.add(config.serverName);
    return config;
  });
}

/** The MCP clients mounted in one session Agent's scope. */
export interface McpMount {
  readonly agentContext: Context;
  readonly servers: readonly McpServerConfig[];
  readonly fibers: readonly Fiber[];
}

/**
 * Mount one DeepSeek MCP client per server in an Agent's scope. The mounts
 * live and die with that Agent: its tools register only in its scope (and the
 * scopes of its sub-agents, which inherit them), and disposing the Agent
 * closes the transports. An unreachable server is logged by the client and
 * leaves the session usable without that server's tools.
 */
export async function mountMcpServers(args: {
  agentContext: Context;
  servers: readonly McpServerConfig[];
}): Promise<McpMount> {
  const fibers: Fiber[] = [];
  // Roll back the clients that did apply, so none keeps its server name reserved untracked.
  const rollBack = async (reason: unknown): Promise<never> => {
    await Promise.allSettled(fibers.map((fiber) => fiber.dispose()));
    throw reason;
  };
  try {
    for (const server of args.servers) {
      fibers.push(args.agentContext.plugin(McpClient, {
        ...server,
        startupTimeoutMs: MCP_STARTUP_TIMEOUT_MS,
        failOnStartupError: false,
        // Client headers are credentials, never templates to expand.
        expandTemplates: false,
      } as McpClient.Config));
    }
  } catch (error) {
    return rollBack(error);
  }
  const settled = await Promise.allSettled(fibers.map(async (fiber) => await fiber));
  const failure = settled.find((result) => result.status === "rejected");
  if (failure !== undefined) return rollBack(failure.reason);
  return { agentContext: args.agentContext, servers: args.servers, fibers };
}

/** Whether two validated lists configure the same servers, regardless of header or env order. */
export function sameMcpServers(a: readonly McpServerConfig[], b: readonly McpServerConfig[]): boolean {
  const canonical = (list: readonly McpServerConfig[]) =>
    JSON.stringify(list.map((server) => Object.entries(server).map(([key, value]): [string, unknown] => [
      key,
      typeof value === "object" && !Array.isArray(value) ? Object.entries(value).sort(([x], [y]) => (x < y ? -1 : 1)) : value,
    ]).sort(([x], [y]) => (x < y ? -1 : 1))));
  return canonical(a) === canonical(b);
}

/**
 * Replace a live Agent's MCP clients on a later `session/load`, for example
 * with a rotated bearer token. The clients are restarted even for an identical
 * list, so a client that gave up reconnecting gets its tools back.
 */
export async function remountMcpServers(args: {
  mount: McpMount;
  servers: readonly McpServerConfig[];
}): Promise<McpMount> {
  if (args.mount.fibers.length === 0 && args.servers.length === 0) return args.mount;
  await Promise.all(args.mount.fibers.map((fiber) => fiber.dispose()));
  return mountMcpServers({ agentContext: args.mount.agentContext, servers: args.servers });
}
