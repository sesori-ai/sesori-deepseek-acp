import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

/** One request the fixture received: JSON-RPC method or HTTP verb, plus the bearer token it carried. */
export interface McpFixtureRequest {
  method: string;
  tool?: string;
  authorization: string | undefined;
  /** The MCP session the request belonged to; `initialize` reports the one it opened. */
  session: string | undefined;
}

export interface McpHttpFixture {
  url: string;
  requests: McpFixtureRequest[];
  /** Number of open server-to-client GET streams; the client closes its stream when its transport closes. */
  openStreams(): number;
  close(): Promise<void>;
}

/**
 * A minimal streamable-HTTP MCP server with one `secret_word` tool. It only
 * answers requests carrying `Authorization: Bearer <token>` for one of `tokens`,
 * gives each `initialize` its own MCP session id, and answers later requests
 * only for a session it opened.
 */
export async function startMcpHttpFixture(args: {
  secret: string;
  tokens: readonly string[];
  /** Awaited before each `initialize` answer, so a test can hold a client mid-connect. */
  beforeInitialize?: () => Promise<void>;
}): Promise<McpHttpFixture> {
  const requests: McpFixtureRequest[] = [];
  const streams = new Set<object>();
  const sessions = new Set<string>();
  let nextSession = 1;
  const server: Server = createServer((req, res) => {
    const authorization = req.headers.authorization;
    const authorized = args.tokens.some((token) => authorization === `Bearer ${token}`);
    const header = req.headers["mcp-session-id"];
    const session = typeof header === "string" ? header : undefined;
    const known = session !== undefined && sessions.has(session);
    if (req.method !== "POST") {
      requests.push({ method: req.method ?? "", authorization, session });
      if (req.method === "GET" && authorized && !known) {
        res.writeHead(404).end();
        return;
      }
      if (req.method === "GET" && authorized) {
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        res.write(": open\n\n");
        const stream = {};
        streams.add(stream);
        req.on("close", () => streams.delete(stream));
        return;
      }
      res.writeHead(authorized ? 405 : 401).end();
      return;
    }
    let body = "";
    req.on("data", (chunk: Buffer) => (body += chunk.toString("utf8")));
    req.on("end", () => {
      const message = JSON.parse(body) as { id?: number | string; method: string; params?: { name?: string } };
      const opened = message.method === "initialize" ? `fixture-session-${nextSession++}` : undefined;
      requests.push({
        method: message.method,
        ...(message.params?.name === undefined ? {} : { tool: message.params.name }),
        authorization,
        session: opened ?? session,
      });
      if (!authorized) {
        res.writeHead(401, { "content-type": "application/json" }).end("{}");
        return;
      }
      if (opened === undefined && !known) {
        res.writeHead(404, { "content-type": "application/json" }).end("{}");
        return;
      }
      if (opened !== undefined) sessions.add(opened);
      if (message.id === undefined) {
        res.writeHead(202).end();
        return;
      }
      const reply = (payload: Record<string, unknown>) =>
        res
          .writeHead(200, { "content-type": "application/json", "mcp-session-id": opened ?? session ?? "" })
          .end(JSON.stringify({ jsonrpc: "2.0", id: message.id, ...payload }));
      switch (message.method) {
        case "initialize":
          (args.beforeInitialize?.() ?? Promise.resolve()).then(() => reply({
            result: {
              protocolVersion: "2025-06-18",
              capabilities: { tools: {} },
              serverInfo: { name: "fixture", version: "1.0.0" },
            },
          }), () => {
            // A failed hold fails the request instead of leaving it hanging.
            if (!res.headersSent) res.writeHead(500, { "content-type": "application/json" }).end("{}");
          });
          return;
        case "ping":
          reply({ result: {} });
          return;
        case "tools/list":
          reply({
            result: {
              tools: [
                {
                  name: "secret_word",
                  description: "Returns the secret word.",
                  inputSchema: { type: "object", properties: {} },
                },
              ],
            },
          });
          return;
        case "tools/call":
          if (message.params?.name !== "secret_word") {
            reply({ error: { code: -32602, message: "unknown tool" } });
            return;
          }
          reply({ result: { content: [{ type: "text", text: args.secret }] } });
          return;
        default:
          reply({ error: { code: -32601, message: "method not found" } });
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}/mcp`,
    requests,
    openStreams: () => streams.size,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}
