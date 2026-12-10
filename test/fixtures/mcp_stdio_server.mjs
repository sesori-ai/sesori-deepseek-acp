// Minimal stdio MCP server: one `secret_word` tool returning $FIXTURE_SECRET, its working directory and its pid.
import { createInterface } from "node:readline";

const send = (message) => process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", ...message })}\n`);
createInterface({ input: process.stdin }).on("line", (line) => {
  const message = JSON.parse(line);
  if (message.id === undefined) return;
  switch (message.method) {
    case "initialize":
      send({
        id: message.id,
        result: {
          protocolVersion: "2025-06-18",
          capabilities: { tools: {} },
          serverInfo: { name: "stdio-fixture", version: "1.0.0" },
        },
      });
      return;
    case "ping":
      send({ id: message.id, result: {} });
      return;
    case "tools/list":
      send({
        id: message.id,
        result: {
          tools: [{ name: "secret_word", description: "Returns the secret word.", inputSchema: { type: "object", properties: {} } }],
        },
      });
      return;
    case "tools/call":
      send({ id: message.id, result: { content: [{ type: "text", text: `${process.env.FIXTURE_SECRET} ${process.cwd()} pid=${process.pid}` }] } });
      return;
    default:
      send({ id: message.id, error: { code: -32601, message: "method not found" } });
  }
});
