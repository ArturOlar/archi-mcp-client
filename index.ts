import { Anthropic } from "@anthropic-ai/sdk";
import { MessageParam, Tool } from "@anthropic-ai/sdk/resources/messages/messages.mjs";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import express from "express";
import type { RequestHandler } from "express";
import cors from "cors";
import dotenv from "dotenv";

dotenv.config();

const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
if (!ANTHROPIC_API_KEY) {
    throw new Error("ANTHROPIC_API_KEY is not set");
}

interface MCPConnection {
    client: Client;
    transport: StdioClientTransport | StreamableHTTPClientTransport;
    name: string;
}

class MCPClient {
    private connections: Map<string, MCPConnection> = new Map();
    private llm: Anthropic;
    public tools: Tool[] = [];

    constructor() {
        this.llm = new Anthropic({
            apiKey: ANTHROPIC_API_KEY,
        });
    }

    async connectToStdioServer(serverScriptPath: string, connectionName: string = 'stdio-server') {
        try {
            const isJs = serverScriptPath.endsWith(".js");
            if (!isJs) {
                throw new Error("Server script must be a .js file");
            }

            const command = process.execPath;
            const transport = new StdioClientTransport({
                command,
                args: [serverScriptPath],
            });

            const client = new Client({
                name: "mcp-client-multi",
                version: "1.0.0"
            });

            await client.connect(transport);

            this.connections.set(connectionName, {
                client,
                transport,
                name: connectionName
            });

            await this.updateTools();
            console.log(`Connected to STDIO server '${connectionName}'`);
        } catch (e) {
            console.log(`Failed to connect to STDIO MCP server '${connectionName}': `, e);
            throw e;
        }
    }

    async connectToHttpServer(serverUrl: string, connectionName: string = 'http-server') {
        try {
            const transport = new StreamableHTTPClientTransport(new URL(serverUrl));
            const client = new Client({
                name: "mcp-client-multi",
                version: "1.0.0"
            });

            await client.connect(transport);

            this.connections.set(connectionName, {
                client,
                transport,
                name: connectionName
            });

            await this.updateTools();
            console.log(`Connected to HTTP server '${connectionName}' at ${serverUrl}`);
        } catch (e) {
            console.log(`Failed to connect to HTTP MCP server '${connectionName}' at ${serverUrl}: `, e);
            throw e;
        }
    }

    private async updateTools() {
        const allTools: Tool[] = [];

        for (const [name, connection] of this.connections) {
            try {
                const toolsResult = await connection.client.listTools();
                const serverTools = toolsResult.tools.map((tool) => ({
                    name: tool.name,
                    description: `[${name}] ${tool.description}`,
                    input_schema: tool.inputSchema,
                }));
                allTools.push(...serverTools);
                console.log(`Server '${name}' provides tools:`, serverTools.map(t => t.name));
            } catch (error) {
                console.error(`Failed to get tools from server '${name}':`, error);
            }
        }

        this.tools = allTools;
        console.log("All available tools:", this.tools.map(t => t.name));
    }

    private async callToolOnServer(toolName: string, toolArgs: any): Promise<any> {
        for (const [name, connection] of this.connections) {
            try {
                const toolsResult = await connection.client.listTools();
                const hasThisTool = toolsResult.tools.some(tool => tool.name === toolName);

                if (hasThisTool) {
                    console.log(`Calling tool '${toolName}' on server '${name}'`);
                    return await connection.client.callTool({
                        name: toolName,
                        arguments: toolArgs,
                    });
                }
            } catch (error) {
                console.error(`Error checking tools on server '${name}':`, error);
            }
        }

        throw new Error(`Tool '${toolName}' not found on any connected server`);
    }

    async processQuery(query: string) {
        const messages: MessageParam[] = [
            {
                role: "user",
                content: query,
            },
        ];

        const response = await this.llm.messages.create({
            model: "claude-sonnet-4-20250514",
            max_tokens: 1000,
            messages,
            tools: this.tools,
        });

        const finalText = [];
        const toolResults = [];

        console.log("Claude response:", response.content);

        for (const content of response.content) {
            if (content.type === "text") {
                finalText.push(content.text);
            } else if (content.type === "tool_use") {
                const toolName = content.name;
                const toolArgs = content.input as { [x: string]: unknown } | undefined;

                try {
                    const result = await this.callToolOnServer(toolName, toolArgs);
                    toolResults.push(result);

                    finalText.push(
                        `[Tool ${toolName} executed with args ${JSON.stringify(toolArgs)}]`
                    );

                    // Add tool result to conversation and get Claude's interpretation
                    const toolResultMessages: MessageParam[] = [
                        ...messages,
                        {
                            role: "assistant",
                            content: [content]
                        },
                        {
                            role: "user",
                            content: [
                                {
                                    type: "tool_result",
                                    tool_use_id: content.id,
                                    content: JSON.stringify(result.content)
                                }
                            ]
                        }
                    ];

                    const followUpResponse = await this.llm.messages.create({
                        model: "claude-sonnet-4-20250514",
                        max_tokens: 1000,
                        messages: toolResultMessages,
                    });

                    console.log("Follow-up response:", followUpResponse.content);

                    for (const followUpContent of followUpResponse.content) {
                        if (followUpContent.type === "text") {
                            finalText.push(followUpContent.text);
                        }
                    }
                } catch (error) {
                    console.error(`Error calling tool '${toolName}':`, error);
                    // @ts-ignore
                    finalText.push(`[Error calling tool ${toolName}: ${error.message}]`);
                }
            }
        }

        return finalText.join("\n");
    }

    async cleanup() {
        for (const [name, connection] of this.connections) {
            try {
                await connection.client.close();
                console.log(`Closed connection to '${name}'`);
            } catch (error) {
                console.error(`Error closing connection to '${name}':`, error);
            }
        }
        this.connections.clear();
    }

    getConnectionInfo() {
        return Array.from(this.connections.entries()).map(([name, conn]) => ({
            name,
            type: conn.transport instanceof StdioClientTransport ? 'STDIO' : 'HTTP'
        }));
    }
}

async function main() {
    const app = express();
    const port = process.env.PORT || 3000;

    app.use(cors());
    app.use(express.json());

    const mcpClient = new MCPClient();

    try {
        // STDIO server
        const stdioServerPath = process.argv[2];
        if (stdioServerPath) {
            await mcpClient.connectToStdioServer(stdioServerPath, 'stdio-server');
        }

        // HTTP server
        const httpServerUrl = process.env.HTTP_MCP_SERVER_URL;
        if (!httpServerUrl) {
            throw new Error("Must specify HTTP_MCP_SERVER_URL in environment variables");
        }

        if (process.env.ENABLE_HTTP_SERVER === 'true') {
            try {
                await mcpClient.connectToHttpServer(httpServerUrl, 'http-calculator');
            } catch (error) {
                // @ts-ignore
                console.warn('HTTP server connection failed, continuing without it:', error.message);
            }
        }

        // Health check endpoint
        const healthCheck: RequestHandler = (req, res) => {
            res.json({
                status: 'ok',
                connections: mcpClient.getConnectionInfo(),
                tools: mcpClient.tools.map(t => t.name)
            });
        };
        app.get('/health', healthCheck);

        // List tools endpoint
        const toolsHandler: RequestHandler = (req, res) => {
            res.json({ tools: mcpClient.tools });
        };
        app.get('/tools', toolsHandler);

        // LLM interaction endpoint
        const chatHandler: RequestHandler = async (req, res) => {
            try {
                const { query } = req.body;

                if (!query) {
                    res.status(400).json({ error: 'Query is required' });
                    return;
                }

                const response = await mcpClient.processQuery(query);
                res.json({ response });
            } catch (error) {
                console.error('Error processing query:', error);
                res.status(500).json({ error: 'Failed to process query' });
            }
        };
        app.post('/chat', chatHandler);

        app.listen(port, () => {
            console.log(`Server running on port ${port}`);
            console.log(`Health check: http://localhost:${port}/health`);
            console.log(`Tools list: http://localhost:${port}/tools`);
            console.log(`Chat endpoint: http://localhost:${port}/chat`);
            console.log('\nConnected servers:', mcpClient.getConnectionInfo());
        });

        process.on('SIGTERM', async () => {
            console.log('SIGTERM received. Shutting down gracefully...');
            await mcpClient.cleanup();
            process.exit(0);
        });

        process.on('SIGINT', async () => {
            console.log('SIGINT received. Shutting down gracefully...');
            await mcpClient.cleanup();
            process.exit(0);
        });

    } catch (error) {
        console.error('Failed to start server:', error);
        process.exit(1);
    }
}

main();