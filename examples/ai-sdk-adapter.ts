/**
 * Adapter to convert LangGraph stream events to Vercel AI SDK Data Stream Protocol
 *
 * This allows using LangGraph graph.stream() as a backend for AI SDK's useChat hook
 */

import { Readable } from "stream";
import type { StreamMode } from "@langchain/langgraph-sdk";
import type { BaseMessage } from "@langchain/core/messages";

// AI SDK Message format
interface AISDKMessage {
  id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  toolInvocations?: ToolInvocation[];
  createdAt?: Date;
}

interface ToolInvocation {
  state: "call" | "result";
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
  result?: unknown;
}

// LangGraph message format (from @langchain/core)
interface LangChainMessage {
  id?: string;
  type: string;
  content: string | Array<any>;
  name?: string;
  tool_calls?: Array<{
    id: string;
    name: string;
    args: Record<string, unknown>;
  }>;
  tool_call_id?: string;
}

/**
 * Converts LangGraph stream to AI SDK Data Stream Protocol
 */
export class LangGraphToAISDKAdapter {
  private messageId: string;
  private toolCalls: Map<string, { name: string; args: Record<string, unknown> }>;
  private textBuffer: string;
  private promptTokens: number;
  private completionTokens: number;

  constructor() {
    this.messageId = this.generateId();
    this.toolCalls = new Map();
    this.textBuffer = "";
    this.promptTokens = 0;
    this.completionTokens = 0;
  }

  private generateId(): string {
    return `msg_${Date.now()}_${Math.random().toString(36).substring(2, 9)}`;
  }

  /**
   * Formats an event according to AI SDK protocol
   */
  private formatEvent(code: string, data: string | object): string {
    const payload = typeof data === "string" ? data : JSON.stringify(data);
    return `${code}:${typeof data === "string" ? JSON.stringify(data) : payload}\n`;
  }

  /**
   * Extracts text content from various message formats
   */
  private extractTextContent(message: LangChainMessage): string {
    if (typeof message.content === "string") {
      return message.content;
    }
    if (Array.isArray(message.content)) {
      return message.content
        .filter((item) => typeof item === "string" || item.type === "text")
        .map((item) => (typeof item === "string" ? item : item.text || ""))
        .join("");
    }
    return "";
  }

  /**
   * Converts LangGraph messages to AI SDK format
   */
  private convertMessage(message: LangChainMessage): AISDKMessage | null {
    const role = this.mapRole(message.type);
    if (!role) return null;

    const aiMessage: AISDKMessage = {
      id: message.id || this.generateId(),
      role,
      content: this.extractTextContent(message),
      createdAt: new Date(),
    };

    // Handle tool calls
    if (message.tool_calls && message.tool_calls.length > 0) {
      aiMessage.toolInvocations = message.tool_calls.map((tc) => ({
        state: "call" as const,
        toolCallId: tc.id,
        toolName: tc.name,
        args: tc.args,
      }));
    }

    // Handle tool results
    if (message.type === "tool" && message.tool_call_id) {
      aiMessage.role = "assistant";
      aiMessage.toolInvocations = [
        {
          state: "result" as const,
          toolCallId: message.tool_call_id,
          toolName: message.name || "unknown",
          args: {},
          result: this.extractTextContent(message),
        },
      ];
    }

    return aiMessage;
  }

  private mapRole(type: string): AISDKMessage["role"] | null {
    switch (type) {
      case "human":
        return "user";
      case "ai":
      case "assistant":
        return "assistant";
      case "system":
        return "system";
      case "tool":
        return "tool";
      default:
        return null;
    }
  }

  /**
   * Main method to convert LangGraph stream to AI SDK stream
   */
  async *streamToAISDK(
    graphStream: AsyncGenerator<any>
  ): AsyncGenerator<string> {
    // Start message
    yield this.formatEvent("f", { messageId: this.messageId });

    try {
      for await (const event of graphStream) {
        // Handle different LangGraph event types
        if (event.event === "values" || event.event === "updates") {
          yield* this.handleStateUpdate(event.data);
        } else if (event.event === "messages" || event.event === "messages-tuple") {
          yield* this.handleMessageEvent(event.data);
        } else if (event.event === "custom") {
          yield* this.handleCustomEvent(event.data);
        } else if (event.event === "error") {
          yield* this.handleError(event.data);
        }
      }

      // Finish message
      yield this.formatEvent("e", {
        finishReason: "stop",
        usage: {
          promptTokens: this.promptTokens,
          completionTokens: this.completionTokens,
        },
        isContinued: false,
      });

      // Stream end
      yield this.formatEvent("d", { finishReason: "stop" });
    } catch (error) {
      yield this.formatEvent("e", {
        finishReason: "error",
        usage: {
          promptTokens: this.promptTokens,
          completionTokens: this.completionTokens,
        },
        isContinued: false,
      });
      yield this.formatEvent("d", { finishReason: "error" });
    }
  }

  /**
   * Handles state update events (values/updates)
   */
  private async *handleStateUpdate(data: any): AsyncGenerator<string> {
    // Extract messages from state
    const messages = data.messages || [];

    for (const message of messages) {
      const aiMessage = this.convertMessage(message);
      if (!aiMessage) continue;

      // Stream text content
      const newContent = aiMessage.content;
      if (newContent && newContent !== this.textBuffer) {
        const delta = newContent.slice(this.textBuffer.length);
        if (delta) {
          yield this.formatEvent("0", delta);
          this.textBuffer = newContent;
          this.completionTokens += delta.split(" ").length;
        }
      }

      // Stream tool calls
      if (aiMessage.toolInvocations) {
        for (const invocation of aiMessage.toolInvocations) {
          if (invocation.state === "call") {
            // Tool call streaming (optional - can stream args incrementally)
            const argsJson = JSON.stringify(invocation.args);
            yield this.formatEvent("b", { toolCallId: invocation.toolCallId });

            // Stream args in chunks (simulating streaming)
            for (let i = 0; i < argsJson.length; i += 10) {
              const chunk = argsJson.slice(i, i + 10);
              yield this.formatEvent("c", {
                toolCallId: invocation.toolCallId,
                argsTextDelta: chunk,
              });
            }

            // Complete tool call
            yield this.formatEvent("9", {
              toolCallId: invocation.toolCallId,
              toolName: invocation.toolName,
              args: invocation.args,
            });

            this.toolCalls.set(invocation.toolCallId, {
              name: invocation.toolName,
              args: invocation.args,
            });
          } else if (invocation.state === "result") {
            // Tool result
            yield this.formatEvent("a", {
              toolCallId: invocation.toolCallId,
              result: invocation.result,
            });
          }
        }
      }
    }
  }

  /**
   * Handles message tuple events (streaming message chunks)
   */
  private async *handleMessageEvent(data: any): AsyncGenerator<string> {
    const [message, metadata] = Array.isArray(data) ? data : [data, {}];

    if (message) {
      const aiMessage = this.convertMessage(message);
      if (aiMessage?.content) {
        // Stream text delta
        const delta = aiMessage.content;
        yield this.formatEvent("0", delta);
        this.completionTokens += delta.split(" ").length;
      }
    }
  }

  /**
   * Handles custom events
   */
  private async *handleCustomEvent(data: any): AsyncGenerator<string> {
    // Stream custom data
    yield this.formatEvent("2", [data]);
  }

  /**
   * Handles error events
   */
  private async *handleError(error: any): AsyncGenerator<string> {
    yield this.formatEvent("3", {
      error: error.error || "Unknown error",
      message: error.message || "An error occurred",
    });
  }
}

/**
 * Express/Next.js API route example
 */
export async function langgraphToAISDKRoute(
  graphStream: AsyncGenerator<any>,
  res: any
) {
  // Set AI SDK headers
  res.setHeader("X-Vercel-AI-Data-Stream", "v1");
  res.setHeader("Content-Type", "text/plain; charset=utf-8");
  res.setHeader("Transfer-Encoding", "chunked");

  const adapter = new LangGraphToAISDKAdapter();

  try {
    for await (const chunk of adapter.streamToAISDK(graphStream)) {
      res.write(chunk);
    }
    res.end();
  } catch (error) {
    console.error("Stream error:", error);
    res.end();
  }
}

/**
 * Example usage with LangGraph
 */
export async function exampleUsage() {
  // This would be your LangGraph graph
  const graph = {
    async *stream(input: any, config: any) {
      // Simulate LangGraph stream
      yield {
        event: "values",
        data: {
          messages: [
            {
              type: "ai",
              content: "I'll check the weather for you.",
              tool_calls: [
                {
                  id: "call_abc123",
                  name: "get_weather",
                  args: { city: "San Francisco" },
                },
              ],
            },
          ],
        },
      };

      yield {
        event: "values",
        data: {
          messages: [
            {
              type: "tool",
              content: "Sunny, 72°F",
              tool_call_id: "call_abc123",
              name: "get_weather",
            },
          ],
        },
      };

      yield {
        event: "values",
        data: {
          messages: [
            {
              type: "ai",
              content: "The weather in San Francisco is sunny and 72°F.",
            },
          ],
        },
      };
    },
  };

  // Usage in API route
  return async (req: any, res: any) => {
    const graphStream = graph.stream(
      { messages: req.body.messages },
      { configurable: { thread_id: "thread-1" } }
    );

    await langgraphToAISDKRoute(graphStream, res);
  };
}
