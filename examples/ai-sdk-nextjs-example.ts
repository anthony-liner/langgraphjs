/**
 * Complete Next.js API Route Example
 * Using LangGraph with Vercel AI SDK's useChat hook
 *
 * File: app/api/chat/route.ts
 */

import { StateGraph, Annotation, MessagesAnnotation } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";

// =============================================================================
// 1. DEFINE TOOLS
// =============================================================================

const weatherTool = tool(
  async ({ city }: { city: string }) => {
    // Simulate API call
    const weather = {
      "San Francisco": "Sunny, 72°F",
      "New York": "Cloudy, 65°F",
      "London": "Rainy, 55°F",
    }[city] || "Unknown location";

    return weather;
  },
  {
    name: "get_weather",
    description: "Get the current weather for a city",
    schema: z.object({
      city: z.string().describe("The city name"),
    }),
  }
);

const searchTool = tool(
  async ({ query }: { query: string }) => {
    return `Search results for: ${query}\n- Result 1\n- Result 2\n- Result 3`;
  },
  {
    name: "search",
    description: "Search the web for information",
    schema: z.object({
      query: z.string().describe("The search query"),
    }),
  }
);

const tools = [weatherTool, searchTool];

// =============================================================================
// 2. CREATE LANGGRAPH GRAPH
// =============================================================================

const model = new ChatOpenAI({
  modelName: "gpt-4",
  temperature: 0,
}).bindTools(tools);

// Agent node
async function callModel(state: typeof MessagesAnnotation.State) {
  const response = await model.invoke(state.messages);
  return { messages: [response] };
}

// Build graph
const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", new ToolNode(tools))
  .addEdge("__start__", "agent")
  .addConditionalEdges("agent", (state) => {
    const lastMessage = state.messages[state.messages.length - 1];
    if ("tool_calls" in lastMessage && lastMessage.tool_calls?.length > 0) {
      return "tools";
    }
    return "__end__";
  })
  .addEdge("tools", "agent");

const graph = workflow.compile();

// =============================================================================
// 3. AI SDK ADAPTER
// =============================================================================

interface AISDKStreamChunk {
  type: "text" | "tool-call" | "tool-result" | "finish";
  content?: string;
  toolCall?: {
    id: string;
    name: string;
    args: Record<string, unknown>;
  };
  toolResult?: {
    id: string;
    result: unknown;
  };
}

/**
 * Converts LangGraph message to AI SDK stream format
 */
function convertLangGraphToAISDK(messages: any[]): AISDKStreamChunk[] {
  const chunks: AISDKStreamChunk[] = [];

  for (const msg of messages) {
    // AI message with text
    if (msg._getType() === "ai" && msg.content) {
      chunks.push({
        type: "text",
        content: msg.content,
      });
    }

    // AI message with tool calls
    if (msg._getType() === "ai" && msg.tool_calls?.length > 0) {
      for (const toolCall of msg.tool_calls) {
        chunks.push({
          type: "tool-call",
          toolCall: {
            id: toolCall.id || `call_${Date.now()}`,
            name: toolCall.name,
            args: toolCall.args,
          },
        });
      }
    }

    // Tool result message
    if (msg._getType() === "tool") {
      chunks.push({
        type: "tool-result",
        toolResult: {
          id: msg.tool_call_id,
          result: msg.content,
        },
      });
    }
  }

  return chunks;
}

/**
 * Format chunks according to AI SDK Data Stream Protocol
 */
function formatAISDKChunk(chunk: AISDKStreamChunk, messageId: string): string[] {
  const output: string[] = [];

  switch (chunk.type) {
    case "text":
      // Split text into smaller chunks for better streaming UX
      const words = chunk.content?.split(" ") || [];
      for (const word of words) {
        output.push(`0:${JSON.stringify(word + " ")}\n`);
      }
      break;

    case "tool-call":
      if (chunk.toolCall) {
        // Tool call start
        output.push(`b:${JSON.stringify({ toolCallId: chunk.toolCall.id })}\n`);

        // Stream args in chunks (optional)
        const argsJson = JSON.stringify(chunk.toolCall.args);
        for (let i = 0; i < argsJson.length; i += 10) {
          const delta = argsJson.slice(i, i + 10);
          output.push(`c:${JSON.stringify({
            toolCallId: chunk.toolCall.id,
            argsTextDelta: delta,
          })}\n`);
        }

        // Complete tool call
        output.push(`9:${JSON.stringify({
          toolCallId: chunk.toolCall.id,
          toolName: chunk.toolCall.name,
          args: chunk.toolCall.args,
        })}\n`);
      }
      break;

    case "tool-result":
      if (chunk.toolResult) {
        output.push(`a:${JSON.stringify({
          toolCallId: chunk.toolResult.id,
          result: chunk.toolResult.result,
        })}\n`);
      }
      break;
  }

  return output;
}

// =============================================================================
// 4. NEXT.JS API ROUTE
// =============================================================================

export async function POST(req: Request) {
  const { messages } = await req.json();

  // Convert AI SDK messages to LangGraph format
  const langGraphMessages = messages.map((msg: any) => {
    switch (msg.role) {
      case "user":
        return new HumanMessage(msg.content);
      case "assistant":
        if (msg.toolInvocations) {
          // Handle tool invocations
          const toolCalls = msg.toolInvocations
            .filter((inv: any) => inv.state === "call")
            .map((inv: any) => ({
              id: inv.toolCallId,
              name: inv.toolName,
              args: inv.args,
            }));

          return new AIMessage({
            content: msg.content || "",
            tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
          });
        }
        return new AIMessage(msg.content);
      case "tool":
        // Tool results come as separate messages
        if (msg.toolInvocations) {
          return msg.toolInvocations
            .filter((inv: any) => inv.state === "result")
            .map((inv: any) =>
              new ToolMessage({
                content: JSON.stringify(inv.result),
                tool_call_id: inv.toolCallId,
                name: inv.toolName,
              })
            );
        }
        return null;
      default:
        return null;
    }
  }).flat().filter(Boolean);

  // Create stream
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      const messageId = `msg_${Date.now()}`;

      // Send message start
      controller.enqueue(
        encoder.encode(`f:${JSON.stringify({ messageId })}\n`)
      );

      try {
        // Stream from LangGraph
        let previousMessageCount = langGraphMessages.length;

        for await (const chunk of graph.stream(
          { messages: langGraphMessages },
          { streamMode: "values" }
        )) {
          const currentMessages = chunk.messages || [];

          // Get only new messages
          const newMessages = currentMessages.slice(previousMessageCount);
          previousMessageCount = currentMessages.length;

          // Convert and stream new messages
          const aiChunks = convertLangGraphToAISDK(newMessages);

          for (const aiChunk of aiChunks) {
            const formatted = formatAISDKChunk(aiChunk, messageId);
            for (const line of formatted) {
              controller.enqueue(encoder.encode(line));
              // Small delay for better streaming UX
              await new Promise((resolve) => setTimeout(resolve, 10));
            }
          }
        }

        // Send finish event
        controller.enqueue(
          encoder.encode(
            `e:${JSON.stringify({
              finishReason: "stop",
              usage: {
                promptTokens: 0,
                completionTokens: 0,
              },
              isContinued: false,
            })}\n`
          )
        );

        // Send stream end
        controller.enqueue(
          encoder.encode(`d:${JSON.stringify({ finishReason: "stop" })}\n`)
        );

        controller.close();
      } catch (error) {
        console.error("Stream error:", error);
        controller.enqueue(
          encoder.encode(
            `e:${JSON.stringify({
              finishReason: "error",
              usage: { promptTokens: 0, completionTokens: 0 },
              isContinued: false,
            })}\n`
          )
        );
        controller.close();
      }
    },
  });

  // Return response with AI SDK headers
  return new Response(stream, {
    headers: {
      "Content-Type": "text/plain; charset=utf-8",
      "X-Vercel-AI-Data-Stream": "v1",
      "Cache-Control": "no-cache",
      "Connection": "keep-alive",
    },
  });
}

// =============================================================================
// 5. FRONTEND USAGE (React Component)
// =============================================================================

/*
'use client';

import { useChat } from '@ai-sdk/react';

export default function ChatComponent() {
  const { messages, input, handleInputChange, handleSubmit, isLoading } = useChat({
    api: '/api/chat',
  });

  return (
    <div className="flex flex-col h-screen">
      <div className="flex-1 overflow-y-auto p-4">
        {messages.map((message) => (
          <div key={message.id} className="mb-4">
            <div className="font-bold">
              {message.role === 'user' ? 'You' : 'Assistant'}:
            </div>
            <div className="whitespace-pre-wrap">{message.content}</div>

            {/* Display tool invocations *\/}
            {message.toolInvocations?.map((invocation) => (
              <div key={invocation.toolCallId} className="mt-2 p-2 bg-gray-100 rounded">
                {invocation.state === 'call' && (
                  <div>
                    <strong>Calling tool:</strong> {invocation.toolName}
                    <pre className="text-xs">
                      {JSON.stringify(invocation.args, null, 2)}
                    </pre>
                  </div>
                )}
                {invocation.state === 'result' && (
                  <div>
                    <strong>Tool result:</strong>
                    <pre className="text-xs">
                      {JSON.stringify(invocation.result, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            ))}
          </div>
        ))}
      </div>

      <form onSubmit={handleSubmit} className="p-4 border-t">
        <input
          value={input}
          onChange={handleInputChange}
          placeholder="Type a message..."
          className="w-full p-2 border rounded"
          disabled={isLoading}
        />
      </form>
    </div>
  );
}
*/
