# LangGraph ↔ Vercel AI SDK Integration Guide

This guide explains how to use LangGraph as a backend for Vercel AI SDK's `useChat` hook by converting LangGraph's stream format to AI SDK's Data Stream Protocol.

## Table of Contents

1. [Understanding the Protocols](#understanding-the-protocols)
2. [AI SDK Stream Protocol Specification](#ai-sdk-stream-protocol-specification)
3. [LangGraph Stream Format](#langgraph-stream-format)
4. [Key Differences](#key-differences)
5. [Implementation Strategy](#implementation-strategy)
6. [Complete Example](#complete-example)
7. [Tool Calls Integration](#tool-calls-integration)

---

## Understanding the Protocols

### AI SDK Data Stream Protocol

The Vercel AI SDK uses a **newline-delimited format** where each event is prefixed with a single character code:

```
f:{"messageId":"msg-123"}
0:"Hello"
0:" world"
9:{"toolCallId":"call-1","toolName":"get_weather","args":{"city":"SF"}}
a:{"toolCallId":"call-1","result":"Sunny, 72°F"}
e:{"finishReason":"stop","usage":{...}}
d:{"finishReason":"stop"}
```

### LangGraph Stream Format

LangGraph streams events as **JSON objects** with different event types:

```json
{
  "event": "values",
  "data": {
    "messages": [
      {"type": "ai", "content": "Hello world"}
    ]
  }
}
```

---

## AI SDK Stream Protocol Specification

### Required Headers

```http
X-Vercel-AI-Data-Stream: v1
Content-Type: text/plain; charset=utf-8
Transfer-Encoding: chunked
```

### Event Format

Each event: `{code}:{json_data}\n`

### Event Codes

| Code | Name | Purpose | Example |
|------|------|---------|---------|
| `f` | **Message Start** | Begin new message | `f:{"messageId":"msg-001"}` |
| `0` | **Text Delta** | Stream text chunks | `0:"Hello"` |
| `9` | **Tool Call** | Request tool execution | `9:{"toolCallId":"call-1","toolName":"get_weather","args":{...}}` |
| `a` | **Tool Result** | Return tool output | `a:{"toolCallId":"call-1","result":"72°F"}` |
| `b` | **Tool Call Start** | Start streaming tool | `b:{"toolCallId":"call-1"}` |
| `c` | **Tool Args Delta** | Stream tool args | `c:{"toolCallId":"call-1","argsTextDelta":"San"}` |
| `e` | **Message Finish** | End message + metadata | `e:{"finishReason":"stop","usage":{...}}` |
| `d` | **Stream End** | Final stream event | `d:{"finishReason":"stop"}` |
| `2` | **Custom Data** | Custom payloads | `2:[{"key":"value"}]` |
| `3` | **Error** | Error information | `3:{"error":"..."}` |

### Complete Stream Example

```
f:{"messageId":"msg-001"}
0:"I'll check the weather for you."
b:{"toolCallId":"call_abc"}
c:{"toolCallId":"call_abc","argsTextDelta":"San"}
c:{"toolCallId":"call_abc","argsTextDelta":" Francisco"}
9:{"toolCallId":"call_abc","toolName":"get_weather","args":{"city":"San Francisco"}}
a:{"toolCallId":"call_abc","result":"Sunny, 72°F"}
0:" The weather in San Francisco is sunny and 72°F."
e:{"finishReason":"stop","usage":{"promptTokens":50,"completionTokens":30},"isContinued":false}
d:{"finishReason":"stop"}
```

---

## LangGraph Stream Format

### Stream Modes

LangGraph supports multiple stream modes:

- **`values`**: Complete state after each step
- **`updates`**: Delta updates per node
- **`messages`**: Message chunks with metadata
- **`messages-tuple`**: `[message, metadata]` tuples
- **`custom`**: Custom events
- **`events`**: LangChain events
- **`debug`**: Debug information

### Example Stream Events

#### 1. Values Event
```json
{
  "event": "values",
  "data": {
    "messages": [
      {
        "type": "human",
        "content": "What's the weather in SF?",
        "id": "msg-1"
      },
      {
        "type": "ai",
        "content": "I'll check that for you.",
        "id": "msg-2",
        "tool_calls": [
          {
            "id": "call_abc123",
            "name": "get_weather",
            "args": {"city": "San Francisco"}
          }
        ]
      }
    ]
  }
}
```

#### 2. Updates Event
```json
{
  "event": "updates",
  "data": {
    "agent": {
      "messages": [
        {"type": "ai", "content": "Checking weather..."}
      ]
    }
  }
}
```

#### 3. Messages-Tuple Event
```json
{
  "event": "messages",
  "data": [
    {
      "type": "ai",
      "content": "Hello",
      "id": "msg-3"
    },
    {
      "tags": ["agent"],
      "run_id": "xyz-789"
    }
  ]
}
```

---

## Key Differences

| Aspect | LangGraph | AI SDK |
|--------|-----------|--------|
| **Format** | JSON objects per event | Newline-delimited prefixed strings |
| **Messages** | Full message objects | Incremental text deltas |
| **Tool Calls** | In message `tool_calls` array | Separate `9` events with IDs |
| **Tool Results** | Separate `ToolMessage` | Separate `a` events with IDs |
| **Streaming** | State snapshots | Character-by-character deltas |
| **Headers** | Standard JSON | Custom `X-Vercel-AI-Data-Stream: v1` |

---

## Implementation Strategy

### High-Level Flow

```
LangGraph Stream → Adapter → AI SDK Format → useChat
```

### Conversion Steps

1. **Initialize**: Send `f` (message start)
2. **Process Events**: Convert LangGraph events to AI SDK codes
3. **Handle Messages**:
   - Extract text → Send `0` (text delta)
   - Extract tool calls → Send `b`, `c`, `9` (tool call sequence)
   - Extract tool results → Send `a` (tool result)
4. **Finalize**: Send `e` (message finish) + `d` (stream end)

### Key Considerations

#### 1. **Message Diffing**
LangGraph sends complete state, but AI SDK expects deltas:

```typescript
// Track what's been sent
let previousMessageCount = 0;
let previousTextLength = 0;

for await (const event of graphStream) {
  const messages = event.data.messages;
  const newMessages = messages.slice(previousMessageCount);
  previousMessageCount = messages.length;

  // Process only new messages
  for (const msg of newMessages) {
    // ...
  }
}
```

#### 2. **Tool Call Tracking**
Match tool calls with results using IDs:

```typescript
const toolCallMap = new Map<string, ToolCall>();

// When seeing tool call
if (message.tool_calls) {
  for (const tc of message.tool_calls) {
    toolCallMap.set(tc.id, tc);
    yield `9:${JSON.stringify({...})}`;
  }
}

// When seeing tool result
if (message.tool_call_id) {
  yield `a:${JSON.stringify({
    toolCallId: message.tool_call_id,
    result: message.content
  })}`;
}
```

#### 3. **Text Streaming**
Break text into chunks for smooth streaming:

```typescript
function* streamText(text: string) {
  const words = text.split(" ");
  for (const word of words) {
    yield `0:${JSON.stringify(word + " ")}\n`;
    // Optional: add delay for UX
    await sleep(10);
  }
}
```

---

## Tool Calls Integration

### LangGraph Tool Call Structure

```typescript
// AI Message with tool calls
{
  type: "ai",
  content: "I'll check the weather",
  tool_calls: [
    {
      id: "call_abc123",
      name: "get_weather",
      args: { city: "San Francisco" }
    }
  ]
}

// Tool Result Message
{
  type: "tool",
  content: "Sunny, 72°F",
  tool_call_id: "call_abc123",
  name: "get_weather"
}
```

### AI SDK Tool Call Format

```typescript
// useChat message structure
{
  id: "msg-1",
  role: "assistant",
  content: "I'll check the weather",
  toolInvocations: [
    {
      state: "call",
      toolCallId: "call_abc123",
      toolName: "get_weather",
      args: { city: "San Francisco" }
    },
    {
      state: "result",
      toolCallId: "call_abc123",
      toolName: "get_weather",
      args: { city: "San Francisco" },
      result: "Sunny, 72°F"
    }
  ]
}
```

### Conversion Logic

```typescript
// 1. Convert LangGraph → AI SDK stream
if (message.tool_calls) {
  for (const toolCall of message.tool_calls) {
    // Optional: Stream args incrementally
    yield `b:${JSON.stringify({ toolCallId: toolCall.id })}\n`;

    const argsJson = JSON.stringify(toolCall.args);
    for (let i = 0; i < argsJson.length; i += 10) {
      yield `c:${JSON.stringify({
        toolCallId: toolCall.id,
        argsTextDelta: argsJson.slice(i, i + 10)
      })}\n`;
    }

    // Complete tool call
    yield `9:${JSON.stringify({
      toolCallId: toolCall.id,
      toolName: toolCall.name,
      args: toolCall.args
    })}\n`;
  }
}

// 2. Convert tool results
if (message.type === "tool") {
  yield `a:${JSON.stringify({
    toolCallId: message.tool_call_id,
    result: message.content
  })}\n`;
}
```

### Frontend Integration

```typescript
'use client';

import { useChat } from '@ai-sdk/react';

export function ChatComponent() {
  const { messages, input, handleSubmit } = useChat({
    api: '/api/chat',
  });

  return (
    <div>
      {messages.map((message) => (
        <div key={message.id}>
          <strong>{message.role}:</strong> {message.content}

          {/* Render tool invocations */}
          {message.toolInvocations?.map((inv) => (
            <div key={inv.toolCallId}>
              {inv.state === 'call' && (
                <div>🔧 Calling {inv.toolName}...</div>
              )}
              {inv.state === 'result' && (
                <div>✅ Result: {JSON.stringify(inv.result)}</div>
              )}
            </div>
          ))}
        </div>
      ))}

      <form onSubmit={handleSubmit}>
        <input value={input} onChange={(e) => setInput(e.target.value)} />
      </form>
    </div>
  );
}
```

---

## Complete Example

See the complete working examples:

1. **`examples/ai-sdk-adapter.ts`** - Generic adapter class
2. **`examples/ai-sdk-nextjs-example.ts`** - Full Next.js API route with LangGraph agent

### Quick Start

```bash
# 1. Install dependencies
npm install @langchain/langgraph @langchain/openai @ai-sdk/react

# 2. Set environment variables
export OPENAI_API_KEY=your-key

# 3. Copy example files to your Next.js project
cp examples/ai-sdk-nextjs-example.ts app/api/chat/route.ts

# 4. Use in your React component
import { useChat } from '@ai-sdk/react';
```

---

## Advanced Features

### 1. **Interrupt/Resume Support**

LangGraph's interrupt/resume can be mapped to AI SDK by pausing the stream:

```typescript
// Detect interrupt
if (values.__interrupt__) {
  yield `2:[${JSON.stringify({
    type: "interrupt",
    value: values.__interrupt__[0].value
  })}]\n`;

  // Don't send finish event yet
  return;
}

// Resume by including command in next request
const graphStream = graph.stream(
  { messages },
  { command: { resume: userResponse } }
);
```

### 2. **Custom Data Streaming**

Stream custom metadata using `2:` code:

```typescript
yield `2:[${JSON.stringify({
  type: "agent_thinking",
  thought: "Analyzing the question..."
})}]\n`;
```

### 3. **Error Handling**

```typescript
try {
  for await (const chunk of graphStream) {
    // Process...
  }
} catch (error) {
  yield `3:${JSON.stringify({
    error: error.name,
    message: error.message
  })}\n`;

  yield `e:${JSON.stringify({
    finishReason: "error",
    usage: {...}
  })}\n`;
}
```

---

## Testing

Test your adapter with curl:

```bash
curl -N http://localhost:3000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What'\''s the weather in SF?"}
    ]
  }'
```

Expected output:
```
f:{"messageId":"msg-001"}
0:"I'll"
0:" check"
0:" the"
0:" weather"
0:" for"
0:" you."
9:{"toolCallId":"call_abc","toolName":"get_weather","args":{"city":"San Francisco"}}
a:{"toolCallId":"call_abc","result":"Sunny, 72°F"}
0:"The"
0:" weather"
0:" is"
0:" sunny."
e:{"finishReason":"stop","usage":{"promptTokens":50,"completionTokens":30},"isContinued":false}
d:{"finishReason":"stop"}
```

---

## Troubleshooting

### Issue: `useChat` not receiving messages

**Solution**: Ensure headers are correct:
```typescript
"X-Vercel-AI-Data-Stream": "v1",
"Content-Type": "text/plain; charset=utf-8"
```

### Issue: Tool calls not displaying

**Solution**: Ensure tool call IDs match between `9` and `a` events:
```typescript
// Tool call
9:{"toolCallId":"SAME_ID","toolName":"..."}
// Tool result
a:{"toolCallId":"SAME_ID","result":"..."}
```

### Issue: Text appearing all at once

**Solution**: Send smaller chunks with `0:` events:
```typescript
// Bad: Large chunk
0:"This is a very long response..."

// Good: Small chunks
0:"This"
0:" is"
0:" a"
```

---

## Resources

- [AI SDK Stream Protocol Docs](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol)
- [useChat API Reference](https://ai-sdk.dev/docs/reference/ai-sdk-ui/use-chat)
- [LangGraph Streaming](https://langchain-ai.github.io/langgraphjs/concepts/streaming/)
- [Example Implementations](https://github.com/elementary-data/py-ai-datastream)

---

## License

MIT
