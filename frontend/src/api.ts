// Typed client for docs/api.md. Every response is checked at the boundary
// only as far as "is JSON"; shapes follow the contract.

export type Mode = "local" | "pro" | "api" | "openrouter";

export interface Choice {
  mode: Mode;
  model: string;
}

export interface Conversation {
  id: number;
  title: string;
  mode: Mode;
  model: string;
  created_at: string;
  updated_at: string;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  estimated: boolean;
}

export interface Message {
  id: number;
  thread_id: number | null;
  parent_id: number | null;
  role: "user" | "assistant";
  content: string;
  mode: Mode | null;
  model: string | null;
  version_group: number;
  version: number;
  version_count: number;
  status: "complete" | "streaming" | "error";
  error: string | null;
  usage: Usage | null;
  created_at: string;
}

export type AnchorKind = "thread" | "note" | "bookmark" | "questions";

export interface Anchor {
  id: number;
  message_id: number;
  kind: AnchorKind;
  start: number;
  end: number;
  quote: string;
  body: string | null;
  active: boolean;
  created_at: string;
}

export type AgentState = "running" | "done" | "failed" | "stopped";

export interface Thread {
  id: number;
  anchor_id: number;
  parent_thread_id: number | null;
  status: "open" | "done";
  summary: string | null;
  folded_after_message_id: number | null;
  /** Both null for the user's own threads. */
  agent_title: string | null;
  agent_state: AgentState | null;
  created_at: string;
  done_at: string | null;
}

export interface QuestionItem {
  id: number;
  anchor_id: number;
  /** The reply that asked it. */
  message_id: number;
  index: number;
  /** Markdown source, on one line. */
  text: string;
  state: "open" | "answered";
  answered_by: "model" | "user" | null;
  answered_in_message_id: number | null;
}

export interface Draft {
  thread_id: number | null;
  body: string;
  updated_at: string;
}

export interface ConversationFull {
  conversation: Conversation;
  messages: Message[];
  anchors: Anchor[];
  threads: Thread[];
  question_items: QuestionItem[];
  drafts: Draft[];
}

export interface ModelsCatalogue {
  default: Choice;
  local: { ok: boolean; message?: string; models: { name: string; loaded?: boolean }[] };
  pro: { models: { id: string; name: string }[] };
  api: { configured: boolean; models: { id: string; name: string }[] };
  openrouter: {
    configured: boolean;
    models: { id: string; name: string }[];
    spend: { today_usd: number; day_cap_usd: number };
  };
}

export interface Settings {
  max_agents: number;
}

/** A live reading; `null` and `ok: false` are failed readings. */
export interface SystemReading {
  cpu_percent: number | null;
  ram: { used_bytes: number; total_bytes: number } | null;
  gpu: { ok: true; models: { name: string; vram_bytes: number }[] } | { ok: false; message: string };
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));

async function errorOf(r: Response): Promise<ApiError> {
  let message = `${r.status} ${r.statusText}`;
  try {
    const body: unknown = await r.json();
    if (body && typeof body === "object" && "error" in body && typeof body.error === "string") {
      message = body.error;
    }
  } catch (e) {
    // Not JSON (a proxy error page): the status line is the best we have.
    console.warn("non-JSON error body", e);
  }
  return new ApiError(r.status, message);
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, {
    method,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw await errorOf(r);
  return decode<T>(await r.text());
}

/** The one trusted boundary: the server's JSON is taken to match docs/api.md. */
function decode<T>(text: string): T {
  // A narrow cast on purpose: the contract fixes each route's and event's shape.
  return JSON.parse(text) as T;
}

export const api = {
  models: () => call<ModelsCatalogue>("GET", "/api/models"),
  settings: () => call<Settings>("GET", "/api/settings"),
  saveSettings: (s: Settings) => call<Settings>("PUT", "/api/settings", s),
  system: () => call<SystemReading>("GET", "/api/system"),
  version: () => call<{ git_sha: string; built_at: string }>("GET", "/version"),
  conversations: () => call<{ conversations: Conversation[] }>("GET", "/api/conversations"),
  createConversation: (c: Partial<Choice>) => call<Conversation>("POST", "/api/conversations", c),
  conversation: (id: number) => call<ConversationFull>("GET", `/api/conversations/${id}`),
  patchConversation: (id: number, b: Partial<Choice> & { title?: string }) =>
    call<Conversation>("PATCH", `/api/conversations/${id}`, b),
  deleteConversation: (id: number) => call<{ ok: true }>("DELETE", `/api/conversations/${id}`),
  draft: (convId: number, threadId: number | null, body: string) =>
    call<{ ok: true }>("PUT", `/api/conversations/${convId}/draft`, { thread_id: threadId, body }),
  createAnchor: (convId: number, b: { message_id: number; kind: AnchorKind; start: number; end: number; quote: string }) =>
    call<{ anchor: Anchor; thread?: Thread }>("POST", `/api/conversations/${convId}/anchors`, b),
  patchNote: (id: number, body: string) => call<Anchor>("PATCH", `/api/anchors/${id}`, { body }),
  deleteAnchor: (id: number) => call<{ ok: true }>("DELETE", `/api/anchors/${id}`),
  setQuestion: (id: number, state: QuestionItem["state"]) => call<QuestionItem>("PATCH", `/api/questions/${id}`, { state }),
  threadDone: (id: number) => call<Thread>("POST", `/api/threads/${id}/done`),
  versions: (id: number) => call<{ version_group: number; versions: Message[] }>("GET", `/api/messages/${id}/versions`),
  activate: (id: number) => call<Message>("POST", `/api/messages/${id}/activate`),
};

// ── Streaming turns ─────────────────────────────────────────────────────────

interface AgentStarted {
  thread: Thread;
  anchor: Anchor;
  messages: Message[];
}

/** One event of an agent's reply: a normal event plus the message it belongs to. */
export type AgentEvent = { thread_id: number; message_id: number } & (
  | { event: "text" | "thinking"; data: { text: string } }
  | { event: "status"; data: { message: string } }
);

export type TurnEvent =
  | { event: "user_message"; data: Message }
  | { event: "assistant_message"; data: Message }
  | { event: "status"; data: { message: string } }
  | { event: "thinking"; data: { text: string } }
  | { event: "text"; data: { text: string } }
  | { event: "agent_started"; data: AgentStarted }
  | { event: "agent_event"; data: AgentEvent }
  | { event: "agent_finished"; data: { thread: Thread; message: Message } }
  | { event: "usage"; data: Usage & { ttft_ms?: number; elapsed_ms?: number } }
  | { event: "error"; data: { message: string; quota?: boolean } }
  | { event: "done"; data: { user_message_id: number; assistant_message_id: number; status: "complete" | "error" } };

function toEvent(event: string, raw: string): TurnEvent | null {
  switch (event) {
    case "user_message":
    case "assistant_message":
      return { event, data: decode<Message>(raw) };
    case "status":
      return { event, data: decode<{ message: string }>(raw) };
    case "thinking":
    case "text":
      return { event, data: decode<{ text: string }>(raw) };
    case "agent_started":
      return { event, data: decode<AgentStarted>(raw) };
    case "agent_event":
      return { event, data: decode<AgentEvent>(raw) };
    case "agent_finished":
      return { event, data: decode<{ thread: Thread; message: Message }>(raw) };
    case "usage":
      return { event, data: decode<Usage & { ttft_ms?: number; elapsed_ms?: number }>(raw) };
    case "error":
      return { event, data: decode<{ message: string; quota?: boolean }>(raw) };
    case "done":
      return { event, data: decode<Extract<TurnEvent, { event: "done" }>["data"]>(raw) };
    default:
      return null; // tool_call / tool_result: the reload after the reply shows what they changed
  }
}

/** Incremental SSE parser: feed it decoded chunks, get whole events back.
 * Events can be split anywhere across chunks; `:` lines are keepalives. */
export class SseParser {
  private buf = "";

  push(chunk: string): TurnEvent[] {
    // CRLF may be split across chunks; dropping every CR handles both halves.
    this.buf += chunk.replace(/\r/g, "");
    const out: TurnEvent[] = [];
    let cut: number;
    while ((cut = this.buf.indexOf("\n\n")) !== -1) {
      const block = this.buf.slice(0, cut);
      this.buf = this.buf.slice(cut + 2);
      let event = "";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      const parsed = event && data.length ? toEvent(event, data.join("\n")) : null;
      if (parsed) out.push(parsed);
    }
    return out;
  }
}

/** POST a turn and yield its events. Throws ApiError for a non-stream (4xx/5xx JSON) answer. */
export async function* streamTurn(path: string, body: object, signal: AbortSignal): AsyncGenerator<TurnEvent> {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok || !r.body) throw await errorOf(r);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SseParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    yield* parser.push(value);
  }
}
