import { expect, it } from "vitest";
import type { Anchor, ConversationFull, Message, Thread, TurnEvent } from "./api";
import { foldTurn, NEW_TURN, withTurn } from "./turn";

const message = (id: number, role: Message["role"], thread_id: number | null, over: Partial<Message> = {}): Message => ({
  id, role, thread_id, parent_id: null, content: "", mode: null, model: null, version_group: id, version: 1,
  version_count: 1, status: role === "user" ? "complete" : "streaming", error: null, usage: null, created_at: "", ...over,
});
const thread = (id: number, parent: number | null, over: Partial<Thread> = {}): Thread => ({
  id, anchor_id: id + 100, parent_thread_id: parent, status: "open", summary: null, folded_after_message_id: null,
  agent_title: `agent ${id}`, agent_state: "running", created_at: "", done_at: null, ...over,
});
const anchor = (id: number, message_id: number): Anchor => ({
  id, message_id, kind: "thread", name: `agent ${id - 100}`, start: 0, end: 1, quote: "", body: null, active: true, created_at: "",
});
const started = (t: number, brief: number, parent: number | null, on: number): TurnEvent => ({
  event: "agent_started",
  data: { thread: thread(t, parent), anchor: anchor(t + 100, on), messages: [message(brief, "user", t), message(brief + 1, "assistant", t)] },
});
const says = (t: number, id: number, text: string): TurnEvent =>
  ({ event: "agent_event", data: { thread_id: t, message_id: id, event: "text", data: { text } } });

const SERVER: ConversationFull = {
  conversation: { id: 1, title: "", mode: "pro", model: "m", created_at: "", updated_at: "" },
  messages: [message(1, "user", null, { content: "earlier" }), message(2, "assistant", null, { parent_id: 1, status: "complete", content: "answer" })],
  anchors: [], threads: [], drafts: [],
};

const EVENTS: TurnEvent[] = [
  { event: "user_message", data: message(3, "user", null, { parent_id: 2, content: "q" }) },
  { event: "assistant_message", data: message(4, "assistant", null, { parent_id: 3 }) },
  { event: "text", data: { text: "Two parts." } },
  started(7, 10, null, 4),
  started(8, 12, null, 4),
  says(8, 13, "B1 "),
  { event: "agent_event", data: { thread_id: 7, message_id: 11, event: "status", data: { message: "Looking up a.com" } } },
  { event: "text", data: { text: " Both run." } },
  { event: "status", data: { message: "Looking up main.com" } },
  says(7, 11, "A1 "),
  started(9, 14, 8, 13),
  says(9, 15, "nested"),
  says(8, 13, "B2"),
  { event: "agent_finished", data: {
    thread: thread(7, null, { status: "done", agent_state: "failed" }),
    message: message(11, "assistant", 7, { status: "error", error: "no", content: "A1 " }),
  } },
];

it("keeps interleaved agents, a nested one and the reply each in their own message", () => {
  const turn = EVENTS.reduce(foldTurn, NEW_TURN);
  const full = withTurn(SERVER, turn);
  expect(full.messages.filter((m) => m.role === "assistant").map((m) => [m.id, m.thread_id, m.content, m.status])).toEqual([
    [2, null, "answer", "complete"],
    [4, null, "Two parts. Both run.", "streaming"],
    [11, 7, "A1 ", "error"],
    [13, 8, "B1 B2", "streaming"],
    [15, 9, "nested", "streaming"],
  ]);
  expect(full.threads.map((t) => [t.id, t.parent_thread_id, t.agent_state])).toEqual([[7, null, "failed"], [8, null, "running"], [9, 8, "running"]]);
  // Text ends the step its own message reported, and only that one.
  expect(turn.live.status).toMatchObject({ 11: "", 4: "Looking up main.com" });
});

it("lays what has streamed over an older copy from the server, however often", () => {
  const turn = EVENTS.reduce(foldTurn, NEW_TURN);
  const expected = withTurn(SERVER, turn);
  // Read by the server earlier in the same reply: less text, agents still running, one missing.
  const older = withTurn(SERVER, EVENTS.slice(0, 5).reduce(foldTurn, NEW_TURN));
  expect(withTurn(older, turn)).toEqual(expected);
  expect(withTurn(expected, turn)).toEqual(expected);
});
