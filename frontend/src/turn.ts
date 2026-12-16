// What one streaming reply has produced so far: its messages and its agents'
// threads, anchors and messages. The page shows the server's copy of the chat
// with this laid over it, so a reload in the middle of a reply, or leaving the
// chat and coming back, loses nothing that has streamed.

import type { Anchor, ConversationFull, Message, Thread, TurnEvent } from "./api";
import { withMessage, type Live } from "./state";

export interface Turn {
  replyId: number | null;
  messages: Message[];
  threads: Thread[];
  anchors: Anchor[];
  live: Live;
}

export const NEW_TURN: Turn = { replyId: null, messages: [], threads: [], anchors: [], live: { thinking: {}, status: {} } };

const put = <T extends { id: number }>(list: T[], x: T): T[] =>
  list.some((y) => y.id === x.id) ? list.map((y) => (y.id === x.id ? x : y)) : [...list, x];

function patch(turn: Turn, id: number | null, f: (m: Message) => Message): Turn {
  return { ...turn, messages: turn.messages.map((m) => (m.id === id ? f(m) : m)) };
}

function setStatus(turn: Turn, id: number, status: string): Turn {
  if ((turn.live.status[id] ?? "") === status) return turn;
  return { ...turn, live: { ...turn.live, status: { ...turn.live.status, [id]: status } } };
}

/** A `text`, `thinking` or `status` event for message `id`, the reply or an agent's. */
function output(turn: Turn, id: number | null, ev: { event: "text" | "thinking"; data: { text: string } } | { event: "status"; data: { message: string } }): Turn {
  if (id === null) return turn;
  switch (ev.event) {
    case "text":
      // Whatever the status said it was doing has led to this text.
      return setStatus(patch(turn, id, (m) => ({ ...m, content: m.content + ev.data.text })), id, "");
    case "thinking": {
      const thinking = { ...turn.live.thinking, [id]: (turn.live.thinking[id] ?? "") + ev.data.text };
      return { ...turn, live: { ...turn.live, thinking } };
    }
    case "status":
      return setStatus(turn, id, ev.data.message);
  }
}

export function foldTurn(turn: Turn, ev: TurnEvent): Turn {
  switch (ev.event) {
    case "user_message":
      return { ...turn, messages: put(turn.messages, ev.data) };
    case "assistant_message":
      return { ...turn, replyId: ev.data.id, messages: put(turn.messages, ev.data) };
    case "text":
    case "thinking":
    case "status":
      return output(turn, turn.replyId, ev);
    case "agent_started":
      return {
        ...turn,
        threads: put(turn.threads, ev.data.thread),
        anchors: put(turn.anchors, ev.data.anchor),
        messages: ev.data.messages.reduce(put, turn.messages),
      };
    case "agent_event":
      return output(turn, ev.data.message_id, ev.data);
    case "agent_finished":
      return { ...turn, threads: put(turn.threads, ev.data.thread), messages: put(turn.messages, ev.data.message) };
    case "usage": {
      const { input_tokens, output_tokens, estimated } = ev.data;
      return patch(turn, turn.replyId, (m) => ({ ...m, usage: { input_tokens, output_tokens, estimated } }));
    }
    case "error": {
      const error = ev.data.quota ? `Pro limit reached: ${ev.data.message}` : ev.data.message;
      return patch(turn, turn.replyId, (m) => ({ ...m, status: "error", error }));
    }
    case "done": {
      const { status } = ev.data;
      return patch(turn, turn.replyId, (m) => ({ ...m, status }));
    }
  }
}

/** The chat with a turn laid over it. Applying it again changes nothing. */
export function withTurn(full: ConversationFull, turn: Turn): ConversationFull {
  return {
    ...turn.messages.reduce(withMessage, full),
    threads: turn.threads.reduce(put, full.threads),
    anchors: turn.anchors.reduce(put, full.anchors),
  };
}
