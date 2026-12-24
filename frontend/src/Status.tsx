// A thread's or agent's state as a shape plus the word, never colour alone.
// The kit's .bix-status shapes, plus a local square for "stopped".

import type { AgentState } from "./api";

export type StatusWord = "open" | "done" | AgentState;

const KIT: Record<StatusWord, string> = { open: "idle", running: "idle", done: "ok", failed: "warn", stopped: "stopped" };

export function Shape({ status }: { status: StatusWord }) {
  return <span className="bix-status" data-s={KIT[status]} aria-hidden="true" />;
}

export function Status({ status }: { status: StatusWord }) {
  return <span className="bix-status" data-s={KIT[status]}>{status}</span>;
}
