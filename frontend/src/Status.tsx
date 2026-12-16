// A thread's or agent's state as a shape plus the word, never colour alone.

import type { AgentState } from "./api";

export type StatusWord = "open" | "done" | AgentState;

const SHAPE: Record<StatusWord, string> = { open: "ring", running: "ring", done: "dot", failed: "warn", stopped: "stopped" };

export function Shape({ status }: { status: StatusWord }) {
  return <span className={`shape shape-${SHAPE[status]}`} aria-hidden="true">{status === "failed" ? "!" : null}</span>;
}

export function Status({ status }: { status: StatusWord }) {
  return <span className="status"><Shape status={status} /> {status}</span>;
}
