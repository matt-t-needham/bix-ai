// Shared app state for the components below App, and pure helpers over a
// conversation (lanes, thread chains, marks).

import { createContext, useContext, useEffect, useLayoutEffect, useRef } from "react";
import type { AgentState, Anchor, Choice, ConversationFull, Message, QuestionItem, Thread } from "./api";
import type { MarkInfo } from "./Markdown";

/** A lane is the main thread (null) or one thread's id. */
export type Lane = number | null;

export type Panel = { kind: "thread"; threadId: number } | { kind: "note"; anchorId: number } | { kind: "questions"; anchorId: number };

export interface Live {
  thinking: Record<number, string>;
  status: Record<number, string>;
}

export interface Actions {
  send(lane: Lane, content: string): Promise<void>;
  stop(lane: Lane): void;
  edit(message: Message, content: string): Promise<void>;
  switchVersion(message: Message, delta: -1 | 1): Promise<void>;
  /** `focus`: opened from the keyboard, so the focus goes along into the panel. */
  openAnchor(anchorId: number, opts?: { scroll?: boolean; focus?: boolean }): void;
  openThread(threadId: number): void;
  closePanel(): void;
  /** Keep only the first `n` panels. */
  popTo(n: number): void;
  markDone(threadId: number): Promise<void>;
  saveDraft(lane: Lane, body: string): void;
  noteSaved(anchor: Anchor): void;
  setQuestion(id: number, state: QuestionItem["state"]): Promise<void>;
  deleteAnchor(anchorId: number): Promise<void>;
  fail(message: string): void;
}

export interface AppState {
  full: ConversationFull | null;
  busy: Set<string>;
  live: Live;
  flash: number | null;
  choice: Choice | null;
  actions: Actions;
}

export const Ctx = createContext<AppState | null>(null);

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside <Ctx.Provider>");
  return v;
}

export const laneKey = (lane: Lane) => (lane === null ? "main" : `t${lane}`);

export function laneMessages(full: ConversationFull, lane: Lane): Message[] {
  return full.messages.filter((m) => m.thread_id === lane);
}

/** A thread and its ancestors, root first. */
export function threadChain(full: ConversationFull, threadId: number): Thread[] {
  const chain: Thread[] = [];
  let t = full.threads.find((x) => x.id === threadId);
  while (t) {
    chain.unshift(t);
    const parent: number | null = t.parent_thread_id;
    t = parent === null ? undefined : full.threads.find((x) => x.id === parent);
  }
  return chain;
}

export function threadOfAnchor(full: ConversationFull, anchorId: number): Thread | undefined {
  return full.threads.find((t) => t.anchor_id === anchorId);
}

/** Set when the thread is an agent's, null when it's one of the user's own. */
export function agentOf(t: Thread | null | undefined): { title: string; state: AgentState } | null {
  return t && t.agent_title !== null && t.agent_state !== null ? { title: t.agent_title, state: t.agent_state } : null;
}

/** "2 of 3 open", or "all 3 answered". */
export function questionCount(items: QuestionItem[]): { open: number; words: string } {
  const open = items.filter((q) => q.state === "open").length;
  return { open, words: open ? `${open} of ${items.length} open` : `all ${items.length} answered` };
}

export function laneOfMessage(full: ConversationFull, messageId: number): Lane | undefined {
  const m = full.messages.find((x) => x.id === messageId);
  return m ? m.thread_id : undefined;
}

export function marksFor(full: ConversationFull, messageId: number): MarkInfo[] {
  return full.anchors
    .filter((a) => a.message_id === messageId && a.active && a.kind !== "questions")
    .map((a) => {
      const thread = a.kind === "thread" ? threadOfAnchor(full, a.id) : undefined;
      const agent = agentOf(thread);
      const look = agent ? " hl-agent" : thread?.status === "done" ? " is-done" : "";
      return { id: a.id, start: a.start, end: a.end, className: `hl hl-${a.kind}${look}`, agent: agent?.state };
    });
}

/** Insert a streamed message: a user message replaces whatever followed its
 * parent in its lane (an edit makes a new branch), a reply appends. */
export function withMessage(full: ConversationFull, m: Message): ConversationFull {
  const lane = full.messages.filter((x) => x.thread_id === m.thread_id);
  const others = full.messages.filter((x) => x.thread_id !== m.thread_id);
  let kept = lane.filter((x) => x.id !== m.id);
  if (m.role === "user") {
    const at = m.parent_id === null ? -1 : kept.findIndex((x) => x.id === m.parent_id);
    kept = kept.slice(0, at + 1);
  }
  return { ...full, messages: [...others, ...kept, m] };
}

/** Keep a scroll region pinned to the bottom while it grows, unless the reader scrolled up. */
export function useStickToBottom(dep: unknown) {
  const ref = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onScroll = () => {
      pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, []);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [dep]);
  return ref;
}

export function short(text: string, n = 80): string {
  const one = text.replace(/\s+/g, " ").trim();
  return one.length > n ? `${one.slice(0, n - 1)}…` : one;
}

/** A quoted passage for a list row: inline markdown delimiters and escapes
 *  dropped (links keep their text). The stored quote stays exact; this is display only. */
export function shortQuote(text: string, n = 80): string {
  const plain = text
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\\([!-/:-@[-`{-~])|\*\*|__|~~|\*|`/g, "$1");
  return short(plain, n);
}

/** The design system's accent "." after a title, unless it already ends in punctuation. */
export function needsDot(title: string): boolean {
  return !/[.…!?:;]$/.test(title.trim());
}
