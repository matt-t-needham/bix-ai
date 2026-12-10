// DOM selection → source range, for one message rendered by Markdown.tsx.
// A boundary inside a run span maps directly; one elsewhere (between blocks,
// on a list marker, past the message's end) snaps to the nearest run inside
// the selection. The result says whether it is exact: the user is shown the
// quote before anything is created when it isn't.

import { buildDoc, buildPlainDoc, renderedBetween, toSource, type Doc, type Mapped, type RunPoint } from "./sourcemap";

const cache = new Map<string, Doc>();

/** Docs are pure functions of (role, content); complete messages never change,
 * so theirs are cached. A streaming reply's partial text is not. */
export function docFor(role: "user" | "assistant", content: string, complete: boolean): Doc {
  const build = () => (role === "user" ? buildPlainDoc(content) : buildDoc(content));
  if (!complete) return build();
  const key = `${role}\u0000${content}`;
  let doc = cache.get(key);
  if (!doc) {
    doc = build();
    if (cache.size > 500) cache.clear();
    cache.set(key, doc);
  }
  return doc;
}

function runSpans(root: Element): HTMLElement[] {
  return Array.from(root.querySelectorAll<HTMLElement>("span[data-run]"));
}

function spanPoint(span: HTMLElement, offsetInSpan: number): RunPoint {
  return { run: Number(span.dataset.run), index: Number(span.dataset.o) + offsetInSpan };
}

/** Map one boundary; `side` says which way to snap when it isn't inside a run. */
function boundary(root: Element, node: Node, offset: number, side: "start" | "end"): { point: RunPoint; snapped: boolean } | null {
  const parent = node.nodeType === Node.TEXT_NODE ? node.parentElement : null;
  if (parent?.dataset.run !== undefined && root.contains(parent)) {
    return { point: spanPoint(parent, offset), snapped: false };
  }
  const spans = runSpans(root);
  const at = document.createRange();
  try {
    at.setStart(node, offset);
  } catch (e) {
    console.warn("selection boundary not addressable", e);
    return null;
  }
  at.collapse(true);
  if (side === "start") {
    const next = spans.find((s) => s.firstChild && at.comparePoint(s.firstChild, 0) >= 0);
    return next ? { point: spanPoint(next, 0), snapped: true } : null;
  }
  const prev = [...spans].reverse().find((s) => s.firstChild && at.comparePoint(s.firstChild, s.textContent?.length ?? 0) <= 0);
  return prev ? { point: spanPoint(prev, prev.textContent?.length ?? 0), snapped: true } : null;
}

export interface Picked extends Mapped {
  messageId: number;
  rect: DOMRect;
}

const squash = (s: string) => s.replace(/\s+/g, "");

/** The current selection as an anchorable range, or null if it isn't in a complete message. */
export function pickSelection(lookup: (messageId: number) => Doc | null): Picked | null {
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || sel.rangeCount === 0) return null;
  const range = sel.getRangeAt(0);
  const el = (n: Node) => (n instanceof Element ? n : n.parentElement);
  const root = el(range.startContainer)?.closest<HTMLElement>("[data-msg]")
    ?? el(range.endContainer)?.closest<HTMLElement>("[data-msg]");
  if (!root || root.dataset.anchorable !== "1") return null;
  const doc = lookup(Number(root.dataset.msg));
  if (!doc) return null;

  const startIn = root.contains(range.startContainer);
  const endIn = root.contains(range.endContainer);
  const a = startIn ? boundary(root, range.startContainer, range.startOffset, "start") : boundary(root, root, 0, "start");
  const b = endIn ? boundary(root, range.endContainer, range.endOffset, "end") : boundary(root, root, root.childNodes.length, "end");
  if (!a || !b) return null;
  const mapped = toSource(doc, a.point, b.point);
  if (!mapped) return null;

  // Exact when both ends were inside this message and the text we'll quote
  // reads the same as what's highlighted on screen (whitespace aside).
  const sameText = squash(renderedBetween(doc, a.point, b.point)) === squash(sel.toString());
  const exact = mapped.exact && startIn && endIn && sameText;
  return { ...mapped, exact, messageId: Number(root.dataset.msg), rect: range.getBoundingClientRect() };
}
