// Rendered text ↔ markdown source offsets.
//
// Anchors are [start, end) offsets in UTF-16 code units (JS string indices)
// into a message's markdown source, and the server rejects an anchor whose
// quote isn't exactly content.slice(start, end). The user selects in rendered
// HTML, so every piece of rendered text has to know where it came from.
//
// buildDoc parses the source (micromark/mdast, which reports offsets in JS
// string indices) into a small render tree. Every piece of visible text is a
// Run: its rendered value plus, per code unit, the source range it came from
// (found by aligning the value against its node's source slice; escapes,
// entities, blockquote/list continuation prefixes and code fences are the
// characters skipped). Markdown.tsx renders runs as spans carrying the run
// index and value offset, so a DOM selection maps to (run, index) pairs, and
// toSource turns those into a source range. Highlights go the other way:
// segments splits a run at anchor boundaries.

import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { gfm } from "micromark-extension-gfm";
import type { Nodes, Parents } from "mdast";

export interface Run {
  value: string;
  /** Source offset of each code unit of `value`, and the offset just after it. */
  srcStart: number[];
  srcEnd: number[];
  /** False when some code unit couldn't be aligned with the source. */
  exact: boolean;
  /** Those code units' indices; each covers the source gap it sits in. */
  loose: number[];
}

export type RNode =
  | { t: "run"; run: number }
  /** `at`: a paragraph's source offset, which is how an agent's title line is found. */
  | { t: "el"; tag: string; attrs?: Record<string, string>; children: RNode[]; at?: number };

/** An inline container (bold, emphasis, strikethrough, link, inline code):
 * its whole source range and the source range of its visible text. */
export interface Wrapper {
  start: number;
  end: number;
  innerStart: number;
  innerEnd: number;
}

export interface Doc {
  source: string;
  runs: Run[];
  tree: RNode[];
  wrappers: Wrapper[];
}

export interface SourceRange {
  start: number;
  end: number;
}

/** A point in rendered text: a run and an index into its value (0..length). */
export interface RunPoint {
  run: number;
  index: number;
}

// ── Building ────────────────────────────────────────────────────────────────

/** Align `value` against source[from, to): each value code unit gets the
 * source position it matches; skipped source characters are markup. */
export function align(value: string, source: string, from: number, to: number): Run {
  const srcStart: number[] = [];
  const srcEnd: number[] = [];
  const loose: number[] = [];
  let s = from;
  for (let i = 0; i < value.length; i++) {
    const c = value[i];
    let j = s;
    while (j < to && source[j] !== c) j++;
    if (j >= to) {
      // Not in the source as written (an entity like &copy;): it gets the
      // source gap up to the next aligned character, filled in below.
      loose.push(i);
      srcStart.push(s);
      srcEnd.push(s);
      continue;
    }
    // An escaped character's source includes its backslash.
    srcStart.push(j > s && source[j - 1] === "\\" ? j - 1 : j);
    srcEnd.push(j + 1);
    s = j + 1;
  }
  for (const i of loose) {
    let k = i + 1;
    while (loose.includes(k)) k++;
    const gapEnd = k < value.length ? (srcStart[k] ?? to) : to;
    srcEnd[i] = Math.max(srcStart[i] ?? s, gapEnd);
  }
  return { value, srcStart, srcEnd, exact: loose.length === 0, loose };
}

function plainRun(value: string, offset: number): Run {
  // Per UTF-16 code unit (Array.from over a string would iterate code points).
  const srcStart: number[] = [];
  for (let i = 0; i < value.length; i++) srcStart.push(offset + i);
  return { value, srcStart, srcEnd: srcStart.map((n) => n + 1), exact: true, loose: [] };
}

/** A user message: shown as plain text, so the mapping is the identity. */
export function buildPlainDoc(source: string): Doc {
  const runs = source ? [plainRun(source, 0)] : [];
  return { source, runs, tree: runs.length ? [{ t: "run", run: 0 }] : [], wrappers: [] };
}

const SAFE_HREF = /^(https?:|mailto:)/i;

export function buildDoc(source: string): Doc {
  const root = fromMarkdown(source, { extensions: [gfm()], mdastExtensions: [gfmFromMarkdown()] });
  const runs: Run[] = [];
  const wrappers: Wrapper[] = [];

  const addRun = (run: Run): RNode | null => {
    if (!run.value) return null;
    runs.push(run);
    return { t: "run", run: runs.length - 1 };
  };

  // An address the source escapes (https\://…) still becomes a link, but in a pass over the
  // finished tree: the link and the text around it come out without positions. `place` finds
  // those again, in order, between the neighbours that do have one.
  const placed = new Map<Nodes, [number, number]>();
  const pos = (n: Nodes): [number, number] =>
    n.position ? [n.position.start.offset ?? 0, n.position.end.offset ?? 0] : placed.get(n) ?? [0, 0];

  const place = (n: Parents) => {
    let [from, to] = pos(n);
    n.children.forEach((c, i) => {
      if (!c.position) {
        const next = n.children.slice(i + 1).find((x) => x.position);
        const limit = next ? pos(next)[0] : to;
        const visible = c.type === "text" ? c.value
          : c.type === "link" ? c.children.map((x) => (x.type === "text" ? x.value : "")).join("") : "";
        const found = align(visible, source, from, limit);
        placed.set(c, [found.srcStart[0] ?? from, found.srcEnd[visible.length - 1] ?? from]);
      }
      from = pos(c)[1];
    });
  };

  const kids = (n: Parents): RNode[] => {
    if (n.children.some((c) => !c.position)) place(n);
    return n.children.flatMap((c) => walk(c));
  };

  const el = (tag: string, children: RNode[], attrs?: Record<string, string>): RNode[] => [
    attrs ? { t: "el", tag, attrs, children } : { t: "el", tag, children },
  ];

  /** Wrap an inline container: record where its visible text sits in the source. */
  const wrap = (n: Nodes, tag: string, attrs?: Record<string, string>): RNode[] => {
    // Inner = from its first child's start to its last child's end, so nested
    // wrappers chain: growing over a link then lands on the bold around it.
    const children = "children" in n ? kids(n) : [];
    if ("children" in n) {
      const first = n.children[0];
      const last = n.children[n.children.length - 1];
      if (first && last) {
        const [start, end] = pos(n);
        wrappers.push({ start, end, innerStart: pos(first)[0], innerEnd: pos(last)[1] });
      }
    }
    return el(tag, children, attrs);
  };

  const walk = (n: Nodes): RNode[] => {
    const [start, end] = pos(n);
    switch (n.type) {
      case "root":
        return kids(n);
      case "paragraph":
        return [{ t: "el", tag: "p", children: kids(n), at: start }];
      case "heading":
        return el(`h${Math.min(n.depth + 2, 6)}`, kids(n));
      case "thematicBreak":
        return el("hr", []);
      case "blockquote":
        return el("blockquote", kids(n));
      case "list":
        return el(n.ordered ? "ol" : "ul", kids(n),
          n.ordered && n.start != null && n.start !== 1 ? { start: String(n.start) } : undefined);
      case "listItem": {
        const box: RNode[] = n.checked == null ? [] : el("span", [], { class: n.checked ? "task done" : "task" });
        return el("li", [...box, ...kids(n)]);
      }
      case "code": {
        // Fenced: the value starts on the line after the fence; indented: at the node.
        const fenced = /^[ \t]*(`{3,}|~{3,})/.test(source.slice(start, end));
        const nl = source.indexOf("\n", start);
        const from = fenced && nl !== -1 && nl < end ? nl + 1 : start;
        const r = addRun(align(n.value, source, from, end));
        return el("pre", el("code", r ? [r] : []));
      }
      case "inlineCode": {
        const r = addRun(align(n.value, source, start, end));
        if (r) {
          const run = runs[runs.length - 1];
          if (run) {
            wrappers.push({ start, end, innerStart: run.srcStart[0] ?? start,
              innerEnd: run.srcEnd[run.srcEnd.length - 1] ?? end });
          }
        }
        return el("code", r ? [r] : []);
      }
      case "text":
      case "html": {
        const r = addRun(align(n.value, source, start, end));
        return r ? [r] : [];
      }
      case "emphasis":
        return wrap(n, "em");
      case "strong":
        return wrap(n, "strong");
      case "delete":
        return wrap(n, "del");
      case "link":
        return wrap(n, "a", SAFE_HREF.test(n.url) ? { href: n.url } : undefined);
      case "linkReference":
        return wrap(n, "span");
      case "break":
        return el("br", []);
      case "image":
      case "imageReference":
        // Images aren't loaded (CSP, untrusted model output); the alt text isn't selectable source.
        return el("span", [], { class: "img", "data-alt": n.alt ?? "image" });
      case "table": {
        const [head, ...body] = n.children;
        const row = (r: typeof head, cell: string): RNode[] =>
          r ? el("tr", r.children.flatMap((c) => el(cell, kids(c)))) : [];
        return el("div", el("table", [...el("thead", row(head, "th")),
          ...el("tbody", body.flatMap((r) => row(r, "td")))]), { class: "table" });
      }
      case "footnoteDefinition":
        return el("div", kids(n), { class: "footnote" });
      case "footnoteReference": {
        const r = addRun(align(`[^${n.label ?? n.identifier}]`, source, start, end));
        return el("sup", r ? [r] : []);
      }
      case "definition":
      case "yaml":
        return [];
      default:
        return "children" in n ? kids(n) : [];
    }
  };

  return { source, runs, tree: walk(root), wrappers };
}

// ── Rendered → source ───────────────────────────────────────────────────────

function startOf(run: Run, index: number): number {
  if (index < run.value.length) return run.srcStart[index] ?? 0;
  return run.srcEnd[run.value.length - 1] ?? 0;
}

function endOf(run: Run, index: number): number {
  if (index > 0) return run.srcEnd[index - 1] ?? 0;
  return run.srcStart[0] ?? 0;
}

/** True when the code units [from, to) of a run all aligned with the source. */
function alignedSpan(run: Run, from: number, to: number): boolean {
  return !run.loose.some((i) => i >= from && i < to);
}

/** Grow a range over the markup of inline containers it fully covers, so
 * selecting "bold" in "**bold**" quotes "**bold**", not "bold**"-style halves. */
export function growOverWrappers(range: SourceRange, wrappers: Wrapper[]): SourceRange {
  let { start, end } = range;
  let changed = true;
  while (changed) {
    changed = false;
    for (const w of wrappers) {
      if (start === w.innerStart && end >= w.innerEnd && start > w.start) {
        start = w.start;
        changed = true;
      }
      if (end === w.innerEnd && start <= w.start && end < w.end) {
        end = w.end;
        changed = true;
      }
    }
  }
  return { start, end };
}

export interface Mapped extends SourceRange {
  quote: string;
  /** False when a selected character had no exact source position. */
  exact: boolean;
}

/** A selection from point a to point b (either order) → a source range. */
export function toSource(doc: Doc, a: RunPoint, b: RunPoint): Mapped | null {
  const [from, to] =
    a.run < b.run || (a.run === b.run && a.index <= b.index) ? [a, b] : [b, a];
  const fromRun = doc.runs[from.run];
  const toRun = doc.runs[to.run];
  if (!fromRun || !toRun) return null;
  const raw = { start: startOf(fromRun, from.index), end: endOf(toRun, to.index) };
  if (raw.end <= raw.start) return null;
  let exact = true;
  for (let r = from.run; r <= to.run; r++) {
    const run = doc.runs[r];
    if (!run) continue;
    const lo = r === from.run ? from.index : 0;
    const hi = r === to.run ? to.index : run.value.length;
    if (!alignedSpan(run, lo, hi)) exact = false;
  }
  const { start, end } = growOverWrappers(raw, doc.wrappers);
  return { start, end, quote: doc.source.slice(start, end), exact };
}

/** The rendered text a selection covers (for checking it against the DOM's). */
export function renderedBetween(doc: Doc, a: RunPoint, b: RunPoint): string {
  let out = "";
  for (let r = a.run; r <= b.run; r++) {
    const v = doc.runs[r]?.value ?? "";
    out += v.slice(r === a.run ? a.index : 0, r === b.run ? b.index : v.length);
  }
  return out;
}

// ── Source → rendered (highlights) ──────────────────────────────────────────

export interface Mark {
  id: number;
  start: number;
  end: number;
}

export interface Segment {
  /** Value offsets [from, to) within the run. */
  from: number;
  to: number;
  /** Ids of the marks covering every code unit of this segment. */
  marks: number[];
}

/** Split a run into segments at mark boundaries. A code unit is covered by a
 * mark when its source range lies inside the mark's [start, end). */
export function segments(run: Run, marks: Mark[]): Segment[] {
  const out: Segment[] = [];
  const key = (i: number): number[] => {
    const s = run.srcStart[i] ?? 0;
    const e = run.srcEnd[i] ?? 0;
    return marks.filter((m) => s >= m.start && e <= m.end && s < m.end).map((m) => m.id);
  };
  let from = 0;
  let current = run.value.length ? key(0) : [];
  for (let i = 1; i <= run.value.length; i++) {
    const next = i < run.value.length ? key(i) : null;
    if (next === null || next.join() !== current.join()) {
      out.push({ from, to: i, marks: current });
      from = i;
      if (next) current = next;
    }
  }
  return out;
}
