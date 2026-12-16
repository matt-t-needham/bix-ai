// Renders a sourcemap Doc to React. Every piece of text is a
// <span data-run data-o> so a DOM selection maps back to source offsets
// (anchors/dom.ts); anchored source ranges come back as <mark>s. Model output
// is untrusted: nothing here sets HTML, raw HTML in the markdown shows as
// text, links are http(s)/mailto only and images are never loaded.

import { createElement, memo, type KeyboardEvent, type ReactNode } from "react";
import type { AgentState } from "./api";
import { Status } from "./Status";
import { segments, type Doc, type Mark, type RNode } from "./anchors/sourcemap";

export interface MarkInfo extends Mark {
  className: string;
  /** Set on an agent's title line. */
  agent?: AgentState;
}

interface Props {
  doc: Doc;
  marks: MarkInfo[];
  onMark?: (ids: number[], opts?: { keyboard: boolean }) => void;
}

function renderRun(doc: Doc, i: number, marks: MarkInfo[], onMark: Props["onMark"]): ReactNode[] {
  const run = doc.runs[i];
  if (!run) return [];
  const here = marks.filter((m) => m.end > (run.srcStart[0] ?? 0) && m.start < (run.srcEnd[run.srcEnd.length - 1] ?? 0));
  return segments(run, here).map((seg) => {
    const text = (
      <span key={`${i}:${seg.from}`} data-run={i} data-o={seg.from}>
        {run.value.slice(seg.from, seg.to)}
      </span>
    );
    if (!seg.marks.length) return text;
    // The innermost (shortest) anchor styles and answers the click.
    const covering = here.filter((m) => seg.marks.includes(m.id)).sort((a, b) => a.end - a.start - (b.end - b.start));
    const top = covering[0];
    return (
      <mark
        key={`m${i}:${seg.from}`}
        className={top?.className}
        data-anchors={seg.marks.join(" ")}
        onClick={(e) => {
          e.stopPropagation(); // inside an agent's line, which would answer too
          onMark?.(covering.map((m) => m.id));
        }}
      >
        {text}
      </mark>
    );
  });
}

/** An agent's title line: one button for the whole line, with the agent's state after the
 * title. The server writes the line as a paragraph of its own. The user's own anchors can
 * sit inside it and still answer for themselves. */
function AgentLine({ mark, onMark, children }: { mark: MarkInfo & { agent: AgentState }; onMark: Props["onMark"]; children: ReactNode }) {
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    onMark?.([mark.id], { keyboard: true });
  };
  return (
    <p className="agent-line">
      <span role="button" tabIndex={0} data-agent-anchor={mark.id} onClick={() => onMark?.([mark.id])} onKeyDown={onKey}>
        <mark className={mark.className} data-anchors={mark.id}>{children}</mark>{" "}
        <Status status={mark.agent} />
      </span>
    </p>
  );
}

const isAgentMark = (m: MarkInfo): m is MarkInfo & { agent: AgentState } => m.agent !== undefined;

function renderNodes(doc: Doc, nodes: RNode[], marks: MarkInfo[], onMark: Props["onMark"], path: string, inAgentLine = false): ReactNode[] {
  return nodes.flatMap((n, k): ReactNode[] => {
    if (n.t === "run") return renderRun(doc, n.run, marks, onMark);
    const key = `${path}.${k}`;
    const agent = n.at === undefined ? undefined : marks.filter(isAgentMark).find((m) => m.start === n.at);
    if (agent) {
      const others = marks.filter((m) => m !== agent);
      return [<AgentLine key={key} mark={agent} onMark={onMark}>{renderNodes(doc, n.children, others, onMark, key, true)}</AgentLine>];
    }
    const props: Record<string, string> = { key };
    for (const [name, value] of Object.entries(n.attrs ?? {})) props[name === "class" ? "className" : name] = value;
    if (inAgentLine) delete props.href; // the title opens the agent's thread, even where it reads as an address
    if (n.tag === "a" && props.href) {
      props.target = "_blank";
      props.rel = "noopener noreferrer";
    }
    const children = renderNodes(doc, n.children, marks, onMark, key, inAgentLine);
    return [createElement(n.tag, props, ...(children.length ? children : []))];
  });
}

export const Markdown = memo(function Markdown({ doc, marks, onMark }: Props) {
  return <>{renderNodes(doc, doc.tree, marks, onMark, "r")}</>;
});
