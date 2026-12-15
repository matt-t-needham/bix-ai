// Right-hand panels: threads (nested ones stack further over) and notes.
// On a phone (< 900px) the top panel is full-screen with a back control.

import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Anchor } from "./api";
import { docFor } from "./anchors/dom";
import { Composer, Messages } from "./Lane";
import { Markdown } from "./Markdown";
import { laneKey, laneMessages, useApp, useStickToBottom, type Panel } from "./state";

/** The anchored passage, rendered the way its message is (markdown for replies). */
function Quoted({ anchor }: { anchor: Anchor }) {
  const { full, actions } = useApp();
  const role = full?.messages.find((m) => m.id === anchor.message_id)?.role ?? "assistant";
  return (
    <blockquote className={`quoted${role === "assistant" ? " md" : ""}`} onClick={() => actions.openAnchor(anchor.id, { scroll: true })}>
      <Markdown doc={docFor(role, anchor.quote, true)} marks={[]} />
    </blockquote>
  );
}

/** Back-strips shown at most; deeper panels sit wholly under the oldest strip. */
const MAX_STRIPS = 4;

export function PanelStack({ stack, inert }: { stack: Panel[]; inert: boolean }) {
  const { actions } = useApp();
  const strips = Math.min(stack.length - 1, MAX_STRIPS);
  return (
    <>
      {stack.map((p, i) => (
        <section
          key={p.kind === "thread" ? `t${p.threadId}` : `n${p.anchorId}`}
          className={`panel${i === stack.length - 1 ? " is-top" : " under"}`}
          // Strips this panel's left edge sits in from the stack's left edge:
          // the oldest panel shown is 0, the top one `strips`.
          data-inset={strips - Math.min(stack.length - 1 - i, strips)}
          aria-label={p.kind === "thread" ? "Thread" : "Note"}
          inert={inert}
          onClick={i === stack.length - 1 ? undefined : () => actions.popTo(i + 1)}
        >
          {p.kind === "thread" ? <ThreadPanel threadId={p.threadId} /> : <NotePanel anchorId={p.anchorId} />}
        </section>
      ))}
    </>
  );
}

function PanelHead({ title, status }: { title: string; status?: "open" | "done" }) {
  const { actions } = useApp();
  return (
    <header className="panel-head">
      <button className="ghost back" onClick={() => actions.closePanel()} aria-label="Back">
        <span aria-hidden="true">‹</span> Back
      </button>
      <span className="bix-label">{title}</span>
      {status ? <Status status={status} /> : <span />}
    </header>
  );
}

export function Status({ status }: { status: "open" | "done" }) {
  return (
    <span className={`status status-${status}`}>
      <span className={`shape shape-${status}`} aria-hidden="true" />
      {status}
    </span>
  );
}

function ThreadPanel({ threadId }: { threadId: number }) {
  const { full, busy, actions } = useApp();
  const [marking, setMarking] = useState(false);
  const thread = full?.threads.find((t) => t.id === threadId);
  const anchor = full?.anchors.find((a) => a.id === thread?.anchor_id);
  const msgs = full ? laneMessages(full, threadId) : [];
  const scrollRef = useStickToBottom(`${msgs.length}:${msgs[msgs.length - 1]?.content.length ?? 0}`);
  if (!full || !thread) return <PanelHead title="Thread" />;
  const canFinish = thread.status === "open" && msgs.some((m) => m.role === "assistant" && m.status === "complete");
  const done = thread.status === "done";
  const finish = async () => {
    setMarking(true);
    try {
      await actions.markDone(threadId);
    } finally {
      setMarking(false);
    }
  };
  return (
    <>
      <PanelHead title="Thread" status={thread.status} />
      <div className="panel-scroll" ref={scrollRef}>
        {anchor ? (
          <Quoted anchor={anchor} />
        ) : null}
        <Messages lane={threadId} />
        {!msgs.length ? <p className="hint">Ask about the quoted passage. This thread sees the main thread up to it.</p> : null}
        {done ? (
          <div className="summary">
            <span className="bix-label">Folded back with this summary</span>
            <p>{thread.summary}</p>
          </div>
        ) : null}
      </div>
      {done ? null : (
        <div className="panel-foot">
          <Composer key={`${full.conversation.id}:${threadId}`} lane={threadId} placeholder="Reply in this thread" />
          <button
            className="ghost done-btn"
            disabled={!canFinish || marking || busy.has(laneKey(threadId))}
            title={canFinish ? "Summarise and fold back into the main thread" : "Needs a reply first"}
            onClick={() => void finish()}
          >
            {marking ? "Summarising…" : "Mark done"}
          </button>
        </div>
      )}
    </>
  );
}

type SaveState = "saved" | "saving" | "error";

function NotePanel({ anchorId }: { anchorId: number }) {
  const { full, actions } = useApp();
  const anchor = full?.anchors.find((a) => a.id === anchorId);
  const [text, setText] = useState(anchor?.body ?? "");
  const [state, setState] = useState<SaveState>("saved");
  const [err, setErr] = useState("");
  const timer = useRef<number | undefined>(undefined);
  const latest = useRef(0);

  useEffect(() => () => window.clearTimeout(timer.current), []);
  if (!anchor) return <PanelHead title="Note" />;

  const change = (v: string) => {
    setText(v);
    setState("saving");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const n = ++latest.current;
      api.patchNote(anchorId, v).then(
        (a) => {
          if (n !== latest.current) return;
          setState("saved");
          actions.noteSaved(a);
        },
        (e: unknown) => {
          if (n !== latest.current) return;
          setState("error");
          setErr(e instanceof ApiError ? e.message : String(e));
        },
      );
    }, 400);
  };

  return (
    <>
      <PanelHead title="Note" />
      <div className="panel-scroll">
        <Quoted anchor={anchor} />
        <textarea className="note" value={text} autoFocus placeholder="Your note. Never sent to the model." onChange={(e) => change(e.target.value)} />
        <div className="meta">
          <span className={`save save-${state}`} role="status">
            {state === "saved" ? "Saved" : state === "saving" ? "Saving…" : (
              <><span className="shape shape-warn" aria-hidden="true">!</span> Not saved: {err}</>
            )}
          </span>
          <button className="linkish" onClick={() => void actions.deleteAnchor(anchor.id)}>Delete note</button>
        </div>
      </div>
    </>
  );
}
