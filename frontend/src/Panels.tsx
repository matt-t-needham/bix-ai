// Right-hand panels: threads (nested ones stack further over) and notes.
// On a phone (< 900px) the top panel is full-screen with a back control.

import { useEffect, useRef, useState } from "react";
import { api, ApiError, type AgentState, type Anchor } from "./api";
import { docFor } from "./anchors/dom";
import { Composer, Messages } from "./Lane";
import { Markdown } from "./Markdown";
import { Shape, Status, type StatusWord } from "./Status";
import { agentOf, laneKey, laneMessages, questionCount, shortQuote, useApp, useStickToBottom, type Panel } from "./state";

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
  const { full, actions } = useApp();
  const strips = Math.min(stack.length - 1, MAX_STRIPS);
  const name = (p: Panel) => {
    if (p.kind === "note") return "Note";
    if (p.kind === "questions") return "Questions";
    const agent = agentOf(full?.threads.find((t) => t.id === p.threadId));
    return agent ? `Agent: ${agent.title}` : "Thread";
  };

  // Closing the panel that held the focus would drop it at the top of the page:
  // put it back on the agent's line or the questions button the panel belongs to.
  const before = useRef(stack);
  useEffect(() => {
    const closed = before.current[stack.length];
    before.current = stack;
    if (!closed || document.activeElement !== document.body) return;
    if (closed.kind === "questions") {
      document.querySelector<HTMLElement>(`button[data-anchors="${closed.anchorId}"]`)?.focus({ preventScroll: true });
    }
    if (closed.kind !== "thread") return;
    const anchorId = full?.threads.find((t) => t.id === closed.threadId)?.anchor_id;
    document.querySelector<HTMLElement>(`[data-agent-anchor="${anchorId}"]`)?.focus({ preventScroll: true });
  }, [stack]);

  return (
    <>
      {stack.map((p, i) => (
        <section
          key={p.kind === "thread" ? `t${p.threadId}` : `n${p.anchorId}`}
          className={`panel${i === stack.length - 1 ? " is-top" : " under"}`}
          // Strips this panel's left edge sits in from the stack's left edge:
          // the oldest panel shown is 0, the top one `strips`.
          data-inset={strips - Math.min(stack.length - 1 - i, strips)}
          aria-label={name(p)}
          inert={inert}
          onClick={i === stack.length - 1 ? undefined : () => actions.popTo(i + 1)}
        >
          {p.kind === "thread" ? <ThreadPanel threadId={p.threadId} />
            : p.kind === "questions" ? <QuestionsPanel anchorId={p.anchorId} /> : <NotePanel anchorId={p.anchorId} />}
        </section>
      ))}
    </>
  );
}

function PanelHead({ title, status, agent = false }: { title: string; status?: StatusWord; agent?: boolean }) {
  const { actions } = useApp();
  return (
    <header className="panel-head">
      <button className="ghost back" onClick={() => actions.closePanel()} aria-label="Back">
        <span aria-hidden="true">‹</span> Back
      </button>
      <span className={agent ? "agent-title" : "bix-label"}>{title}</span>
      {status ? <Status status={status} /> : <span />}
    </header>
  );
}

function ThreadPanel({ threadId }: { threadId: number }) {
  const { full } = useApp();
  const agent = agentOf(full?.threads.find((t) => t.id === threadId));
  return agent ? <AgentPanel threadId={threadId} {...agent} /> : <UserThreadPanel threadId={threadId} />;
}

/** An agent's thread is read-only: its brief, then its reply as it arrives. */
function AgentPanel({ threadId, title, state }: { threadId: number; title: string; state: AgentState }) {
  const { full, live } = useApp();
  const reply = full ? laneMessages(full, threadId).at(-1) : undefined;
  const status = reply ? live.status[reply.id] ?? "" : "";
  const scrollRef = useStickToBottom(`${reply?.content.length ?? 0}:${reply?.status}:${status}`);
  return (
    <>
      <PanelHead title={title} status={state} agent />
      <div className="panel-scroll" ref={scrollRef}>
        <Messages lane={threadId} />
      </div>
    </>
  );
}

function UserThreadPanel({ threadId }: { threadId: number }) {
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

/** What one reply asked. The model marks the answers it sees; the user has the last word. */
function QuestionsPanel({ anchorId }: { anchorId: number }) {
  const { full, actions } = useApp();
  const items = full?.question_items.filter((q) => q.anchor_id === anchorId) ?? [];
  return (
    <>
      <PanelHead title="Questions" />
      <div className="panel-scroll">
        <p className="hint" role="status">{questionCount(items).words}</p>
        <ul className="questions">
          {items.map((q) => {
            const open = q.state === "open";
            return (
              <li key={q.id}>
                <Shape status={open ? "open" : "done"} />
                <div>
                  <p id={`q${q.id}`}>{shortQuote(q.text, 600)}</p>
                  <span className="side-sub">{open ? "open" : `answered, marked by ${q.answered_by === "user" ? "you" : "ai.Bix"}`}</span>
                </div>
                <button className="linkish" aria-describedby={`q${q.id}`} onClick={() => void actions.setQuestion(q.id, open ? "answered" : "open")}>
                  {open ? "Mark answered" : "Reopen"}
                </button>
              </li>
            );
          })}
        </ul>
      </div>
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
