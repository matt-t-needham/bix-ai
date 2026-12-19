// One lane (the main thread or a thread): its messages, fold markers for
// done child threads, and a composer.

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { Message } from "./api";
import { docFor } from "./anchors/dom";
import { Markdown } from "./Markdown";
import { Shape } from "./Status";
import { agentOf, laneKey, laneMessages, marksFor, questionCount, short, useApp, type Lane } from "./state";

export function Messages({ lane }: { lane: Lane }) {
  const { full } = useApp();
  if (!full) return null;
  const msgs = laneMessages(full, lane);
  // An agent's title line in the reply already does a fold row's job.
  const folds = full.threads.filter((t) => t.parent_thread_id === lane && t.status === "done" && !agentOf(t));
  return (
    <div className="messages">
      {msgs.map((m) => (
        <div key={m.id}>
          {m.role === "user" && lane !== null && agentOf(full.threads.find((t) => t.id === lane))
            ? <Brief text={m.content} /> : <MessageView message={m} />}
          {folds.filter((t) => t.folded_after_message_id === m.id).map((t) => <Fold key={t.id} threadId={t.id} />)}
        </div>
      ))}
    </div>
  );
}

function Fold({ threadId }: { threadId: number }) {
  const { full, actions } = useApp();
  const t = full?.threads.find((x) => x.id === threadId);
  if (!t) return null;
  return (
    <button className="fold" onClick={() => actions.openThread(threadId)}>
      <Shape status="done" />
      <span className="fold-label">Thread folded here:</span> {short(t.summary ?? "", 160)}
    </button>
  );
}

const LONG_BRIEF = 280;

/** What ai.Bix asked an agent to do. Not the user's words, so it doesn't look like them. */
function Brief({ text }: { text: string }) {
  const long = text.length > LONG_BRIEF || text.split("\n").length > 5;
  const [open, setOpen] = useState(!long);
  return (
    <section className="brief" aria-label="Brief from ai.Bix">
      <span className="bix-label">Brief from ai.Bix</span>
      <p className={open ? undefined : "clamped"}>{text}</p>
      {long ? (
        <button className="linkish" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Show less" : "Show all"}</button>
      ) : null}
    </section>
  );
}

/** Opens the list of what a reply asked. It also stands for the list's anchor, which spans
 * everything from the first question to the last: too much text to underline. */
function QuestionsButton({ messageId }: { messageId: number }) {
  const { full, actions, flash } = useApp();
  const anchor = full?.anchors.find((a) => a.kind === "questions" && a.message_id === messageId);
  if (!full || !anchor) return null;
  const { open, words } = questionCount(full.question_items.filter((q) => q.anchor_id === anchor.id));
  return (
    <button
      className={`linkish status${flash === anchor.id ? " flash" : ""}`}
      data-anchors={anchor.id}
      onClick={(e) => actions.openAnchor(anchor.id, { focus: e.detail === 0 })}
    >
      <Shape status={open ? "open" : "done"} /> Questions: {words}
    </button>
  );
}

function MessageView({ message: m }: { message: Message }) {
  const { full, busy, live, actions, flash } = useApp();
  const [editing, setEditing] = useState(false);
  if (!full) return null;
  const doc = docFor(m.role, m.content, m.status === "complete");
  const marks = marksFor(full, m.id).map((k) => (k.id === flash ? { ...k, className: `${k.className} flash` } : k));
  const lane = m.thread_id;
  const laneBusy = busy.has(laneKey(lane));
  const thread = lane === null ? null : full.threads.find((t) => t.id === lane);
  const readOnly = thread?.status === "done";
  const thinking = live.thinking[m.id];

  const stopped = agentOf(thread)?.state === "stopped";

  const onMark = (ids: number[], opts?: { keyboard: boolean }) => {
    if (!opts?.keyboard && window.getSelection()?.isCollapsed === false) return; // selecting, not clicking
    const anchors = ids.map((id) => full.anchors.find((a) => a.id === id)).filter((a) => a !== undefined);
    const pick = anchors.find((a) => a.kind === "thread") ?? anchors.find((a) => a.kind === "note") ?? anchors[0];
    if (pick) actions.openAnchor(pick.id, { focus: opts?.keyboard });
  };

  return (
    <article className={`msg msg-${m.role}`}>
      {thinking ? (
        <details className="thinking">
          <summary>Thinking</summary>
          <div className="thinking-body">{thinking}</div>
        </details>
      ) : null}
      {editing ? (
        <EditBox
          initial={m.content}
          onCancel={() => setEditing(false)}
          onSave={(text) => {
            setEditing(false);
            void actions.edit(m, text);
          }}
        />
      ) : (
        <div
          className={`body${m.role === "user" ? " plain" : " md"}`}
          data-msg={m.id}
          data-anchorable={m.status === "complete" ? "1" : "0"}
        >
          {m.content ? <Markdown doc={doc} marks={marks} onMark={onMark} /> : m.status === "streaming" ? <span className="waiting">…</span> : null}
        </div>
      )}
      <footer className="meta">
        {m.status === "streaming" && live.status[m.id] ? <span className="mono">{live.status[m.id]}</span> : null}
        {m.status === "error" ? (
          <span className="err" role="alert">
            <Shape status={stopped ? "stopped" : "failed"} /> {m.error ?? "Failed"}
          </span>
        ) : null}
        {m.role === "assistant" && m.model ? (
          <span className="mono">
            {m.model}
            {m.usage ? ` · ${m.usage.estimated ? "~" : ""}${m.usage.output_tokens} tok` : ""}
          </span>
        ) : null}
        <QuestionsButton messageId={m.id} />
        {m.version_count > 1 ? (
          <span className="versions">
            <button aria-label="Previous version" disabled={m.version <= 1 || laneBusy || readOnly} onClick={() => void actions.switchVersion(m, -1)}>‹</button>
            <span className="mono">{m.version}/{m.version_count}</span>
            <button aria-label="Next version" disabled={m.version >= m.version_count || laneBusy || readOnly} onClick={() => void actions.switchVersion(m, 1)}>›</button>
          </span>
        ) : null}
        {m.role === "user" && !editing && !readOnly ? (
          <button className="linkish" disabled={laneBusy} onClick={() => setEditing(true)}>Edit</button>
        ) : null}
      </footer>
    </article>
  );
}

function EditBox({ initial, onSave, onCancel }: { initial: string; onSave: (s: string) => void; onCancel: () => void }) {
  const [text, setText] = useState(initial);
  return (
    <div className="editbox">
      <AutoText value={text} onChange={setText} autoFocus onSubmit={() => text.trim() && onSave(text)} />
      <div className="row">
        <button className="bix-button" disabled={!text.trim() || text === initial} onClick={() => onSave(text)}>Save and resend</button>
        <button className="ghost" onClick={onCancel}>Cancel</button>
      </div>
    </div>
  );
}

const finePointer = () => window.matchMedia("(pointer: fine)").matches;

function AutoText(props: { value: string; onChange: (s: string) => void; onSubmit: () => void; placeholder?: string; autoFocus?: boolean; disabled?: boolean }) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [props.value]);
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter sends with a keyboard and mouse; on touch, Enter is a newline.
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && finePointer()) {
      e.preventDefault();
      props.onSubmit();
    }
  };
  return (
    <textarea
      ref={ref}
      rows={1}
      value={props.value}
      placeholder={props.placeholder}
      autoFocus={props.autoFocus}
      disabled={props.disabled}
      onChange={(e) => props.onChange(e.target.value)}
      onKeyDown={onKey}
    />
  );
}

export function Composer({ lane, placeholder }: { lane: Lane; placeholder: string }) {
  const { full, busy, actions } = useApp();
  const initial = full?.drafts.find((d) => d.thread_id === lane)?.body ?? "";
  const [text, setText] = useState(initial);
  const busyHere = busy.has(laneKey(lane));
  const send = () => {
    if (!text.trim() || busyHere) return;
    const body = text;
    setText("");
    void actions.send(lane, body);
  };
  return (
    <div className="composer">
      <AutoText
        value={text}
        placeholder={placeholder}
        onChange={(v) => {
          setText(v);
          actions.saveDraft(lane, v);
        }}
        onSubmit={send}
      />
      {busyHere ? (
        <button className="ghost" onClick={() => actions.stop(lane)}>Stop</button>
      ) : (
        <button className="bix-button" disabled={!text.trim()} onClick={send}>Send</button>
      )}
    </div>
  );
}
