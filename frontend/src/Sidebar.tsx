// Left sidebar, two levels that slide: L1 the conversation list, L2 what's in
// the current conversation (threads, questions, notes, bookmarks).

import type { ReactNode } from "react";
import type { Anchor, Conversation, Thread } from "./api";
import { Shape, Status } from "./Status";
import { agentOf, needsDot, questionCount, short, shortQuote, useApp } from "./state";

interface Props {
  level: 1 | 2;
  setLevel: (l: 1 | 2) => void;
  conversations: Conversation[];
  currentId: number | null;
  onSelect: (id: number) => void;
  onNew: () => void;
}

export function Sidebar({ level, setLevel, conversations, currentId, onSelect, onNew }: Props) {
  const { full } = useApp();
  return (
    <div className="slider" data-level={level}>
      <div className="level l1">
        <div className="side-head">
          <span className="bix-label">Chats</span>
          <button className="ghost" onClick={onNew}>New chat</button>
        </div>
        <nav className="side-scroll" aria-label="Conversations">
          {conversations.length === 0 ? <p className="hint">No chats yet.</p> : null}
          {conversations.map((c) => (
            <button key={c.id} className={`side-item${c.id === currentId ? " current" : ""}`} onClick={() => onSelect(c.id)}>
              <span className="side-title">{c.title || "Untitled"}</span>
              <span className="side-sub mono">{c.model}</span>
            </button>
          ))}
        </nav>
      </div>
      <div className="level l2">
        <div className="side-head">
          <button className="ghost back" onClick={() => setLevel(1)}><span aria-hidden="true">‹</span> Chats</button>
        </div>
        <div className="side-scroll">
          {full ? <InThisChat /> : <p className="hint">Pick or start a chat.</p>}
        </div>
      </div>
    </div>
  );
}

function InThisChat() {
  const { full, actions } = useApp();
  if (!full) return null;
  const active = full.anchors.filter((a) => a.active);
  const byId = new Map(full.anchors.map((a) => [a.id, a]));
  const notes = active.filter((a) => a.kind === "note");
  const lists = active.filter((a) => a.kind === "questions");
  const bookmarks = active.filter((a) => a.kind === "bookmark");

  const threadRows = (parent: number | null, depth: number): ReactNode[] =>
    full.threads
      .filter((t) => t.parent_thread_id === parent)
      .flatMap((t) => [<ThreadRow key={t.id} t={t} anchor={byId.get(t.anchor_id)} depth={depth} />, ...threadRows(t.id, depth + 1)]);
  const threads = threadRows(null, 0);

  const title = full.conversation.title || "Untitled";
  return (
    <>
      <p className="side-convo">{title}{needsDot(title) && <i className="bix-dot">.</i>}</p>
      <section>
        <h3 className="bix-label">Threads</h3>
        {threads.length ? threads : <p className="hint">Select text in a reply to start one.</p>}
      </section>
      <section>
        <h3 className="bix-label">Questions</h3>
        {lists.length ? lists.map((a) => <QuestionsRow key={a.id} a={a} />) : <p className="hint">None yet.</p>}
      </section>
      <section>
        <h3 className="bix-label">Notes</h3>
        {notes.length ? notes.map((a) => (
          <button key={a.id} className="side-item" onClick={() => actions.openAnchor(a.id, { scroll: true })}>
            <span className="side-title">{short(a.body || "(empty note)", 60)}</span>
            <span className="side-sub">“{shortQuote(a.quote, 60)}”</span>
          </button>
        )) : <p className="hint">None yet.</p>}
      </section>
      <section>
        <h3 className="bix-label">Bookmarks</h3>
        {bookmarks.length ? bookmarks.map((a) => <BookmarkRow key={a.id} a={a} />) : <p className="hint">None yet.</p>}
      </section>
    </>
  );
}

function ThreadRow({ t, anchor, depth }: { t: Thread; anchor: Anchor | undefined; depth: number }) {
  const { actions } = useApp();
  const agent = agentOf(t);
  return (
    <button className="side-item" style={{ paddingLeft: `${12 + depth * 14}px` }} onClick={() => anchor && actions.openAnchor(anchor.id, { scroll: true })}>
      <span className="side-title">{agent ? agent.title : `“${shortQuote(anchor?.quote ?? "", 60)}”`}</span>
      <span className="side-sub"><Status status={agent?.state ?? t.status} />{t.summary && !agent ? ` · ${short(t.summary, 50)}` : ""}</span>
    </button>
  );
}

/** Titled with the first question still open, so the row says what's waiting. */
function QuestionsRow({ a }: { a: Anchor }) {
  const { full, actions } = useApp();
  const items = full?.question_items.filter((q) => q.anchor_id === a.id) ?? [];
  const { open, words } = questionCount(items);
  const title = items.find((q) => q.state === "open") ?? items[0];
  return (
    <button className="side-item" onClick={() => actions.openAnchor(a.id, { scroll: true })}>
      <span className="side-title">{shortQuote(title?.text ?? "", 70)}</span>
      <span className="side-sub"><span className="status"><Shape status={open ? "open" : "done"} /> {words}</span></span>
    </button>
  );
}

function BookmarkRow({ a }: { a: Anchor }) {
  const { actions } = useApp();
  return (
    <div className="side-row">
      <button className="side-item" onClick={() => actions.openAnchor(a.id, { scroll: true })}>
        <span className="side-title">“{shortQuote(a.quote, 70)}”</span>
      </button>
      <button className="linkish remove" aria-label="Remove bookmark" onClick={() => void actions.deleteAnchor(a.id)}>Remove</button>
    </div>
  );
}
