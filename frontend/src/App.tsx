// ai.Bix: a chat that works like a commented document. App owns the state
// (the open conversation, streaming turns, the panel stack, the selection
// menu) and hands it down through Ctx (state.ts).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, messageOf, streamTurn,
  type AnchorKind, type Choice, type Conversation, type ConversationFull, type ModelsCatalogue, type Mode,
} from "./api";
import { docFor, pickSelection } from "./anchors/dom";
import type { Doc } from "./anchors/sourcemap";
import { Composer, Messages } from "./Lane";
import { PanelStack } from "./Panels";
import { samePassage, SelectionMenu, type MenuState } from "./SelectionMenu";
import { SettingsPanel } from "./SettingsPanel";
import { Sidebar } from "./Sidebar";
import {
  Ctx, laneKey, laneOfMessage, needsDot, threadChain, threadOfAnchor, useStickToBottom,
  type Actions, type AppState, type Lane, type Live, type Panel,
} from "./state";
import { foldTurn, NEW_TURN, withTurn, type Turn } from "./turn";

const WIDE = "(min-width: 900px)";
/** How often to ask again about a reply that is running but isn't streaming to this page. */
const CATCH_UP_MS = 1500;
const MODES: Mode[] = ["local", "pro", "api", "openrouter"];

function convFromPath(): number | null {
  const m = /^\/c\/(\d+)/.exec(window.location.pathname);
  return m ? Number(m[1]) : null;
}

const isAbort = (e: unknown) => e instanceof DOMException && e.name === "AbortError";

export function App() {
  const [models, setModels] = useState<ModelsCatalogue | null>(null);
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [convId, setConvId] = useState<number | null>(convFromPath);
  const [full, setFull] = useState<ConversationFull | null>(null);
  const [draft, setDraft] = useState<Choice | null>(null);
  const [stack, setStack] = useState<Panel[]>([]);
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [live, setLive] = useState<Live>({ thinking: {}, status: {} });
  const [flash, setFlash] = useState<number | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [level, setLevel] = useState<1 | 2>(convFromPath() === null ? 1 : 2);
  const [menu, setMenu] = useState<MenuState | null>(null);
  const [settings, setSettings] = useState(false);
  const [pendingOpen, setPendingOpen] = useState<number | null>(null);

  const fullRef = useRef(full);
  fullRef.current = full;
  const convIdRef = useRef(convId);
  convIdRef.current = convId;
  /** The replies streaming to this page, each in its conversation. */
  const turns = useRef(new Map<symbol, { conv: number; turn: Turn }>());
  const reloads = useRef({ asked: 0, shown: 0 });
  const menuRef = useRef(menu);
  menuRef.current = menu;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const settingsButton = useRef<HTMLButtonElement>(null);
  const controllers = useRef(new Map<string, AbortController>());
  const draftTimers = useRef(new Map<string, number>());

  const fail = useCallback((message: string) => setToast(message), []);

  const refreshList = useCallback(async () => {
    try {
      setConvs((await api.conversations()).conversations);
    } catch (e) {
      fail(`Couldn't load chats: ${messageOf(e)}`);
    }
  }, [fail]);

  const load = useCallback(async (id: number) => {
    const n = ++reloads.current.asked;
    // The server's copy can be older than what has streamed here, so every reply that was
    // streaming at any point during the request stays on top of it.
    const streaming = new Map(turns.current);
    try {
      const f = await api.conversation(id);
      if (convIdRef.current !== id || n < reloads.current.shown) return;
      reloads.current.shown = n;
      for (const [key, t] of turns.current) streaming.set(key, t);
      setFull([...streaming.values()].filter((t) => t.conv === id).reduce((full, t) => withTurn(full, t.turn), f));
    } catch (e) {
      fail(`Couldn't load the chat: ${messageOf(e)}`);
    }
  }, [fail]);

  const reload = useCallback(async (id: number) => {
    await load(id);
    void refreshList();
  }, [load, refreshList]);

  // A reply still running on the server that isn't streaming here (the page was reloaded, Stop
  // was pressed a moment ago, another device sent it): ask again until it has ended.
  // An interval, so that a request that fails (and leaves `full` as it was) is tried again.
  useEffect(() => {
    if (!full) return;
    const here = new Set([...turns.current.values()].flatMap((t) => t.turn.messages.map((m) => m.id)));
    if (!full.messages.some((m) => m.status === "streaming" && !here.has(m.id))) return;
    const timer = window.setInterval(() => void load(full.conversation.id), CATCH_UP_MS);
    return () => window.clearInterval(timer);
  }, [full, load]);

  // ── Boot and conversation switching ──────────────────────────────────────
  useEffect(() => {
    api.models().then(setModels, (e: unknown) => fail(`Couldn't load models: ${messageOf(e)}`));
    void refreshList();
  }, [fail, refreshList]);

  useEffect(() => {
    window.history.replaceState(null, "", convId === null ? "/" : `/c/${convId}`);
    setDraft(null);
    setStack([]);
    setMenu(null);
    if (convId === null) {
      setFull(null);
      return;
    }
    if (fullRef.current?.conversation.id !== convId) setFull(null);
    void reload(convId);
  }, [convId, reload]);

  // The picker shows the open conversation's saved model; a new chat shows the
  // pick made on it (draft) or the catalogue default; a chat still loading
  // shows nothing. Derived rather than synced, so no earlier choice can leak.
  const openConv = full !== null && full.conversation.id === convId ? full.conversation : null;
  const choice: Choice | null = convId === null
    ? draft ?? models?.default ?? null
    : openConv && { mode: openConv.mode, model: openConv.model };

  // ── Streaming turns ──────────────────────────────────────────────────────
  const runTurn = useCallback(async (path: string, body: object, lane: Lane, conv: number) => {
    const key = laneKey(lane);
    const ctrl = new AbortController();
    controllers.current.set(key, ctrl);
    setBusy((b) => new Set(b).add(key));
    const id = Symbol(key);
    let turn = NEW_TURN;
    try {
      for await (const ev of streamTurn(path, body, ctrl.signal)) {
        const next = foldTurn(turn, ev);
        if (next.live !== turn.live) {
          setLive((l) => ({
            thinking: { ...l.thinking, ...next.live.thinking },
            status: { ...l.status, ...next.live.status },
          }));
        }
        turn = next;
        turns.current.set(id, { conv, turn });
        setFull((cur) => (cur?.conversation.id === conv ? withTurn(cur, next) : cur));
      }
    } catch (e) {
      if (!isAbort(e)) fail(messageOf(e));
    } finally {
      turns.current.delete(id);
      controllers.current.delete(key);
      setBusy((b) => {
        const n = new Set(b);
        n.delete(key);
        return n;
      });
      await reload(conv);
    }
  }, [fail, reload]);

  // ── Opening anchors and panels ───────────────────────────────────────────
  const openAnchorNow = useCallback((f: ConversationFull, anchorId: number, { scroll = false, focus = false } = {}) => {
    const anchor = f.anchors.find((a) => a.id === anchorId);
    if (!anchor) return;
    const lane = laneOfMessage(f, anchor.message_id);
    const base: Panel[] = lane === null || lane === undefined
      ? [] : threadChain(f, lane).map((t) => ({ kind: "thread", threadId: t.id }));
    if (anchor.kind === "thread") {
      const t = threadOfAnchor(f, anchorId);
      setStack(t ? [...base, { kind: "thread", threadId: t.id }] : base);
    } else if (anchor.kind === "note") {
      setStack([...base, { kind: "note", anchorId }]);
    } else {
      setStack(base);
    }
    if (!window.matchMedia(WIDE).matches) setDrawer(false);
    if (focus) window.setTimeout(() => document.querySelector<HTMLElement>(".panel.is-top .bix-back")?.focus(), 60);
    if (scroll || anchor.kind === "bookmark") {
      // After the panels render: bring the passage into view and flash it.
      window.setTimeout(() => {
        const el = document.querySelector(`mark[data-anchors~="${anchorId}"]`);
        el?.scrollIntoView({ block: "center", behavior: "smooth" });
        setFlash(anchorId);
        window.setTimeout(() => setFlash((cur) => (cur === anchorId ? null : cur)), 1800);
      }, 60);
    }
  }, []);

  useEffect(() => {
    if (pendingOpen !== null && full?.anchors.some((a) => a.id === pendingOpen)) {
      openAnchorNow(full, pendingOpen);
      setPendingOpen(null);
    }
  }, [full, pendingOpen, openAnchorNow]);

  const ensureConversation = useCallback(async (): Promise<number | null> => {
    if (convId !== null) return convId;
    try {
      const c = await api.createConversation(choice ?? {});
      setFull({ conversation: c, messages: [], anchors: [], threads: [], drafts: [] });
      setConvId(c.id);
      setLevel(2);
      return c.id;
    } catch (e) {
      fail(`Couldn't start a chat: ${messageOf(e)}`);
      return null;
    }
  }, [convId, choice, fail]);

  const actions: Actions = useMemo(() => ({
    async send(lane, content) {
      // Sending clears the lane's draft on the server; a save still pending
      // from the last keystroke would put it back.
      window.clearTimeout(draftTimers.current.get(laneKey(lane)));
      const id = lane === null ? await ensureConversation() : convId;
      if (id === null) return;
      const path = lane === null ? `/api/conversations/${id}/messages` : `/api/threads/${lane}/messages`;
      await runTurn(path, { content }, lane, id);
    },
    stop(lane) {
      controllers.current.get(laneKey(lane))?.abort();
    },
    async edit(message, content) {
      if (convId === null) return;
      await runTurn(`/api/messages/${message.id}/edit`, { content }, message.thread_id, convId);
    },
    async switchVersion(message, delta) {
      if (convId === null) return;
      try {
        const { versions } = await api.versions(message.id);
        const target = versions.find((v) => v.version === message.version + delta);
        if (!target) return;
        await api.activate(target.id);
      } catch (e) {
        fail(`Couldn't switch version: ${messageOf(e)}`);
      }
      await reload(convId);
    },
    openAnchor(anchorId, opts) {
      if (fullRef.current) openAnchorNow(fullRef.current, anchorId, opts);
    },
    openThread(threadId) {
      const f = fullRef.current;
      if (f) setStack(threadChain(f, threadId).map((t) => ({ kind: "thread", threadId: t.id })));
    },
    closePanel() {
      setStack((s) => s.slice(0, -1));
    },
    popTo(n) {
      setStack((s) => s.slice(0, n));
    },
    async markDone(threadId) {
      if (convId === null) return;
      try {
        await api.threadDone(threadId);
      } catch (e) {
        fail(`Couldn't mark the thread done: ${messageOf(e)}`);
      }
      await reload(convId);
    },
    saveDraft(lane, body) {
      if (convId === null) return;
      const key = laneKey(lane);
      window.clearTimeout(draftTimers.current.get(key));
      draftTimers.current.set(key, window.setTimeout(() => {
        api.draft(convId, lane, body).catch((e: unknown) => fail(`Draft not saved: ${messageOf(e)}`));
      }, 600));
    },
    noteSaved(anchor) {
      setFull((cur) => cur && { ...cur, anchors: cur.anchors.map((a) => (a.id === anchor.id ? anchor : a)) });
    },
    async deleteAnchor(anchorId) {
      if (convId === null) return;
      try {
        await api.deleteAnchor(anchorId);
        setStack((s) => s.filter((p) => !(p.kind === "note" && p.anchorId === anchorId)));
      } catch (e) {
        fail(`Couldn't delete: ${messageOf(e)}`);
      }
      await reload(convId);
    },
    fail,
  }), [convId, ensureConversation, runTurn, reload, openAnchorNow, fail]);

  // ── Selection → anchor menu ──────────────────────────────────────────────
  const lookup = useCallback((messageId: number): Doc | null => {
    const m = fullRef.current?.messages.find((x) => x.id === messageId);
    return m && m.status === "complete" ? docFor(m.role, m.content, true) : null;
  }, []);

  useEffect(() => {
    let t: number | undefined;
    let dragging = false; // a mouse selection still being made
    let inMenu = false; // the last press was on the menu, which can clear the selection
    const check = () => {
      if (dragging) return;
      const picked = pickSelection(lookup);
      if (!picked && inMenu) return;
      // The same passage again: leave the menu where it is (a right-click put it at the pointer).
      setMenu((cur) => (picked && cur && samePassage(cur.picked, picked) ? cur : picked && { picked }));
    };
    // Dragging a selection handle on a phone changes the selection many times.
    const onChange = () => {
      window.clearTimeout(t);
      t = window.setTimeout(check, 150);
    };
    const onContext = (e: MouseEvent) => {
      const picked = pickSelection(lookup);
      if (!picked) return;
      e.preventDefault();
      setMenu({ picked, at: { x: e.clientX, y: e.clientY } });
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (settingsRef.current) setSettings(false);
      else if (menuRef.current) setMenu(null);
      else setStack((s) => s.slice(0, -1));
    };
    const onDown = (e: PointerEvent) => {
      inMenu = e.target instanceof Element && e.target.closest(".menu") !== null;
      dragging = e.pointerType === "mouse" && e.button === 0 && !inMenu;
      if (!inMenu) setMenu(null);
    };
    const onUp = () => {
      if (!dragging) return;
      dragging = false;
      onChange();
    };
    document.addEventListener("selectionchange", onChange);
    document.addEventListener("contextmenu", onContext);
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("pointerup", onUp);
    document.addEventListener("pointercancel", onUp);
    return () => {
      window.clearTimeout(t);
      document.removeEventListener("selectionchange", onChange);
      document.removeEventListener("contextmenu", onContext);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("pointerup", onUp);
      document.removeEventListener("pointercancel", onUp);
    };
  }, [lookup]);

  const createAnchor = async (kind: AnchorKind) => {
    const m = menu;
    setMenu(null);
    if (!m || convId === null) return;
    const { messageId, start, end, quote } = m.picked;
    try {
      const made = await api.createAnchor(convId, { message_id: messageId, kind, start, end, quote });
      window.getSelection()?.removeAllRanges();
      await reload(convId);
      setPendingOpen(made.anchor.id);
    } catch (e) {
      fail(`Couldn't add the ${kind}: ${messageOf(e)}`);
    }
  };

  // ── Header bits ──────────────────────────────────────────────────────────
  const changeModel = async (value: string) => {
    const [raw, ...rest] = value.split("|");
    const mode = MODES.find((m) => m === raw);
    if (!mode) return;
    const next: Choice = { mode, model: rest.join("|") };
    if (convId === null) {
      setDraft(next);
      return;
    }
    const id = convId;
    const onConv = (f: (c: Conversation) => Conversation) =>
      setFull((cur) => (cur && cur.conversation.id === id ? { ...cur, conversation: f(cur.conversation) } : cur));
    onConv((c) => ({ ...c, ...next }));
    try {
      const c = await api.patchConversation(id, next);
      onConv(() => c);
    } catch (e) {
      fail(`Couldn't switch model: ${messageOf(e)}`);
      await reload(id); // put the picker back to the saved model
    }
  };

  const toggleSidebar = () => {
    if (window.matchMedia(WIDE).matches) setCollapsed((c) => !c);
    else setDrawer((d) => !d);
  };

  const mainMessages = full?.messages.filter((m) => m.thread_id === null) ?? [];
  const lastMain = mainMessages[mainMessages.length - 1];
  const scrollRef = useStickToBottom(`${convId}:${mainMessages.length}:${lastMain?.content.length ?? 0}`);

  const state: AppState = { full, busy, live, flash, choice, actions };
  const title = full ? full.conversation.title || "New chat" : convId === null ? "New chat" : "";

  return (
    <Ctx.Provider value={state}>
      <div className="app" data-collapsed={collapsed ? "1" : "0"} data-drawer={drawer ? "1" : "0"} data-panels={stack.length ? "1" : "0"}>
        <header className="bix-head top" inert={settings}>
          <nav className="bix-site" aria-label="Breadcrumb">
            <a href="https://bix.computer/">bix.computer</a><span className="sep">/</span>
            {convId === null ? <span aria-current="page">ai</span> : (
              <>
                <a href="/" onClick={(e) => {
                  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
                  e.preventDefault();
                  setConvId(null);
                }}>ai</a>
                <span className="sep">/</span>
                <span aria-current="page">{title || "…"}</span>
              </>
            )}
          </nav>
          <div className="bix-actions">
            <button className="bix-button ghost small" onClick={toggleSidebar} aria-expanded={!collapsed}>Chats</button>
            <ModelPicker models={models} choice={choice} onChange={(v) => void changeModel(v)} />
            <button className="bix-button ghost small" ref={settingsButton} aria-haspopup="dialog" onClick={() => setSettings(true)}>Settings</button>
          </div>
        </header>
        <aside className="sidebar" aria-label="Sidebar" inert={settings}>
          <Sidebar
            level={level}
            setLevel={setLevel}
            conversations={convs}
            currentId={convId}
            onSelect={(id) => {
              setConvId(id);
              setLevel(2);
            }}
            onNew={() => {
              setConvId(null);
              setDrawer(false);
            }}
          />
        </aside>
        {drawer ? <div className="scrim" onClick={() => setDrawer(false)} /> : null}
        <main className="main" inert={settings}>
          <div className="scroll" ref={scrollRef}>
            <div className="column">
              <h1 className="bix-title bix-h1 conv-title">{title}{needsDot(title) && <i className="bix-dot">.</i>}</h1>
              {full ? <Messages lane={null} /> : null}
              {full && mainMessages.length === 0 ? <p className="hint">Ask anything. Select text in a reply to thread, note or bookmark it.</p> : null}
            </div>
          </div>
          <div className="column foot">
            <Composer key={`${full?.conversation.id ?? "new"}:main`} lane={null} placeholder="Message ai.Bix" />
          </div>
        </main>
        <PanelStack stack={stack} inert={settings} />
        {settings ? <SettingsPanel opener={settingsButton} onClose={() => setSettings(false)} fail={fail} /> : null}
        {menu && !settings ? <SelectionMenu menu={menu} onPick={(k) => void createAnchor(k)} onClose={() => setMenu(null)} /> : null}
        {toast ? (
          <div className="toast" role="alert">
            <span className="bix-status" data-s="warn" aria-hidden="true" />
            <span>{toast}</span>
            <button className="bix-button ghost small" onClick={() => setToast(null)}>Dismiss</button>
          </div>
        ) : null}
      </div>
    </Ctx.Provider>
  );
}

function ModelPicker({ models, choice, onChange }: { models: ModelsCatalogue | null; choice: Choice | null; onChange: (v: string) => void }) {
  const groups: { label: string; mode: Mode; items: { id: string; name: string }[] }[] = [];
  if (models) {
    groups.push({ label: models.local.ok ? "Local" : "Local (Ollama unreachable)", mode: "local", items: models.local.models.map((m) => ({ id: m.name, name: m.name })) });
    groups.push({ label: "Claude Pro", mode: "pro", items: models.pro.models });
    if (models.api.configured) groups.push({ label: "Claude API", mode: "api", items: models.api.models });
    if (models.openrouter.configured) groups.push({ label: "OpenRouter", mode: "openrouter", items: models.openrouter.models });
  }
  const value = choice ? `${choice.mode}|${choice.model}` : "";
  const known = groups.some((g) => g.items.some((i) => `${g.mode}|${i.id}` === value));
  return (
    <select className="bix-input picker" aria-label="Model" value={value} disabled={!choice} onChange={(e) => onChange(e.target.value)}>
      {!known ? <option value={value}>{choice ? choice.model : "…"}</option> : null}
      {groups.map((g) => (
        <optgroup key={g.mode} label={g.label}>
          {g.items.map((i) => <option key={i.id} value={`${g.mode}|${i.id}`}>{i.name}</option>)}
        </optgroup>
      ))}
    </select>
  );
}
