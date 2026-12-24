// The settings panel: the agent cap, OpenRouter spend, live system readings
// and the build. A right-hand panel, full-screen on a phone. Modal, so a
// thread, draft or streaming reply underneath is untouched when it closes.

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { api, messageOf, type SystemReading } from "./api";

const POLL_MS = 3000;
const AGENT_CHOICES = Array.from({ length: 10 }, (_, i) => i + 1);

type Load<T> = { state: "loading" } | { state: "ok"; value: T } | { state: "error"; message: string };

function useLoad<T>(load: () => Promise<T>): Load<T> {
  const [result, setResult] = useState<Load<T>>({ state: "loading" });
  useEffect(() => {
    let live = true;
    load().then(
      (value) => live && setResult({ state: "ok", value }),
      (e: unknown) => live && setResult({ state: "error", message: messageOf(e) }),
    );
    return () => {
      live = false;
    };
  }, [load]);
  return result;
}

/** Live readings while mounted and the page is visible. */
function useSystem(): Load<SystemReading> {
  const [result, setResult] = useState<Load<SystemReading>>({ state: "loading" });
  useEffect(() => {
    let run = 0; // bumped to drop the poll in flight
    let timer: number | undefined;
    const poll = async (mine: number) => {
      let next: Load<SystemReading>;
      try {
        next = { state: "ok", value: await api.system() };
      } catch (e) {
        next = { state: "error", message: messageOf(e) };
      }
      if (mine !== run) return;
      setResult(next);
      timer = window.setTimeout(() => void poll(mine), POLL_MS);
    };
    const restart = () => {
      run += 1;
      window.clearTimeout(timer);
      if (!document.hidden) void poll(run);
    };
    restart();
    document.addEventListener("visibilitychange", restart);
    return () => {
      run += 1;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", restart);
    };
  }, []);
  return result;
}

interface Props {
  /** Gets the focus back on close. */
  opener: RefObject<HTMLElement | null>;
  onClose: () => void;
  fail: (message: string) => void;
}

export function SettingsPanel({ opener, onClose, fail }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    closeRef.current?.focus();
    return () => opener.current?.focus();
  }, [opener]);
  const models = useLoad(api.models);
  const system = useSystem();
  const version = useLoad(api.version);
  return (
    <>
      <div className="settings-scrim" onClick={onClose} />
      <div className="panel settings" role="dialog" aria-modal="true" aria-label="Settings">
        <header className="panel-head bix-sheet-head">
          <h2 className="bix-label">Settings</h2>
          <button className="bix-button ghost small" ref={closeRef} onClick={onClose}>Close</button>
        </header>
        <div className="panel-scroll">
          <AgentCap fail={fail} />
          <section>
            <h3 className="bix-label">OpenRouter</h3>
            <Row label="Spent today">
              <Loaded from={models}>{({ openrouter: { configured, spend } }) => (configured ? spendText(spend) : "Not set up")}</Loaded>
            </Row>
          </section>
          <section>
            <h3 className="bix-label">System</h3>
            <Row label="CPU">
              <Loaded from={system}>{(s) => (s.cpu_percent === null ? <Problem>Unknown</Problem> : `${Math.round(s.cpu_percent)}%`)}</Loaded>
            </Row>
            <Row label="RAM">
              <Loaded from={system}>{(s) => (s.ram === null ? <Problem>Unknown</Problem> : `${gb(s.ram.used_bytes)} of ${gb(s.ram.total_bytes)} GB`)}</Loaded>
            </Row>
            <Row label="GPU memory"><Loaded from={system}>{(s) => <Gpu gpu={s.gpu} />}</Loaded></Row>
          </section>
          <section>
            <h3 className="bix-label">Build</h3>
            <Row label="Version">
              <Loaded from={version}>{(v) => (
                <>
                  <span className="mono">{v.git_sha === "unknown" ? "Unknown" : v.git_sha.slice(0, 7)}</span>
                  {v.built_at === "unknown" ? null : <small>{builtText(v.built_at)}</small>}
                </>
              )}</Loaded>
            </Row>
          </section>
        </div>
      </div>
    </>
  );
}

function AgentCap({ fail }: { fail: (message: string) => void }) {
  const loaded = useLoad(api.settings);
  const [saved, setSaved] = useState<number | null>(null);
  const [wanted, setWanted] = useState<number | null>(null); // a pick not saved yet
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const next = useRef<number | null>(null);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const pick = async (n: number) => {
    setWanted(n);
    setNote({ ok: true, text: "Saving…" });
    const saving = next.current !== null;
    next.current = n;
    if (saving) return; // the loop below sends it, so saves reach the server in order
    try {
      let sent: number;
      do {
        sent = next.current;
        setSaved((await api.saveSettings({ max_agents: sent })).max_agents);
      } while (next.current !== sent);
      setNote({ ok: true, text: "Saved" });
    } catch (e) {
      const text = `Not saved: ${messageOf(e)}`;
      if (mounted.current) setNote({ ok: false, text });
      else fail(`Agents at once: ${text}`);
    }
    next.current = null;
    setWanted(null);
  };

  return (
    <>
      <Row label={<label htmlFor="max-agents">Agents at once</label>}>
        <Loaded from={loaded}>{(s) => (
          <select id="max-agents" className="bix-input" value={wanted ?? saved ?? s.max_agents} onChange={(e) => void pick(Number(e.target.value))}>
            {AGENT_CHOICES.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        )}</Loaded>
      </Row>
      <span className="save" role="status">{note ? (note.ok ? note.text : <Problem>{note.text}</Problem>) : null}</span>
    </>
  );
}

function Row({ label, children }: { label: ReactNode; children: ReactNode }) {
  return (
    <div className="setting">
      {typeof label === "string" ? <span>{label}</span> : label}
      <div className="reading">{children}</div>
    </div>
  );
}

function Loaded<T>({ from, children }: { from: Load<T>; children: (value: T) => ReactNode }) {
  if (from.state === "loading") return "…";
  if (from.state === "error") return <Problem>Couldn’t load: {from.message}</Problem>;
  return children(from.value);
}

function Problem({ children }: { children: ReactNode }) {
  return <span className="problem"><span className="bix-status" data-s="warn" aria-hidden="true" />{children}</span>;
}

function Gpu({ gpu }: { gpu: SystemReading["gpu"] }) {
  if (!gpu.ok) return <Problem>Can’t reach Ollama</Problem>;
  if (!gpu.models.length) return "No model loaded";
  return gpu.models.map((m) => (
    <div key={m.name}>{gb(m.vram_bytes)} GB<small className="mono">{m.name}</small></div>
  ));
}

const gb = (bytes: number) => (bytes / 2 ** 30).toFixed(1);

function spendText({ today_usd, day_cap_usd }: { today_usd: number; day_cap_usd: number }): string {
  const spent = today_usd > 0 && today_usd < 0.01 ? "Under $0.01" : `$${today_usd.toFixed(2)}`;
  return day_cap_usd > 0 ? `${spent} of $${day_cap_usd.toFixed(2)}` : `${spent}, no daily cap`;
}

function builtText(iso: string): string {
  const t = new Date(iso);
  return Number.isNaN(t.getTime()) ? iso : t.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
