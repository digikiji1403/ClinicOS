import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  Activity, ArrowDownRight, ArrowRight, ArrowUpRight, Bell, CalendarDays,
  Check, CheckCircle2, ChevronDown, ChevronLeft, ChevronRight, CircleHelp,
  Clock3, Command, FileText, LayoutDashboard, Menu, MessageSquareText,
  MoreHorizontal, Plus, Search, Settings2, ShieldCheck, Sparkles, Stethoscope,
  Users, X, LoaderCircle, AlertCircle, Send, CalendarCheck, UserRound, Sun, Moon, Copy, History,
} from "lucide-react";

type Proposal = {
  intent: string; tool: string | null; arguments: Record<string, unknown>;
  requires_clarification: boolean; clarification_question?: string | null;
  requires_confirmation: boolean; reason?: string | null;
};
type Execution = { status: string; message?: string; result?: unknown; confirmation_token?: string; tool: string };
type HistoryEntry = { id: string; prompt: string; response: string; proposal?: Proposal; status: "generating" | "complete" | "stopped" | "error"; createdAt: number };

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
type Appointment = { id: number; patient: string; doctor: string; specialty: string; date: string; time: string; status: string };
type DashboardSummary = { appointments_today: number; patients_total: number; doctors_total: number; upcoming_appointments: number };
const nav = [
  { label: "Workspace", items: [{ name: "Overview", icon: LayoutDashboard }, { name: "Appointments", icon: CalendarDays }, { name: "Patients", icon: Users }, { name: "Care team", icon: Stethoscope }] },
  { label: "Manage", items: [{ name: "Reports", icon: FileText }, { name: "Activity log", icon: Activity }] },
];

function App() {
  const [active, setActive] = useState("Overview");
  const [query, setQuery] = useState("");
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [pending, setPending] = useState<Execution | null>(null);
  const [result, setResult] = useState<Execution | null>(null);
  const [busy, setBusy] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [streamText, setStreamText] = useState("");
  const generationController = useRef<AbortController | null>(null);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [warmingModel, setWarmingModel] = useState(false);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  const [mobileNav, setMobileNav] = useState(false);
  const [theme, setTheme] = useState<"light" | "dark">(() => { try { const saved = localStorage.getItem("clinicos-theme"); return saved === "dark" || saved === "light" ? saved : (window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light"); } catch { return "light"; } });
  const [history, setHistory] = useState<HistoryEntry[]>(() => { try { return JSON.parse(localStorage.getItem("clinicos-history") || "[]") as HistoryEntry[]; } catch { return []; } });
  const [retryKind, setRetryKind] = useState<"analyze" | "warmup" | null>(null);
  const historyIdRef = useRef<string | null>(null);
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [patients, setPatients] = useState<{ id: number; name: string }[]>([]);
  const [doctors, setDoctors] = useState<{ id: number; name: string; specialty: string }[]>([]);
  const [auditEvents, setAuditEvents] = useState<{ id: number; event_type: string; tool: string | null; status: string; created_at: number }[]>([]);
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [dataLoading, setDataLoading] = useState(true);
  const [dataError, setDataError] = useState("");
  const today = useMemo(() => new Intl.DateTimeFormat("en-US", { weekday: "long", month: "long", day: "numeric" }).format(new Date()), []);
  const todayISO = new Date().toLocaleDateString("en-CA");
  const todayAppointments = appointments.filter(a => a.date === todayISO && a.status === "scheduled");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("clinicos-theme", theme); } catch { /* storage can be disabled */ }
  }, [theme]);

  useEffect(() => {
    try { localStorage.setItem("clinicos-history", JSON.stringify(history.slice(0, 30))); } catch { /* storage can be disabled */ }
  }, [history]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const editing = target?.tagName === "TEXTAREA" || target?.tagName === "INPUT";
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        if (!busy && query.trim()) analyze();
      } else if (event.key === "Escape" && isGenerating) {
        event.preventDefault();
        stopGeneration();
      } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        document.getElementById("assistant-input")?.focus();
      } else if (!editing && (event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "c" && streamText) {
        event.preventDefault();
        void copyText(streamText);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, query, isGenerating, streamText]);

  async function copyText(value: string) {
    try { await navigator.clipboard.writeText(value); }
    catch { setError("Clipboard access is unavailable in this browser."); }
  }

  useEffect(() => {
    let active = true;
    async function loadDashboard() {
      setDataLoading(true);
      try {
        const [appointmentsResponse, summaryResponse, patientsResponse, doctorsResponse, auditResponse] = await Promise.all([
          fetch(`${API_URL}/appointments`),
          fetch(`${API_URL}/dashboard/summary`),
          fetch(`${API_URL}/patients`),
          fetch(`${API_URL}/doctors`),
          fetch(`${API_URL}/audit-events?limit=20`),
        ]);
        if (![appointmentsResponse, summaryResponse, patientsResponse, doctorsResponse, auditResponse].every(response => response.ok)) throw new Error("Workspace data is unavailable.");
        const [appointmentsPayload, summaryPayload, patientsPayload, doctorsPayload, auditPayload] = await Promise.all([
          appointmentsResponse.json(), summaryResponse.json(), patientsResponse.json(), doctorsResponse.json(), auditResponse.json(),
        ]);
        if (active) {
          setAppointments(appointmentsPayload.data || []);
          setSummary(summaryPayload);
          setPatients(patientsPayload.data || []);
          setDoctors(doctorsPayload.data || []);
          setAuditEvents(auditPayload.data || []);
          setDataError("");
        }
      } catch (error) {
        if (active) setDataError(error instanceof Error ? error.message : "Unable to load dashboard data.");
      } finally {
        if (active) setDataLoading(false);
      }
    }
    loadDashboard();
    checkApi();
    return () => { active = false; };
  }, []);


  async function refreshWorkspace() {
    setDataLoading(true);
    try {
      const responses = await Promise.all([
        fetch(`${API_URL}/appointments`), fetch(`${API_URL}/dashboard/summary`),
        fetch(`${API_URL}/patients`), fetch(`${API_URL}/doctors`),
        fetch(`${API_URL}/audit-events?limit=20`),
      ]);
      if (!responses.every(response => response.ok)) throw new Error("Workspace data is unavailable.");
      const [a, s, p, d, audit] = await Promise.all(responses.map(response => response.json()));
      setAppointments(a.data || []); setSummary(s); setPatients(p.data || []);
      setDoctors(d.data || []); setAuditEvents(audit.data || []); setDataError("");
    } catch (e) {
      setDataError(e instanceof Error ? e.message : "Unable to refresh workspace data.");
    } finally { setDataLoading(false); }
  }

  async function checkApi() {
    try {
      const response = await fetch(`${API_URL}/health`);
      const health = await response.json();
      setApiOnline(response.ok);
      setModelReady(Boolean(health.model_loaded));
    } catch { setApiOnline(false); setModelReady(false); }
  }

  async function warmupModel() {
    if (warmingModel || modelReady) return;
    setWarmingModel(true); setError(""); setRetryKind(null);
    try {
      const response = await fetch(`${API_URL}/agent/warmup`, { method: "POST" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not warm up the local model.");
      setModelReady(true); setApiOnline(true);
    } catch (e) { setError(e instanceof Error ? e.message : "Model warmup failed."); setRetryKind("warmup"); }
    finally { setWarmingModel(false); }
  }

  function stopGeneration() {
    generationController.current?.abort();
    setIsGenerating(false);
    if (historyIdRef.current) setHistory(items => items.map(item => item.id === historyIdRef.current ? { ...item, status: "stopped" } : item));
  }

  async function analyze() {
    if (!query.trim() || busy) return;
    const controller = new AbortController();
    generationController.current = controller;
    setBusy(true); setIsGenerating(true); setStreamText("");
    setError(""); setRetryKind(null); setResult(null); setPending(null); setProposal(null);
    const historyId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    historyIdRef.current = historyId;
    setHistory(items => [{ id: historyId, prompt: query.trim(), response: "", status: "generating" as const, createdAt: Date.now() }, ...items].slice(0, 30));
    const startedAt = performance.now();
    try {
      const response = await fetch(`${API_URL}/agent/parse`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
        body: JSON.stringify({ message: query.trim() }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        if (response.status === 503 || response.status === 502) setRetryKind("analyze");
        throw new Error(data.detail || "The request could not be analyzed.");
      }
      if (!response.body) throw new Error("Streaming is not supported by this browser.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedProposal = false;

      const processFrame = (frame: string) => {
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) return;
        const payloadText = dataLines.join("\n");
        if (eventName === "token") {
          const payload = JSON.parse(payloadText) as { text: string };
          setStreamText(previous => previous + payload.text);
          setHistory(items => items.map(item => item.id === historyId ? { ...item, response: item.response + payload.text } : item));
        } else if (eventName === "proposal") {
          const validatedProposal = JSON.parse(payloadText) as Proposal;
          setProposal(validatedProposal);
          setHistory(items => items.map(item => item.id === historyId ? { ...item, proposal: validatedProposal, status: "complete" } : item));
          receivedProposal = true;
        } else if (eventName === "error") {
          const payload = JSON.parse(payloadText) as { detail?: string };
          throw new Error(payload.detail || "The model could not complete the proposal.");
        } else if (eventName === "stopped") {
          setIsGenerating(false);
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          processFrame(frame);
          boundary = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) processFrame(buffer);
      if (!controller.signal.aborted && !receivedProposal) {
        throw new Error("The stream ended before ClinicOS returned a validated proposal.");
      }
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) {
        setError(e instanceof Error ? e.message : "Unable to reach ClinicOS API.");
        setHistory(items => items.map(item => item.id === historyId ? { ...item, status: "error" } : item));
        setRetryKind("analyze");
      }
    } finally {
      if (generationController.current === controller) generationController.current = null;
      setInferenceMs(performance.now() - startedAt);
      setIsGenerating(false);
      setBusy(false);
    }
  }

  async function runTool(confirmationToken?: string) {
    if (!proposal?.tool || busy) return;
    setBusy(true); setError("");
    try {
      const response = await fetch(`${API_URL}/tools/execute`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: proposal.tool, arguments: proposal.arguments, ...(confirmationToken ? { confirmation_token: confirmationToken } : {}) }),
      });
      const data: Execution = await response.json();
      if (!response.ok) throw new Error(data.message || "Tool execution failed.");
      if (data.status === "confirmation_required") setPending(data);
      else { setResult(data); setPending(null); if (data.status === "success") await refreshWorkspace(); }
    } catch (e) { setError(e instanceof Error ? e.message : "Tool execution failed."); }
    finally { setBusy(false); }
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
        <div className="brand"><div className="brand-mark"><Activity size={19} strokeWidth={2.5} /></div><span>clinic<span className="brand-light">OS</span></span><button className="mobile-close" onClick={() => setMobileNav(false)}><X size={18}/></button></div>
        <button className="workspace-switch"><div className="workspace-avatar">N</div><div className="workspace-copy"><strong>Northstar Clinic</strong><small>Workspace</small></div><ChevronDown size={15}/></button>
        {nav.map(group => <div className="nav-group" key={group.label}><div className="nav-label">{group.label}</div>{group.items.map(item => <button key={item.name} onClick={() => { setActive(item.name); setMobileNav(false); }} className={`nav-item ${active === item.name ? "active" : ""}`}><item.icon size={17}/><span>{item.name}</span>{item.name === "Appointments" && <span className="nav-count">{summary ? summary.upcoming_appointments : "—"}</span>}</button>)}</div>)}
        <div className="sidebar-bottom"><div className="help-card"><div className="help-icon"><CircleHelp size={17}/></div><strong>Need a hand?</strong><p>Explore the ClinicOS quick guide.</p><button onClick={() => setActive("Help")}>View help <ArrowRight size={13}/></button></div><button className="nav-item"><Settings2 size={17}/><span>Settings</span></button><div className="profile"><div className="profile-avatar">DP</div><div className="profile-copy"><strong>Demo Practitioner</strong><small>Clinic administrator</small></div><MoreHorizontal size={18}/></div></div>
      </aside>
      {mobileNav && <button aria-label="Close navigation" className="mobile-backdrop" onClick={() => setMobileNav(false)} />}
      <main className="main-area">
        <header className="topbar"><div className="topbar-left"><button className="mobile-menu" onClick={() => setMobileNav(true)}><Menu size={20}/></button><div className="breadcrumb">Workspace <ChevronRight size={14}/> <strong>{active}</strong></div></div><div className="topbar-actions"><button className="search-trigger" onClick={() => document.getElementById("assistant-input")?.focus()}><Search size={15}/><span>Search anything</span><kbd>⌘ K</kbd></button><button className="icon-button theme-toggle" aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"} title={theme === "dark" ? "Light mode" : "Dark mode"} onClick={() => setTheme(value => value === "dark" ? "light" : "dark")}>{theme === "dark" ? <Sun size={17}/> : <Moon size={17}/>}</button><button className="icon-button notification"><Bell size={18}/><i/></button><div className="top-avatar">DP</div></div></header>
        <div className="page-content">
          <div className="page-heading"><div><div className="eyebrow">{today}</div><h1>{active === "Overview" ? "Your clinic at a glance" : active}</h1><p className="page-subtitle">{active === "Overview" ? "Here’s what’s happening at your clinic today." : `Stay on top of your clinic’s ${active.toLowerCase()}.`}</p></div><div className="heading-actions"><button className="button button-secondary" onClick={refreshWorkspace} disabled={dataLoading}><Activity size={14}/>{dataLoading ? "Refreshing…" : "Refresh data"}</button><button className="button button-secondary" onClick={checkApi}><span className={`status-dot ${apiOnline === false ? "offline" : ""}`}/>{apiOnline === null ? "Check system" : apiOnline ? "System online" : "API offline"}</button><button className="button button-secondary" onClick={warmupModel} disabled={warmingModel || modelReady}>{warmingModel ? <LoaderCircle size={14} className="spin"/> : <Sparkles size={14}/>} {modelReady ? "AI model ready" : warmingModel ? "Loading model…" : "Warm up AI"}</button><button className="button button-primary" onClick={() => setActive("Appointments")}><Plus size={16}/> New appointment</button></div></div>
          {active === "Overview" && <><section className="metric-grid">
            <Metric icon={<CalendarCheck size={18}/>} label="Appointments today" value={summary ? String(summary.appointments_today) : "—"} loading={dataLoading} delta="Live" note="from clinic database" positive />
            <Metric icon={<Users size={18}/>} label="Total patients" value={summary ? summary.patients_total.toLocaleString() : "—"} loading={dataLoading} delta="Live" note="synthetic demo records" positive />
            <Metric icon={<Clock3 size={18}/>} label="Care team" value={summary ? String(summary.doctors_total) : "—"} loading={dataLoading} delta="Live" note="registered providers" positive />
            <Metric icon={<Activity size={18}/>} label="Upcoming appointments" value={summary ? String(summary.upcoming_appointments) : "—"} loading={dataLoading} delta="Live" note="scheduled from today" positive />
          </section>
          <div className="content-grid">
            <section className="panel appointments-panel">
              <div className="panel-header"><div><h2>Today’s appointments</h2><p>Your clinic schedule at a glance</p></div><button className="text-button" onClick={() => setActive("Appointments")}>View schedule <ArrowRight size={14}/></button></div>
              <div className="schedule-toolbar"><div className="date-control"><span>{today}</span></div><button className="filter-button" onClick={() => setActive("Appointments")}>All appointments <ChevronDown size={14}/></button></div>{dataError && <div className="inline-alert error">{dataError}</div>}
              <div className="table-wrap"><table><thead><tr><th>Patient</th><th>Provider</th><th>Time</th><th>Status</th><th/></tr></thead><tbody>{dataLoading && Array.from({ length: 4 }).map((_, index) => <tr key={`skeleton-${index}`} aria-hidden="true"><td><span className="skeleton skeleton-row"/></td><td><span className="skeleton skeleton-row"/></td><td><span className="skeleton skeleton-row"/></td><td><span className="skeleton skeleton-row"/></td><td/></tr>)}{todayAppointments.slice(0, 6).map((a) => <tr key={a.id}><td><div className="patient-cell"><div className="patient-avatar">{a.patient.split(" ").map(part => part[0]).slice(0, 2).join("")}</div><div><strong>{a.patient}</strong><small>APT-{String(a.id).padStart(4, "0")}</small></div></div></td><td><div className="doctor-cell">{a.doctor}<small>{a.specialty}</small></div></td><td className="time-cell">{a.time}</td><td><span className="status-pill green"><i/>{a.status}</span></td><td><button className="row-more"><MoreHorizontal size={17}/></button></td></tr>)}{!dataLoading && todayAppointments.length === 0 && <tr><td colSpan={5} className="empty-cell">No appointments found. Your schedule is clear.</td></tr>}</tbody></table></div>
              <div className="panel-footer"><span>{dataLoading ? "Loading appointments…" : `Showing ${Math.min(todayAppointments.length, 6)} of ${todayAppointments.length} appointments`}</span><button onClick={() => setActive("Appointments")}>See all appointments <ArrowRight size={13}/></button></div>
            </section>
            <section className="panel assistant-panel">
              <div className="assistant-heading"><div className="assistant-symbol"><Sparkles size={18}/></div><div><h2>ClinicOS assistant</h2><p>Operations, made conversational</p></div><span className="ai-live"><i/> AI</span></div>
              <div className="assistant-intro"><div className="assistant-orb"><Sparkles size={23}/></div><h3>How can I help today?</h3><p>Ask me to manage appointments, find patient records, or check provider availability.</p></div>
              <div className="suggestion-list"><button onClick={() => setQuery("Show me all appointments for February 12, 2027.")}> <CalendarDays size={15}/> View appointments <ArrowUpRight size={13}/></button><button onClick={() => setQuery("Check Dr. Asha Rao's availability for tomorrow.")}><Clock3 size={15}/> Check provider availability <ArrowUpRight size={13}/></button><button onClick={() => setQuery("Find the patient record for Alex Morgan.")}><UserRound size={15}/> Find a patient <ArrowUpRight size={13}/></button></div>
              <div className="assistant-composer"><textarea id="assistant-input" value={query} onChange={e => setQuery(e.target.value)}  placeholder="Tell me what needs to get done..." rows={3}/>{(isGenerating || streamText) && <div className="stream-output" aria-live="polite"><div className="stream-heading"><span>{isGenerating ? <><i className="typing-dots"><b/><b/><b/></i> Generating response</> : "Generated response"}</span><button className="copy-button" onClick={() => void copyText(streamText)} disabled={!streamText}><Copy size={13}/> Copy</button></div><p>{streamText || "Preparing the response…"}</p></div>}<div className="composer-bottom"><span><ShieldCheck size={13}/> Actions are validated before execution</span>{isGenerating ? <button className="stop-generating" onClick={stopGeneration}><X size={14}/><span>Stop generating</span></button> : <button disabled={!query.trim() || busy} onClick={analyze}>{busy ? <LoaderCircle size={16} className="spin"/> : <Send size={15}/>}<span>{busy ? "Working" : "Ask"}</span></button>}</div></div>
              {error && <div className="inline-alert error retry-banner" role="alert"><AlertCircle size={16}/><span>{error}</span>{retryKind && <button onClick={() => { if (retryKind === "warmup") void warmupModel(); else void analyze(); }}><LoaderCircle size={13}/> Retry</button>}<button className="dismiss-error" aria-label="Dismiss error" onClick={() => { setError(""); setRetryKind(null); }}><X size={14}/></button></div>}
              {proposal && <div className="proposal-card"><div className="proposal-title"><strong><CheckCircle2 size={15}/> Proposed action</strong><button className="copy-button" title="Copy proposal" onClick={() => void copyText(JSON.stringify(proposal, null, 2))}><Copy size={12}/> Copy</button><span className="proposal-latency">{inferenceMs === null ? "" : `${(inferenceMs / 1000).toFixed(1)}s`}</span><button onClick={() => { setProposal(null); setPending(null); setResult(null); }}><X size={15}/></button></div><div className="proposal-field"><small>Intent</small><strong>{proposal.intent.replace(/_/g, " ")}</strong></div><div className="proposal-field"><small>Tool arguments</small><div className="detail-grid">{Object.entries(proposal.arguments).map(([key, value]) => <div className="detail-item" key={key}><small>{key.replace(/_/g, " ")}</small><strong>{value === null || value === undefined ? "—" : String(value)}</strong></div>)}</div></div>{proposal.requires_clarification ? <div className="inline-alert warning">{proposal.clarification_question || "More information is required."}</div> : <div className="proposal-actions">{pending ? <><p>Review the exact action before confirming.</p><button className="button button-primary full" disabled={busy} onClick={() => runTool(pending.confirmation_token)}><Check size={15}/> Confirm and execute</button><button className="button button-secondary full" onClick={() => setPending(null)}>Cancel</button></> : result ? <div className="inline-alert success"><CheckCircle2 size={15}/> {result.status === "success" ? "Action completed successfully." : result.message || result.status}{Array.isArray(result.result) ? <div className="result-records">{result.result.slice(0, 6).map((record, index) => <div className="result-record" key={index}><small>Record {index + 1}</small>{Object.entries(record as Record<string, unknown>).map(([key, value]) => <div key={key}><span>{key.replace(/_/g, " ")}</span><strong>{value === null || value === undefined ? "—" : String(value)}</strong></div>)}</div>)}</div> : <div className="result-details">{Object.entries((result.result && typeof result.result === "object" ? result.result : result) as Record<string, unknown>).map(([key, value]) => <div key={key}><span>{key.replace(/_/g, " ")}</span><strong>{value === null || value === undefined ? "—" : String(value)}</strong></div>)}</div>}</div> : <button className="button button-primary full" disabled={busy} onClick={() => runTool()}>{proposal.requires_confirmation ? "Prepare confirmation" : "Run read-only action"} <ArrowRight size={15}/></button>}</div>}</div>}
              <div className="assistant-history">
                <div className="history-heading"><span><History size={13}/> Recent prompts</span><small>Saved on this device</small></div>
                {history.length ? history.slice(0, 4).map(item => <div className="history-item" key={item.id}><button className="history-restore" onClick={() => { setQuery(item.prompt); setStreamText(item.response); setProposal(item.proposal || null); setPending(null); setResult(null); setError(""); }}><span>{item.prompt}</span><small>{item.status === "generating" ? "In progress" : item.status === "complete" ? "Completed" : item.status === "stopped" ? "Stopped" : "Needs retry"}</small></button><button className="copy-button history-copy" aria-label="Copy prompt" onClick={() => void copyText(item.prompt)}><Copy size={12}/></button></div>) : <p className="history-empty">Your recent prompts will appear here.</p>}
              </div>
              <div className="assistant-footnote">ClinicOS can only perform administrative tasks. No clinical recommendations. <kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd> to send · <kbd>Esc</kbd> to stop</div>
            </section>
          </div>
          <div className="lower-grid">
            <section className="panel activity-panel">
              <div className="panel-header"><div><h2>Recent activity</h2><p>Latest updates from the local workspace</p></div><button className="icon-button subtle" onClick={() => setActive("Activity log")}><ArrowRight size={15}/></button></div>
              {auditEvents.slice(0,3).map(event => <ActivityItem key={event.id} icon={<Activity size={16}/>} title={event.event_type.replace(/_/g," ")} detail={event.tool || "Workspace event"} time={new Date(event.created_at * 1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"})}/>)}
              {auditEvents.length === 0 && <div className="empty-cell">No recent activity yet.</div>}
            </section>
            <section className="panel team-panel">
              <div className="panel-header"><div><h2>Care team</h2><p>Providers in your demo clinic</p></div><button className="text-button" onClick={() => setActive("Care team")}>View team <ArrowRight size={14}/></button></div>
              {doctors.slice(0,3).map(doctor => <TeamMember key={doctor.id} initials={doctor.name.split(" ").map(part=>part[0]).slice(0,2).join("")} name={doctor.name} role={doctor.specialty} status="Registered" tone="green"/>)}
            </section>
          </div>
          </>}
          {active === "Appointments" && <section className="panel directory-panel"><div className="panel-header"><div><h2>Appointment register</h2><p>{appointments.length} records · synthetic demo data</p></div><span className="ai-live">Live database</span></div><div className="table-wrap"><table><thead><tr><th>Patient</th><th>Provider</th><th>Date</th><th>Time</th><th>Status</th></tr></thead><tbody>{appointments.slice(0, 100).map(a => <tr key={a.id}><td>{a.patient}<small className="table-sub">APT-{String(a.id).padStart(4, "0")}</small></td><td>{a.doctor}<small className="table-sub">{a.specialty}</small></td><td>{a.date}</td><td>{a.time}</td><td><span className={`status-pill ${a.status === "scheduled" ? "green" : "amber"}`}>{a.status}</span></td></tr>)}</tbody></table>{appointments.length > 100 && <div className="panel-footer">Showing the first 100 records.</div>}</div></section>}
          {active === "Patients" && <section className="panel directory-panel"><div className="panel-header"><div><h2>Patient directory</h2><p>{patients.length} synthetic patient records available</p></div></div><div className="directory-grid">{patients.map(patient => <div className="directory-card" key={patient.id}><div className="patient-avatar">{patient.name.split(" ").map(part => part[0]).slice(0,2).join("")}</div><div><strong>{patient.name}</strong><small>Patient ID · PT-{String(patient.id).padStart(4, "0")}</small></div><span className="directory-status">Demo record</span></div>)}</div></section>}
          {active === "Care team" && <section className="panel directory-panel"><div className="panel-header"><div><h2>Provider directory</h2><p>{doctors.length} providers across specialties</p></div></div><div className="directory-grid">{doctors.map(doctor => <div className="directory-card" key={doctor.id}><div className="team-avatar">{doctor.name.split(" ").map(part => part[0]).slice(0,2).join("")}</div><div><strong>{doctor.name}</strong><small>{doctor.specialty}</small></div><span className="directory-status">Registered</span></div>)}</div></section>}
          {active === "Activity log" && <section className="panel directory-panel"><div className="panel-header"><div><h2>Workspace activity</h2><p>Recent assistant proposals, confirmations and tool outcomes</p></div></div>{auditEvents.length ? auditEvents.map(event => <div className="activity-row" key={event.id}><div className="activity-icon"><Activity size={16}/></div><div className="activity-copy"><strong>{event.event_type.replace(/_/g, " ")}</strong><small>{event.tool || "Workspace"} · {event.status}</small></div><time>{new Date(event.created_at * 1000).toLocaleString()}</time></div>) : <div className="empty-cell">No activity recorded yet.</div>}</section>}
          {active === "Reports" && <section className="metric-grid"><Metric icon={<CalendarCheck size={18}/>} label="Appointment records" value={appointments.length.toLocaleString()} delta="Synthetic" note="past and future schedule" positive/><Metric icon={<Users size={18}/>} label="Patient records" value={patients.length.toLocaleString()} delta="Synthetic" note="available for lookup" positive/><Metric icon={<Stethoscope size={18}/>} label="Care team" value={doctors.length.toLocaleString()} delta="Registered" note="provider specialties" positive/><Metric icon={<Activity size={18}/>} label="Audit events" value={auditEvents.length.toLocaleString()} delta="Recent" note="latest 20 events" positive/></section>}
          <footer className="page-footer"><span>© 2026 ClinicOS</span><span><ShieldCheck size={13}/> Synthetic data only <i/> Local demonstration</span></footer>
        </div>
      </main>
    </div>
  );
}

function Metric({ icon, label, value, delta, note, positive, loading }: { icon: ReactNode; label: string; value: string; delta: string; note: string; positive?: boolean; loading?: boolean }) {
  return <div className="metric-card"><div className="metric-top"><div className="metric-icon">{icon}</div><button className="row-more"><MoreHorizontal size={17}/></button></div><div className="metric-label">{label}</div><div className="metric-value">{loading ? <span className="skeleton skeleton-value"/> : value}</div><div className="metric-bottom"><span className={positive ? "delta-positive" : "delta-negative"}>{positive ? <ArrowUpRight size={13}/> : <ArrowDownRight size={13}/>} {delta}</span><span>{note}</span></div></div>;
}
function ActivityItem({ icon, title, detail, time }: { icon: React.ReactNode; title: string; detail: string; time: string }) {
  return <div className="activity-row"><div className="activity-icon">{icon}</div><div className="activity-copy"><strong>{title}</strong><small>{detail}</small></div><time>{time}</time></div>;
}
function TeamMember({ initials, name, role, status, tone }: { initials: string; name: string; role: string; status: string; tone: string }) {
  return <div className="team-row"><div className="team-avatar">{initials}</div><div className="team-copy"><strong>{name}</strong><small>{role}</small></div><span className={`team-status ${tone}`}><i/>{status}</span></div>;
}

export default App;