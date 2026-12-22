import { useEffect, useState } from "react";
import {
  ShieldCheck,
  AlertTriangle,
  RefreshCw,
  HardDrive,
  Trash2,
  Sparkles,
  CheckCircle2,
  XCircle,
} from "lucide-react";

export default function OpsAgentPanel({ apiBase }) {
  const [status, setStatus] = useState(null);
  const [runResult, setRunResult] = useState(null);
  const [running, setRunning] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [err, setErr] = useState("");

  const loadStatus = async () => {
    try {
      const res = await fetch(`${apiBase}/ops/status`);
      if (!res.ok) throw new Error("Failed to load ops status");
      const data = await res.json();
      setStatus(data);
      if (data.last_run?.summary) {
        setRunResult({
          probes_passed: data.last_run.probes_passed,
          probes_total: data.last_run.probes_total,
          ran_at: data.last_run.ran_at,
          ...data.last_run.summary,
        });
      }
      setErr("");
    } catch {
      setErr("Ops Agent API not reachable — confirm ops_router is registered and backend restarted.");
    }
  };

  useEffect(() => {
    loadStatus();
  }, [apiBase]);

  const handleRunAgent = async () => {
    setRunning(true);
    setErr("");
    try {
      const res = await fetch(`${apiBase}/ops/run-agent`, { method: "POST" });
      if (!res.ok) throw new Error("Agent run failed");
      const data = await res.json();
      setRunResult(data);
      setStatus((prev) => ({
        ...(prev || {}),
        storage: data.storage,
        anomalies: data.anomalies || [],
      }));
    } catch {
      setErr("Could not complete Ops Agent probe run.");
    } finally {
      setRunning(false);
    }
  };

  const handleClearAnomalies = async () => {
    setClearing(true);
    setErr("");
    try {
      const res = await fetch(`${apiBase}/ops/anomalies/clear`, { method: "POST" });
      if (!res.ok) throw new Error("Clear failed");
      await loadStatus();
    } catch {
      setErr("Could not clear anomaly log.");
    } finally {
      setClearing(false);
    }
  };

  const storage = runResult?.storage || status?.storage;
  const anomalies = status?.anomalies || [];
  const probes = runResult?.probes || [];
  const driftAlerts = runResult?.drift_alerts || [];
  const advisor = runResult?.advisor;

  return (
    <section className="rounded-2xl bg-surface border border-outline-variant p-6 shadow-sm flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl bg-secondary-container flex items-center justify-center">
            <ShieldCheck size={19} className="text-primary" />
          </div>
          <div>
            <h2 className="font-headline font-bold text-lg text-on-surface">
              Sanity Guard &amp; Bounded Ops Agent
            </h2>
            <p className="text-xs text-on-surface-variant">
              Deterministic invariant checks + read-only Hyderabad corridor probes (no unsupervised file edits)
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={handleRunAgent}
          disabled={running}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-primary text-white text-xs font-semibold hover:bg-secondary transition-colors disabled:opacity-60"
        >
          <RefreshCw size={14} className={running ? "animate-spin" : ""} />
          {running ? "Probing Corridors..." : "Run Ops Agent"}
        </button>
      </div>

      {err && (
        <div className="rounded-xl bg-danger-container border border-danger/30 px-4 py-2.5 text-xs font-semibold text-on-danger-container">
          {err}
        </div>
      )}

      {storage && (
        <div
          className={`rounded-xl p-3.5 border flex flex-wrap items-start justify-between gap-3 text-xs ${
            storage.warnings?.length
              ? "bg-warning-container/45 border-warning/60 text-on-warning-container"
              : "bg-success-container/45 border-success/50 text-on-success-container"
          }`}
        >
          <div className="flex items-start gap-2.5">
            <HardDrive size={16} className="shrink-0 mt-0.5" />
            <div className="flex flex-col gap-0.5">
              <div className="font-semibold">
                Ops telemetry DB:{" "}
                {storage.ops_db_isolated ? "Isolated on local disk" : "Inside synced folder"}
              </div>
              <div className="font-mono text-[11px] opacity-85 break-all">
                {storage.ops_db_path}
              </div>
              {storage.warnings?.map((w, idx) => (
                <div key={idx} className="text-[11px] font-medium mt-0.5">
                  {w}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {advisor && (
        <div className="rounded-xl bg-surface-low border border-outline-variant p-4 flex flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-headline font-bold text-sm text-on-surface">
              <Sparkles size={15} className="text-primary" />
              {advisor.headline}
            </span>
            <span className="font-mono text-[10px] font-semibold px-2 py-0.5 rounded bg-secondary-container text-on-secondary-container">
              {advisor.mode}
            </span>
          </div>
          <p className="text-xs text-on-surface-variant">{advisor.explanation}</p>
          {advisor.suggested_actions?.length > 0 && (
            <ul className="list-disc list-inside text-xs text-on-surface mt-1 space-y-0.5">
              {advisor.suggested_actions.map((act, i) => (
                <li key={i}>{act}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {probes.length > 0 && (
        <div className="flex flex-col gap-2 overflow-x-auto">
          <div className="flex items-center justify-between">
            <h3 className="font-headline font-bold text-sm text-on-surface">
              Corridor Probes ({runResult.probes_passed}/{runResult.probes_total} passed • 10:00 window)
            </h3>
            {runResult.ran_at && (
              <span className="font-mono text-[11px] text-on-surface-variant">
                Last run: {runResult.ran_at}
              </span>
            )}
          </div>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-outline-variant uppercase text-[10px] text-on-surface-variant">
                <th className="py-2 px-2">Corridor</th>
                <th className="py-2 px-2">Status</th>
                <th className="py-2 px-2">Latency</th>
                <th className="py-2 px-2">Result</th>
              </tr>
            </thead>
            <tbody>
              {probes.map((p) => (
                <tr key={`${p.src}-${p.dst}`} className="border-b border-outline-variant/60">
                  <td className="py-2 px-2 font-medium text-on-surface">
                    {p.src} → {p.dst}
                  </td>
                  <td className="py-2 px-2">
                    {p.passed ? (
                      <span className="inline-flex items-center gap-1 text-on-success-container font-semibold">
                        <CheckCircle2 size={13} /> Pass
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-on-danger-container font-semibold">
                        <XCircle size={13} /> Flag
                      </span>
                    )}
                  </td>
                  <td className="py-2 px-2 font-mono text-on-surface-variant">{p.latency_ms} ms</td>
                  <td className="py-2 px-2 text-on-surface-variant">{p.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {driftAlerts.length > 0 && (
        <div className="flex flex-col gap-2 pt-2 border-t border-outline-variant">
          <h3 className="font-headline font-bold text-sm text-on-surface">
            Crowd Report Burst Alerts ({driftAlerts.length})
          </h3>
          <div className="flex flex-wrap gap-2">
            {driftAlerts.map((d, idx) => (
              <div
                key={`${d.route_id}-${d.day_of_week}-${d.hour}-${idx}`}
                className="rounded-xl bg-warning-container/40 border border-warning/50 px-3 py-1.5 text-xs text-on-warning-container"
              >
                <span className="font-mono font-bold">Bus {d.route_id}</span> (day {d.day_of_week},{" "}
                {String(d.hour).padStart(2, "0")}:00): {d.note}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="flex flex-col gap-2 pt-2 border-t border-outline-variant">
        <div className="flex items-center justify-between gap-2">
          <h3 className="font-headline font-bold text-sm text-on-surface inline-flex items-center gap-1.5">
            <AlertTriangle size={14} className="text-warning" />
            Sanity Guard Anomaly Log ({anomalies.length})
          </h3>
          {anomalies.length > 0 && (
            <button
              type="button"
              onClick={handleClearAnomalies}
              disabled={clearing}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-surface-container border border-outline-variant text-[11px] font-semibold text-on-surface-variant hover:text-on-surface"
            >
              <Trash2 size={12} /> Clear Log
            </button>
          )}
        </div>

        {anomalies.length === 0 ? (
          <p className="text-xs text-on-surface-variant">
            No invariant violations caught yet. Any wait-time leak, &gt;2 hr ETA, &gt;3 hr route, or missing crowd fallback is auto-fixed and logged here.
          </p>
        ) : (
          <div className="max-h-56 overflow-y-auto flex flex-col gap-2 pr-1">
            {anomalies.map((a) => (
              <div
                key={a.id}
                className="rounded-xl bg-surface-low border border-outline-variant px-3 py-2 text-xs flex flex-col gap-0.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono font-bold text-primary">
                    {a.rule_code} {a.route_summary ? `• Bus ${a.route_summary}` : ""}
                  </span>
                  <span className="font-mono text-[10px] text-on-surface-variant">
                    {a.created_at}
                  </span>
                </div>
                <div className="text-on-surface">{a.detail}</div>
                <div className="text-[11px] text-on-success-container font-medium">
                  Auto-action: {a.action_taken}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}