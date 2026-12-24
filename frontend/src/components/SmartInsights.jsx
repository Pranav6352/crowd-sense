import { useEffect, useRef, useState } from "react";
import { Sparkles, ArrowRight, RefreshCw } from "lucide-react";

export default function SmartInsights({
  apiBase, contextId, questions, selectedJourneyId, boardStopName, optionCount,
}) {
  const [selected, setSelected] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const activeRequest = useRef(null);

  useEffect(() => () => activeRequest.current?.abort(), []);

  async function ask(question) {
    activeRequest.current?.abort();
    const controller = new AbortController();
    activeRequest.current = controller;
    setSelected(question.id);
    setResult(null);
    setError("");
    setLoading(true);
    const timer = setTimeout(() => controller.abort("timeout"), 25000);
    try {
      const response = await fetch(`${apiBase}/journey/insights`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          context_id: contextId,
          question_id: question.id,
          selected_journey_id: selectedJourneyId,
          board_stop_name: boardStopName,
        }),
      });
      if (activeRequest.current !== controller) return;
      if (response.status === 410) {
        setError("These journey estimates have expired. Search bus routes again.");
        return;
      }
      if (!response.ok) throw new Error("Insight request failed");
      const data = await response.json();
      if (activeRequest.current !== controller || controller.signal.aborted) return;
      if (data.question_id !== question.id || typeof data.answer !== "string") {
        throw new Error("Invalid insight response");
      }
      setResult(data);
    } catch {
      if (activeRequest.current === controller && (!controller.signal.aborted || controller.signal.reason === "timeout")) {
        setError("Could not load this insight. Tap the question to try again.");
      }
    } finally {
      clearTimeout(timer);
      if (activeRequest.current === controller && (!controller.signal.aborted || controller.signal.reason === "timeout")) {
        setLoading(false);
      }
    }
  }

  const singleLabels = {
    least_crowded: "How crowded is this route?",
    fastest: "When will I reach my destination?",
    wait_or_board: "When can I board?",
  };

  return (
    <section className="rounded-3xl bg-white border border-slate-200/80 p-5 shadow-sm flex flex-col gap-3">
      <div className="flex items-center gap-2.5">
        <div className="w-9 h-9 rounded-xl bg-purple-100 text-[#5B21B6] flex items-center justify-center shrink-0">
          <Sparkles size={18} aria-hidden="true" />
        </div>
        <div>
          <h2 className="text-sm font-bold text-slate-900">Smart Insights</h2>
          <p className="text-xs text-slate-500">
            Compare {optionCount === 1 ? "this journey" : `${optionCount} journey options`}
            {boardStopName ? ` from ${boardStopName}` : ""}.
          </p>
        </div>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {questions.map((question) => (
          <button
            key={question.id}
            type="button"
            aria-pressed={selected === question.id}
            onClick={() => ask(question)}
            className={`text-left rounded-xl border px-3 py-2.5 text-xs font-semibold flex items-center justify-between gap-2 transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-purple-600 ${selected === question.id
              ? "bg-purple-100 text-[#5B21B6] border-purple-300"
              : "bg-white text-slate-700 border-slate-200 hover:bg-purple-50 hover:border-purple-200"}`}
          >
            <span>{optionCount === 1 ? singleLabels[question.id] || question.label : question.label}</span>
            <ArrowRight size={13} className="shrink-0" aria-hidden="true" />
          </button>
        ))}
      </div>
      <div aria-live="polite" aria-busy={loading}>
        {loading && (
          <p className="bg-purple-50 rounded-xl px-3 py-3 text-xs text-purple-900 flex items-center gap-2">
            <RefreshCw size={14} className="animate-spin" aria-hidden="true" /> Comparing journey data...
          </p>
        )}
        {error && <p className="bg-amber-50 text-amber-900 rounded-xl px-3 py-3 text-xs" role="alert">{error}</p>}
        {result && (
          <div className="bg-purple-50 border border-purple-100 rounded-xl p-3">
            <div className="text-[11px] font-semibold text-[#5B21B6] mb-1">
              {result.mode === "openai" ? "AI-assisted · verified route facts" : "Route data"}
            </div>
            <p className="text-sm leading-relaxed text-slate-800">{result.answer}</p>
            <p className="text-[11px] mt-2 text-slate-500">{result.note}</p>
          </div>
        )}
      </div>
    </section>
  );
}
