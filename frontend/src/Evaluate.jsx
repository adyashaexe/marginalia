import { useState } from "react";
import { api } from "./api.js";

const NAMES = { dense: "Vector only", bm25: "Keyword only", hybrid: "Hybrid", hybrid_rerank: "Hybrid + rerank" };
const KS = ["1", "3", "5", "10"];
const pct = (v) => `${Math.round(v * 100)}%`;

export default function Evaluate({ setError, refresh }) {
  const [report, setReport] = useState(null);
  const [custom, setCustom] = useState(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    setError("");
    try {
      if (!custom) {
        await api.samples();
        await refresh();
      }
      setReport(await api.evaluate(custom?.questions ?? null));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  async function pick(file) {
    if (!file) return;
    try {
      const questions = JSON.parse(await file.text());
      if (!Array.isArray(questions)) throw new Error();
      setCustom({ name: file.name, questions });
      setReport(null);
      setError("");
    } catch {
      setError("That file is not a JSON list of questions.");
    }
  }

  const modes = report ? Object.entries(report.modes) : [];
  const best = Math.max(0, ...modes.map(([, m]) => m.mrr));

  return (
    <div className="evaluate">
      <h2>How often does search find the right passage?</h2>
      <p>
        Each question is labelled with a quote that should be retrieved. Recall@K is the share of those quotes found in
        the top K passages. MRR is higher when the first correct passage sits nearer the top.
      </p>
      <div className="controls">
        <button className="primary" onClick={run} disabled={busy}>
          {busy ? "Running…" : "Run evaluation"}
        </button>
        <label className="file">
          Use your own questions (JSON)
          <input type="file" accept=".json" onChange={(e) => pick(e.target.files[0])} />
        </label>
        {custom ? (
          <button className="link" onClick={() => { setCustom(null); setReport(null); }}>
            Back to sample questions
          </button>
        ) : (
          <span className="hint">Running the samples adds the four demo papers to your library.</span>
        )}
      </div>

      {report && (
        <>
          <h3>Results over {report.questions} questions</h3>
          <div className="scroll">
            <table className="scores">
              <thead>
                <tr>
                  <th>Search method</th>
                  {KS.map((k) => <th key={k}>Recall@{k}</th>)}
                  <th className="wide">MRR</th>
                </tr>
              </thead>
              <tbody>
                {modes.map(([mode, m]) => (
                  <tr key={mode}>
                    <th>{NAMES[mode]}</th>
                    {KS.map((k) => (
                      <td key={k} style={{ "--v": m.recall[k] }} className="heat">{pct(m.recall[k])}</td>
                    ))}
                    <td>
                      <div className={`bar${m.mrr === best ? " best" : ""}`}>
                        <i style={{ width: pct(m.mrr) }} />
                        <b>{m.mrr.toFixed(3)}</b>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {report.questions < 50 && (
            <p className="hint">
              With only {report.questions} questions, one answer moves a score by several points. Treat small gaps
              between methods as noise.
            </p>
          )}

          <h3>Rank of the first correct passage</h3>
          <div className="scroll">
            <table className="ranks">
              <thead>
                <tr>
                  <th>Question</th>
                  {modes.map(([mode]) => <th key={mode}>{NAMES[mode]}</th>)}
                </tr>
              </thead>
              <tbody>
                {report.details.map((d, i) => (
                  <tr key={i}>
                    <th>{d.question}</th>
                    {modes.map(([mode]) => {
                      const r = d.ranks[mode];
                      return <td key={mode} className={r === 1 ? "top" : r ? "" : "miss"}>{r ?? "Missed"}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
