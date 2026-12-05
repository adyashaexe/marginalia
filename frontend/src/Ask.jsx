import { useState } from "react";
import { api } from "./api.js";

const MODES = [
  ["hybrid_rerank", "Hybrid + rerank"],
  ["hybrid", "Hybrid"],
  ["dense", "Vector only"],
  ["bm25", "Keyword only"],
];
const EXAMPLES = [
  "Why are dot products scaled in attention?",
  "How are keyword and vector rankings merged?",
  "When should oversampling be applied?",
];

const words = (t) => new Set((t.toLowerCase().match(/[a-z0-9]{4,}/g) || []));

/* Highlight quoted sentences, plus the one that shares most words with the claim citing the passage. */
function Passage({ text, claim, answer }) {
  const sentences = text.split(/(?<=[.!?])\s+(?=[A-Z])/);
  const target = words(claim);
  const scores = sentences.map((s) => [...words(s)].filter((w) => target.has(w)).length);
  const best = Math.max(...scores);
  const index = best > 1 ? scores.indexOf(best) : -1;
  return (
    <p>
      {sentences.map((s, i) => (
        <span key={i}>
          {i === index || answer.includes(s) ? <mark>{s}</mark> : s}{" "}
        </span>
      ))}
    </p>
  );
}

function claimFor(answer, n, fallback) {
  const parts = answer.split(/((?:\[\d+\])+)/);
  const i = parts.findIndex((p, idx) => idx % 2 === 1 && p.includes(`[${n}]`));
  return i > 0 ? parts[i - 1] : fallback;
}

export default function Ask({ docs, selected, setError }) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [k, setK] = useState(5);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [active, setActive] = useState(null);

  async function ask(text = question) {
    if (text.trim().length < 2 || busy || !docs.length) return;
    setQuestion(text);
    setBusy(true);
    setError("");
    try {
      const data = await api.query({ question: text, k, mode, doc_ids: selected.length ? selected : null });
      setResult({ ...data, question: text });
      setActive(data.cited[0] ?? null);
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  function jump(n) {
    setActive(n);
    document.getElementById(`source-${n}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  return (
    <div className="ask">
      <div className="column">
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <textarea
            aria-label="Your question"
            placeholder="What would you like to know?"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                ask();
              }
            }}
          />
          <div className="controls">
            <label>
              Search
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                {MODES.map(([v, l]) => (
                  <option key={v} value={v}>{l}</option>
                ))}
              </select>
            </label>
            <label>
              Passages
              <select value={k} onChange={(e) => setK(Number(e.target.value))}>
                {[3, 5, 8, 12].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <button className="primary" disabled={busy || !docs.length || question.trim().length < 2}>
              {busy ? "Searching…" : "Ask"}
            </button>
          </div>
        </form>

        {!result && (
          <div className="start">
            <p>
              {docs.length
                ? "Answers appear here, with each source set beside them in the margin."
                : "Add a paper to the library to start asking."}
            </p>
            {docs.some((d) => d.filename === "attention.pdf") &&
              EXAMPLES.map((e) => (
                <button key={e} onClick={() => ask(e)}>{e}</button>
              ))}
          </div>
        )}

        {result && (
          <article className="answer" aria-live="polite">
            <h2>{result.question}</h2>
            {result.warning && <p className="notice">{result.warning}</p>}
            <p className="body">
              {result.answer.split(/(\[\d+\])/).map((part, i) => {
                const n = /^\[(\d+)\]$/.exec(part)?.[1];
                return n ? (
                  <button
                    key={i}
                    className={`cite${active === Number(n) ? " on" : ""}`}
                    onClick={() => jump(Number(n))}
                    onMouseEnter={() => setActive(Number(n))}
                    aria-label={`Show source ${n}`}
                  >
                    {n}
                  </button>
                ) : (
                  part
                );
              })}
            </p>
            <p className="byline">
              {result.provider === "extractive"
                ? "Quoted directly from the passages. Set an API key to get written answers."
                : `Written by ${result.model}. Check the cited passages before relying on it.`}
            </p>
          </article>
        )}
      </div>

      <aside className="margin" aria-label="Sources">
        {result?.sources.map((s, i) => {
          const n = i + 1;
          return (
            <section
              key={s.id}
              id={`source-${n}`}
              className={`source${active === n ? " on" : ""}${result.cited.includes(n) ? " cited" : ""}`}
              onMouseEnter={() => setActive(n)}
            >
              <header>
                <span className="num">{n}</span>
                <div>
                  <strong>{s.title}</strong>
                  <small>
                    {s.section}, page {s.page_start}
                    {s.page_end !== s.page_start && ` to ${s.page_end}`}
                  </small>
                </div>
              </header>
              <Passage text={s.text} answer={result.cited.includes(n) ? result.answer : ""} claim={claimFor(result.answer, n, result.question)} />
              <footer>
                <span>{s.dense_rank ? `Vector rank ${s.dense_rank}` : "No vector match"}</span>
                <span>{s.bm25_rank ? `Keyword rank ${s.bm25_rank}` : "No keyword match"}</span>
              </footer>
            </section>
          );
        })}
      </aside>
    </div>
  );
}
