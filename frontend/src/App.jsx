import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import ThemeToggle from "./ThemeToggle.jsx";
import Library from "./Library.jsx";
import Ask from "./Ask.jsx";
import Evaluate from "./Evaluate.jsx";

export default function App() {
  const [tab, setTab] = useState("ask");
  const [docs, setDocs] = useState([]);
  const [status, setStatus] = useState(null);
  const [selected, setSelected] = useState([]);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [d, s] = await Promise.all([api.documents(), api.status()]);
      setDocs(d);
      setStatus(s);
      setSelected((ids) => ids.filter((id) => d.some((doc) => doc.id === id)));
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const lexical = status && !status.embedder.neural;

  return (
    <div className="shell">
      <aside className="rail">
        <h1 className="brand">Marginalia</h1>
        <p className="tagline">Ask your papers. Check every answer against the page.</p>
        <ThemeToggle />
        <Library docs={docs} loaded={status !== null} selected={selected} setSelected={setSelected} refresh={refresh} setError={setError} />
        {status && (
          <dl className="engine">
            <dt>Embeddings</dt>
            <dd>{status.embedder.name}</dd>
            <dt>Reranker</dt>
            <dd>{status.reranker.name}</dd>
            <dt>Answers</dt>
            <dd>{status.llm.provider === "extractive" ? "Quoted passages (no model)" : status.llm.model}</dd>
          </dl>
        )}
      </aside>

      <main className="main">
        <nav className="tabs" aria-label="Views">
          {[["ask", "Ask"], ["eval", "Evaluate retrieval"]].map(([id, label]) => (
            <button key={id} aria-current={tab === id ? "page" : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
        {error && (
          <div className="alert" role="alert">
            {error}
            <button onClick={() => setError("")}>Dismiss</button>
          </div>
        )}
        {lexical && (
          <p className="notice">
            Running on the offline word-matching fallback, so search will miss paraphrases. Install
            requirements-neural.txt and restart for semantic search.
          </p>
        )}
        <div hidden={tab !== "ask"}>
          <Ask docs={docs} selected={selected} setError={setError} />
        </div>
        <div hidden={tab !== "eval"}>
          <Evaluate setError={setError} refresh={refresh} />
        </div>
      </main>
    </div>
  );
}
