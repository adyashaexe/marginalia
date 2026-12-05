import { useRef, useState } from "react";
import { api } from "./api.js";

export default function Library({ docs, loaded, selected, setSelected, refresh, setError }) {
  const input = useRef(null);
  const [busy, setBusy] = useState("");
  const [over, setOver] = useState(false);

  async function run(label, work) {
    setBusy(label);
    setError("");
    try {
      await work();
    } catch (e) {
      setError(e.message);
    }
    await refresh();
    setBusy("");
  }

  const add = (files) =>
    files.length &&
    run("Reading and indexing…", async () => {
      const failed = [];
      for (const file of files) {
        await api.upload(file).catch((e) => failed.push(`${file.name}: ${e.message}`));
      }
      if (failed.length) throw new Error(failed.join(" "));
    });

  const toggle = (id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  return (
    <section className="library" aria-label="Library">
      <button
        className={`drop${over ? " over" : ""}`}
        disabled={!!busy}
        onClick={() => input.current.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          add([...e.dataTransfer.files]);
        }}
      >
        {busy || "Add PDFs: drop them here or browse"}
      </button>
      <input
        ref={input}
        type="file"
        accept="application/pdf"
        multiple
        hidden
        onChange={(e) => {
          add([...e.target.files]);
          e.target.value = "";
        }}
      />

      {!loaded ? null : docs.length === 0 ? (
        <p className="empty">
          Your library is empty.{" "}
          <button className="link" disabled={!!busy} onClick={() => run("Loading samples…", api.samples)}>
            Load four sample papers
          </button>
        </p>
      ) : (
        <>
          <p className="scope">
            {selected.length ? `Searching ${selected.length} of ${docs.length}` : `Searching all ${docs.length}`}
            {selected.length > 0 && (
              <button className="link" onClick={() => setSelected([])}>
                Search all
              </button>
            )}
          </p>
          <ul className="docs">
            {docs.map((d) => (
              <li key={d.id}>
                <label>
                  <input type="checkbox" checked={selected.includes(d.id)} onChange={() => toggle(d.id)} />
                  <span>
                    <strong>{d.title}</strong>
                    <small>
                      {d.pages} {d.pages === 1 ? "page" : "pages"}, {d.chunks} passages
                    </small>
                  </span>
                </label>
                <button
                  className="remove"
                  aria-label={`Remove ${d.title}`}
                  onClick={() => confirm(`Remove "${d.title}"?`) && run("Removing…", () => api.remove(d.id))}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
