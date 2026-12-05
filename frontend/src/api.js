async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("Cannot reach the server. Check that the backend is running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.[0]?.msg;
    throw new Error(detail || `Request failed (HTTP ${response.status}).`);
  }
  return response.status === 204 ? null : response.json();
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  status: () => request("/status"),
  documents: () => request("/documents"),
  upload: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/documents", { method: "POST", body: form });
  },
  remove: (id) => request(`/documents/${id}`, { method: "DELETE" }),
  samples: () => request("/samples", { method: "POST" }),
  query: (body) => post("/query", body),
  evaluate: (questions) => post("/evaluate", { questions }),
};
