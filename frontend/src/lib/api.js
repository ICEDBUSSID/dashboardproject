// Klien HTTP terpusat untuk berkomunikasi dengan API backend FastAPI

const API_BASE = "/api";

async function requestJson(path, options = {}) {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    let detail = `Permintaan gagal (HTTP ${resp.status})`;
    try {
      const errBody = await resp.json();
      if (errBody.detail) {
        detail =
          typeof errBody.detail === "string"
            ? errBody.detail
            : JSON.stringify(errBody.detail);
      }
    } catch {
      // Abaikan jika respons error bukan JSON
    }
    throw new Error(detail);
  }
  return resp.json();
}

export function fetchEdaSummary() {
  return requestJson("/eda/summary");
}

export function fetchEdaDistributions(filters = {}) {
  const params = new URLSearchParams();
  Object.entries(filters).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "" && v !== "all") {
      params.set(k, String(v));
    }
  });
  const qs = params.toString();
  return requestJson(`/eda/distributions${qs ? `?${qs}` : ""}`);
}

export function fetchModelMetrics() {
  return requestJson("/models/metrics");
}

export function fetchModelImportance() {
  return requestJson("/models/importance");
}

export function postPredict(payload) {
  return requestJson("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function postWhatIf(payload) {
  return requestJson("/whatif", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchChatStatus() {
  return requestJson("/chat/status");
}

// Membaca stream SSE dari POST /api/chat
export async function streamChat({ message, history, context, onDelta, onAction, onMeta, onError }) {
  const resp = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, context }),
  });

  if (!resp.ok) {
    let msg = `Gagal terhubung ke asisten (HTTP ${resp.status}).`;
    try {
      const body = await resp.json();
      if (body.detail) msg = body.detail;
    } catch {
      // Gunakan pesan default
    }
    throw new Error(msg);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventName = "message";
      let dataLine = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLine += line.slice(5).trim();
        }
      }
      if (!dataLine) continue;
      try {
        const parsed = JSON.parse(dataLine);
        if (eventName === "delta" && onDelta) onDelta(parsed.text || "");
        else if (eventName === "action" && onAction) onAction(parsed);
        else if (eventName === "meta" && onMeta) onMeta(parsed);
        else if (eventName === "error" && onError) onError(parsed.message || "Terjadi kesalahan");
      } catch {
        // Lewati blok JSON tidak valid
      }
    }
  }
}
