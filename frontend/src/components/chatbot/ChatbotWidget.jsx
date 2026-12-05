import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  ArrowRight,
  Check,
  Copy,
  MessageCircle,
  Minimize2,
  RefreshCw,
  Send,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { BRAND_CONFIG } from "../../config/brand";
import { fetchChatStatus, streamChat } from "../../lib/api";
import { cn } from "../../lib/utils";
import { BrandLogo } from "../BrandLogo";
import { Badge } from "../ui";

const STORAGE_KEY = "strokesight_chat_history_v1";

const CONTEXTUAL_CHIPS = {
  overview: [
    "Jelaskan hasil prediksi saya",
    "Bagaimana jika saya berhenti merokok?",
    "Bantu isi formulir",
    "Apa itu SHAP?",
  ],
  predict: [
    "Jelaskan hasil prediksi saya",
    "Bagaimana jika saya berhenti merokok?",
    "Bantu isi formulir",
    "Apa kriteria kadar glukosa dan hipertensi?",
  ],
  models: [
    "Apa itu SHAP?",
    "Bandingkan metrik ketiga model",
    "Mengapa accuracy bukan metrik utama?",
    "Jelaskan cara kerja XGBoost dan SMOTE",
  ],
  eda: [
    "Berapa persen perokok yang kena stroke?",
    "Kelompok usia mana yang paling berisiko?",
    "Berapa persen pasien hipertensi yang stroke?",
    "Bantu isi formulir prediksi",
  ],
  about: [
    "Mengapa accuracy bukan metrik utama?",
    "Apa keterbatasan model ini?",
    "Apa tanda peringatan stroke FAST?",
    "Buka halaman Prediksi Risiko",
  ],
};

function RichActionCards({ actions = [], onNavigate }) {
  if (!actions.length) return null;

  return (
    <div className="mt-2.5 space-y-2">
      {actions.map((act, idx) => {
        if (act.type === "show_prediction" && act.payload) {
          const p = act.payload;
          const tone =
            p.risk_level === "Tinggi"
              ? "red"
              : p.risk_level === "Sedang"
              ? "yellow"
              : "green";
          return (
            <div
              key={idx}
              className="rounded-xl border border-slate-200 bg-white p-3 text-xs dark:border-slate-700 dark:bg-slate-900"
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  Hasil Risiko ({p.model_name})
                </span>
                <Badge tone={tone}>{p.risk_level}</Badge>
              </div>
              <p className="mt-1 text-xl font-bold text-slate-900 dark:text-white">
                {p.risk_percent}%
              </p>
            </div>
          );
        }

        if (act.type === "show_whatif" && act.payload) {
          const w = act.payload;
          const chartData = [
            { name: "Sebelum", risk: w.before_risk_percent, fill: "#64748b" },
            { name: "Sesudah", risk: w.after_risk_percent, fill: "#0d9488" },
          ];
          return (
            <div
              key={idx}
              className="rounded-xl border border-slate-200 bg-white p-3 text-xs dark:border-slate-700 dark:bg-slate-900"
            >
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold">Simulasi What-If</span>
                <Badge tone={w.delta_percent <= 0 ? "green" : "red"}>
                  {w.delta_percent > 0 ? `+${w.delta_percent}%` : `${w.delta_percent}%`}
                </Badge>
              </div>
              <div className="h-24 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} layout="vertical" margin={{ left: 0, right: 16 }}>
                    <XAxis type="number" domain={[0, 100]} hide />
                    <YAxis type="category" dataKey="name" width={58} tick={{ fontSize: 10 }} />
                    <Bar dataKey="risk" radius={[0, 5, 5, 0]}>
                      {chartData.map((d) => (
                        <Cell key={d.name} fill={d.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-1 flex justify-between text-[11px] text-slate-500">
                <span>Sebelum: {w.before_risk_percent}%</span>
                <span>Sesudah: {w.after_risk_percent}%</span>
              </div>
            </div>
          );
        }

        if (act.type === "show_metrics" && act.payload?.models) {
          return (
            <div
              key={idx}
              className="overflow-hidden rounded-xl border border-slate-200 bg-white p-2.5 text-[11px] dark:border-slate-700 dark:bg-slate-900"
            >
              <p className="mb-1.5 font-semibold">Ringkasan Metrik Model</p>
              <table className="w-full text-left">
                <thead>
                  <tr className="text-slate-400">
                    <th className="py-1">Model</th>
                    <th className="py-1">ROC-AUC</th>
                    <th className="py-1">F1(opt)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {Object.entries(act.payload.models).map(([k, m]) => (
                    <tr key={k}>
                      <td className="py-1 font-medium">{m.name}</td>
                      <td className="py-1">{m.metrics.roc_auc}</td>
                      <td className="py-1">{m.optimal_threshold_metrics.f1}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }

        if (act.type === "fill_form") {
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onNavigate("predict")}
              className="flex w-full items-center justify-between rounded-xl border border-teal-200 bg-teal-50/70 px-3 py-2 text-left text-xs font-medium text-teal-800 hover:bg-teal-100/70 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-200"
            >
              <span>Formulir berhasil diisi otomatis · Buka & Hitung Risiko</span>
              <ArrowRight className="h-3.5 w-3.5 shrink-0" />
            </button>
          );
        }

        return null;
      })}
    </div>
  );
}

export function ChatbotWidget({
  isOpen,
  setIsOpen,
  currentPage,
  formData,
  lastPrediction,
  onFillForm,
  onNavigate,
  pendingPrompt,
  clearPendingPrompt,
}) {
  const [messages, setMessages] = useState(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_KEY);
      if (saved) return JSON.parse(saved);
    } catch {
      // Abaikan error storage
    }
    return [];
  });
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [chatStatus, setChatStatus] = useState({ online: true, mode: "fallback" });
  const [errorMsg, setErrorMsg] = useState("");
  const [lastFailedMessage, setLastFailedMessage] = useState("");
  const [copiedId, setCopiedId] = useState(null);

  const listEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    fetchChatStatus()
      .then((s) => setChatStatus(s))
      .catch(() => setChatStatus({ online: false, mode: "fallback" }));
  }, []);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
    } catch {
      // Abaikan jika storage penuh
    }
  }, [messages]);

  useEffect(() => {
    if (isOpen) {
      setTimeout(() => inputRef.current?.focus(), 80);
    }
  }, [isOpen]);

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streaming, isOpen]);

  // Tutup panel chatbot dengan tombol Esc untuk aksesibilitas keyboard
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Escape" && isOpen) {
        setIsOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, setIsOpen]);

  const sendMessage = async (textToSend) => {
    const trimmed = (textToSend || "").trim();
    if (!trimmed || streaming) return;

    setErrorMsg("");
    setLastFailedMessage("");
    const userMsg = { id: Date.now(), role: "user", content: trimmed };
    const botId = Date.now() + 1;
    const historyForApi = messages
      .filter((m) => m.content)
      .slice(-12)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: botId, role: "assistant", content: "", actions: [] },
    ]);
    setInput("");
    setStreaming(true);

    try {
      await streamChat({
        message: trimmed,
        history: historyForApi,
        context: {
          current_page: currentPage,
          form_data: formData,
          last_prediction: lastPrediction,
        },
        onDelta: (chunk) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === botId ? { ...m, content: m.content + chunk } : m))
          );
        },
        onAction: (action) => {
          if (action.type === "fill_form" && action.payload?.patient_data) {
            onFillForm(action.payload.patient_data);
          } else if (action.type === "navigate" && action.payload?.page) {
            onNavigate(action.payload.page);
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === botId ? { ...m, actions: [...(m.actions || []), action] } : m
            )
          );
        },
        onMeta: (meta) => {
          if (meta?.mode?.startsWith("llm:")) {
            setChatStatus((s) => ({ ...s, online: true, mode: "llm" }));
          }
        },
        onError: (errText) => {
          setErrorMsg(errText);
          setLastFailedMessage(trimmed);
        },
      });
    } catch (err) {
      setErrorMsg(err.message || "Koneksi terputus saat menghubungi asisten.");
      setLastFailedMessage(trimmed);
      setMessages((prev) => prev.filter((m) => m.id !== botId || m.content.length > 0));
    } finally {
      setStreaming(false);
    }
  };

  // Tangani pemicu eksternal (mis. tombol "Tanya Asisten tentang hasil ini")
  useEffect(() => {
    if (pendingPrompt && isOpen && !streaming) {
      const prompt = pendingPrompt;
      clearPendingPrompt();
      sendMessage(prompt);
    }
  }, [pendingPrompt, isOpen]);

  const handleClear = () => {
    setMessages([]);
    setErrorMsg("");
    sessionStorage.removeItem(STORAGE_KEY);
  };

  const handleCopy = (id, text) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const chips = CONTEXTUAL_CHIPS[currentPage] || CONTEXTUAL_CHIPS.overview;

  return (
    <>
      {/* Tombol Melayang Bulat di Kanan Bawah */}
      {!isOpen && (
        <button
          type="button"
          onClick={() => setIsOpen(true)}
          aria-label={`Buka ${BRAND_CONFIG.assistantName}`}
          className="fixed bottom-5 right-5 z-50 flex h-14 w-14 items-center justify-center rounded-full bg-teal-600 text-white shadow-lg transition-transform hover:scale-105 hover:bg-teal-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:ring-offset-2 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400"
        >
          <MessageCircle className="h-6 w-6" />
        </button>
      )}

      {/* Panel Chat */}
      {isOpen && (
        <section
          aria-label={BRAND_CONFIG.assistantName}
          className="fixed inset-0 z-50 flex flex-col bg-white dark:bg-slate-900 sm:inset-auto sm:bottom-5 sm:right-5 sm:h-[600px] sm:max-h-[85vh] sm:w-[390px] sm:rounded-2xl sm:border sm:border-slate-200 sm:shadow-2xl dark:sm:border-slate-800"
        >
          {/* Header Panel */}
          <header className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <div className="flex items-center gap-2.5">
              <BrandLogo compact size="sm" />
              <div>
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  {BRAND_CONFIG.assistantName}
                </h2>
                <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                  <span
                    className={cn(
                      "h-2 w-2 rounded-full",
                      chatStatus.online ? "bg-emerald-500" : "bg-amber-500"
                    )}
                  />
                  <span>
                    Online · {chatStatus.mode === "llm" ? "AI Aktif" : "Mode FAQ/Aturan"}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={handleClear}
                title="Hapus percakapan"
                aria-label="Hapus riwayat percakapan"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
              >
                <Trash2 className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setIsOpen(false)}
                title="Perkecil"
                aria-label="Tutup panel asisten"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
              >
                <Minimize2 className="hidden h-4 w-4 sm:block" />
                <X className="h-4 w-4 sm:hidden" />
              </button>
            </div>
          </header>

          {/* Area Pesan */}
          <div className="flex-1 space-y-3 overflow-y-auto px-4 py-4">
            {messages.length === 0 && (
              <div className="space-y-3">
                <div className="rounded-2xl rounded-tl-sm bg-slate-100 p-3.5 text-xs leading-relaxed text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                  <p className="flex items-center gap-1.5 font-semibold text-slate-900 dark:text-white">
                    <Sparkles className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
                    Halo! Saya {BRAND_CONFIG.assistantName}.
                  </p>
                  <p className="mt-1">
                    Saya dapat membantu menjelaskan hasil prediksi, simulasi{" "}
                    <em>what-if</em>, mengisi formulir otomatis dari cerita Anda, hingga
                    menjawab pertanyaan data & model.
                  </p>
                </div>

                <div className="space-y-1.5">
                  <p className="text-[11px] font-medium text-slate-400">
                    Saran pertanyaan sesuai halaman ini:
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {chips.map((chip) => (
                      <button
                        key={chip}
                        type="button"
                        onClick={() => sendMessage(chip)}
                        className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-left text-[11px] font-medium text-slate-700 transition-colors hover:border-teal-500 hover:bg-teal-50 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-teal-500 dark:hover:bg-teal-950/40"
                      >
                        {chip}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {messages.map((msg) => {
              const isUser = msg.role === "user";
              return (
                <div
                  key={msg.id}
                  className={cn("flex flex-col", isUser ? "items-end" : "items-start")}
                >
                  <div
                    className={cn(
                      "max-w-[88%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed",
                      isUser
                        ? "rounded-tr-sm bg-teal-600 text-white dark:bg-teal-500 dark:text-slate-950"
                        : "rounded-tl-sm bg-slate-100 text-slate-800 dark:bg-slate-800 dark:text-slate-100"
                    )}
                  >
                    {isUser ? (
                      <p className="whitespace-pre-wrap">{msg.content}</p>
                    ) : msg.content ? (
                      <div className="prose prose-xs max-w-none prose-p:my-1 prose-ul:my-1 prose-li:my-0.5 dark:prose-invert">
                        <ReactMarkdown>{msg.content}</ReactMarkdown>
                      </div>
                    ) : (
                      <div className="flex items-center gap-1.5 py-1 text-slate-400">
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400" />
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:120ms]" />
                        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400 [animation-delay:240ms]" />
                      </div>
                    )}

                    {!isUser && (
                      <RichActionCards actions={msg.actions} onNavigate={onNavigate} />
                    )}
                  </div>

                  {!isUser && msg.content && !streaming && (
                    <button
                      type="button"
                      onClick={() => handleCopy(msg.id, msg.content)}
                      aria-label="Salin jawaban"
                      className="mt-1 inline-flex items-center gap-1 px-1 text-[10px] text-slate-400 hover:text-slate-600 dark:hover:text-slate-200"
                    >
                      {copiedId === msg.id ? (
                        <>
                          <Check className="h-3 w-3 text-emerald-500" /> Tersalin
                        </>
                      ) : (
                        <>
                          <Copy className="h-3 w-3" /> Salin
                        </>
                      )}
                    </button>
                  )}
                </div>
              );
            })}

            {errorMsg && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
                <p>{errorMsg}</p>
                {lastFailedMessage && (
                  <button
                    type="button"
                    onClick={() => sendMessage(lastFailedMessage)}
                    className="mt-2 inline-flex items-center gap-1 font-semibold underline"
                  >
                    <RefreshCw className="h-3 w-3" /> Coba lagi
                  </button>
                )}
              </div>
            )}

            <div ref={listEndRef} />
          </div>

          {/* Chip Saran Cepat Saat Ada Percakapan */}
          {messages.length > 0 && !streaming && (
            <div className="flex gap-1.5 overflow-x-auto border-t border-slate-100 px-3 py-2 dark:border-slate-800">
              {chips.slice(0, 3).map((chip) => (
                <button
                  key={chip}
                  type="button"
                  onClick={() => sendMessage(chip)}
                  className="shrink-0 rounded-full border border-slate-200 px-2.5 py-1 text-[10px] font-medium text-slate-600 hover:border-teal-500 hover:text-teal-700 dark:border-slate-700 dark:text-slate-300"
                >
                  {chip}
                </button>
              ))}
            </div>
          )}

          {/* Input Teks */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage(input);
            }}
            className="border-t border-slate-200 p-3 dark:border-slate-800"
          >
            <div className="flex items-end gap-2">
              <textarea
                ref={inputRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage(input);
                  }
                }}
                placeholder="Tanya hasil, what-if, atau isi formulir..."
                aria-label="Ketik pesan ke StrokeSight Assistant"
                className="max-h-24 flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs focus:border-teal-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:focus:bg-slate-900"
              />
              <button
                type="submit"
                disabled={!input.trim() || streaming}
                aria-label="Kirim pesan"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-teal-600 text-white transition-colors hover:bg-teal-700 disabled:bg-teal-600/40 dark:bg-teal-500 dark:text-slate-950"
              >
                <Send className="h-4 w-4" />
              </button>
            </div>
            <p className="mt-1.5 text-center text-[10px] text-slate-400">
              Asisten AI bukan pengganti tenaga medis.
            </p>
          </form>
        </section>
      )}
    </>
  );
}
