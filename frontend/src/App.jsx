import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Cpu,
  HeartPulse,
  Info,
  LayoutDashboard,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Sun,
  X,
} from "lucide-react";
import { BRAND_CONFIG } from "./config/brand";
import { EMPTY_FORM_DATA } from "./config/fields";
import { fetchEdaSummary, fetchModelMetrics } from "./lib/api";
import { cn } from "./lib/utils";
import { BrandLogo } from "./components/BrandLogo";
import { ChatbotWidget } from "./components/chatbot/ChatbotWidget";
import { AboutPage } from "./pages/AboutPage";
import { EdaPage } from "./pages/EdaPage";
import { ModelsPage } from "./pages/ModelsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictPage } from "./pages/PredictPage";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "eda", label: "Eksplorasi Data", icon: BarChart3 },
  { id: "models", label: "Performa Model", icon: Cpu },
  { id: "predict", label: "Prediksi Risiko", icon: HeartPulse },
  { id: "about", label: "Tentang", icon: Info },
];

export default function App() {
  const [page, setPage] = useState("overview");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(() => {
    try {
      return localStorage.getItem("strokesight_theme") === "dark";
    } catch {
      return false;
    }
  });

  const [edaSummary, setEdaSummary] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  const [loadingInit, setLoadingInit] = useState(true);

  const [formData, setFormData] = useState({ ...EMPTY_FORM_DATA });
  const [lastPrediction, setLastPrediction] = useState(null);

  const [chatOpen, setChatOpen] = useState(false);
  const [pendingChatPrompt, setPendingChatPrompt] = useState("");

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
    try {
      localStorage.setItem("strokesight_theme", darkMode ? "dark" : "light");
    } catch {
      // Abaikan error storage
    }
  }, [darkMode]);

  useEffect(() => {
    Promise.allSettled([fetchEdaSummary(), fetchModelMetrics()])
      .then(([sumRes, modRes]) => {
        if (sumRes.status === "fulfilled") setEdaSummary(sumRes.value);
        if (modRes.status === "fulfilled") setModelMetrics(modRes.value);
      })
      .finally(() => setLoadingInit(false));
  }, []);

  const handleNavigate = (targetPage) => {
    setPage(targetPage);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleFillFormFromBot = (partialData) => {
    setFormData((prev) => ({ ...prev, ...partialData }));
  };

  const handleAskAssistant = (prompt) => {
    setChatOpen(true);
    setPendingChatPrompt(prompt);
  };

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 md:flex-row">
      {/* Sidebar Desktop Ramping */}
      <aside
        className={cn(
          "hidden shrink-0 flex-col border-r border-slate-200/90 bg-white transition-all duration-200 dark:border-slate-800 dark:bg-slate-900 md:flex",
          sidebarCollapsed ? "w-[74px]" : "w-64"
        )}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-100 px-4 dark:border-slate-800">
          <button
            type="button"
            onClick={() => handleNavigate("overview")}
            className="text-left focus:outline-none"
            aria-label="Kembali ke Overview"
          >
            <BrandLogo compact={sidebarCollapsed} />
          </button>
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            aria-label={sidebarCollapsed ? "Perluas sidebar" : "Ciutkan sidebar"}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-slate-200"
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        </div>

        <nav className="flex-1 space-y-1 p-3" aria-label="Navigasi utama">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigate(item.id)}
                title={sidebarCollapsed ? item.label : undefined}
                className={cn(
                  "flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors",
                  active
                    ? "bg-teal-50 text-teal-700 dark:bg-teal-950/60 dark:text-teal-300"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100",
                  sidebarCollapsed && "justify-center px-2"
                )}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!sidebarCollapsed && <span>{item.label}</span>}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-100 p-3 dark:border-slate-800">
          <button
            type="button"
            onClick={() => setDarkMode((d) => !d)}
            aria-label="Ganti tema gelap atau terang"
            className={cn(
              "flex w-full items-center gap-3 rounded-xl px-3 py-2 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800",
              sidebarCollapsed && "justify-center px-2"
            )}
          >
            {darkMode ? (
              <Sun className="h-4 w-4 shrink-0 text-amber-400" />
            ) : (
              <Moon className="h-4 w-4 shrink-0" />
            )}
            {!sidebarCollapsed && (
              <span>{darkMode ? "Mode Terang" : "Mode Gelap"}</span>
            )}
          </button>
        </div>
      </aside>

      {/* Header Mobile */}
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-200 bg-white/90 px-4 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90 md:hidden">
        <button
          type="button"
          onClick={() => handleNavigate("overview")}
          aria-label="Beranda StrokeSight"
        >
          <BrandLogo size="sm" />
        </button>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setDarkMode((d) => !d)}
            aria-label="Ganti tema"
            className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen((o) => !o)}
            aria-label="Buka menu navigasi"
            className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </header>

      {/* Drawer Navigasi Mobile */}
      {mobileMenuOpen && (
        <nav className="border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900 md:hidden">
          <div className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = page === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  className={cn(
                    "flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium",
                    active
                      ? "bg-teal-50 text-teal-700 dark:bg-teal-950/60 dark:text-teal-300"
                      : "text-slate-600 dark:text-slate-300"
                  )}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </nav>
      )}

      {/* Konten Utama */}
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          {page === "overview" && (
            <OverviewPage
              summary={edaSummary}
              loading={loadingInit}
              onNavigate={handleNavigate}
            />
          )}
          {page === "eda" && <EdaPage />}
          {page === "models" && (
            <ModelsPage metricsData={modelMetrics} loading={loadingInit} />
          )}
          {page === "predict" && (
            <PredictPage
              formData={formData}
              setFormData={setFormData}
              prediction={lastPrediction}
              setPrediction={setLastPrediction}
              bestModel={modelMetrics?.best_model || "xgb"}
              onAskAssistant={handleAskAssistant}
            />
          )}
          {page === "about" && <AboutPage />}
        </main>

        <footer className="border-t border-slate-200/80 bg-white/70 px-4 py-5 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/50 dark:text-slate-400 sm:px-6 lg:px-8">
          <div className="mx-auto flex max-w-7xl flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
            <p>
              {BRAND_CONFIG.footerText} ·{" "}
              <strong className="font-medium text-slate-700 dark:text-slate-300">
                {BRAND_CONFIG.disclaimerShort}
              </strong>
            </p>
            <p className="text-[11px] text-slate-400 dark:text-slate-500">
              {BRAND_CONFIG.researchTitle}
            </p>
          </div>
        </footer>
      </div>

      {/* Chatbot Tersedia di Semua Halaman */}
      <ChatbotWidget
        isOpen={chatOpen}
        setIsOpen={setChatOpen}
        currentPage={page}
        formData={formData}
        lastPrediction={lastPrediction}
        onFillForm={handleFillFormFromBot}
        onNavigate={handleNavigate}
        pendingPrompt={pendingChatPrompt}
        clearPendingPrompt={() => setPendingChatPrompt("")}
      />
    </div>
  );
}
