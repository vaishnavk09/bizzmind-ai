import { useEffect, useMemo, useState } from "react";
import type { DashboardData, Lang } from "./types";
import { translator } from "./i18n";
import Landing from "./components/Landing";
import Sidebar, { type Page } from "./components/Sidebar";
import Dashboard from "./components/Dashboard";
import Chat from "./components/Chat";
import Alerts from "./components/Alerts";
import Report from "./components/Report";

export default function App() {
  const [lang, setLang] = useState<Lang>("en");
  const [data, setData] = useState<DashboardData | null>(null);
  const [page, setPage] = useState<Page>("dashboard");
  const [alertCount, setAlertCount] = useState(0);

  const t = useMemo(() => translator(lang), [lang]);

  // Switch heading/body fonts to Devanagari at the document root for Hindi.
  useEffect(() => {
    document.documentElement.lang = lang;
    document.body.classList.toggle("lang-hi", lang === "hi");
  }, [lang]);

  function reset() {
    setData(null);
    setPage("dashboard");
    setAlertCount(0);
  }

  if (!data || !data.session_id) {
    return <Landing lang={lang} onLang={setLang} t={t} onReady={setData} />;
  }

  const sessionId = data.session_id;

  return (
    <div className="shell">
      <Sidebar
        page={page}
        onPage={setPage}
        lang={lang}
        onLang={setLang}
        t={t}
        alertCount={alertCount}
        onReset={reset}
      />
      <main className="main">
        <div className="main-inner">
          {page === "dashboard" && <Dashboard data={data} lang={lang} t={t} />}
          {page === "chat" && <Chat sessionId={sessionId} lang={lang} t={t} />}
          {page === "alerts" && (
            <Alerts sessionId={sessionId} lang={lang} t={t} onCount={setAlertCount} />
          )}
          {page === "report" && <Report sessionId={sessionId} lang={lang} t={t} />}
        </div>
      </main>
    </div>
  );
}
