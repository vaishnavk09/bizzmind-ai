import type { Lang } from "../types";
import LangToggle from "./LangToggle";

export type Page = "dashboard" | "chat" | "alerts" | "report";

interface Props {
  page: Page;
  onPage: (p: Page) => void;
  lang: Lang;
  onLang: (l: Lang) => void;
  t: (key: string) => string;
  alertCount: number;
  onReset: () => void;
}

const NAV: { id: Page; key: string }[] = [
  { id: "dashboard", key: "nav.dashboard" },
  { id: "chat", key: "nav.chat" },
  { id: "alerts", key: "nav.alerts" },
  { id: "report", key: "nav.report" },
];

export default function Sidebar({
  page,
  onPage,
  lang,
  onLang,
  t,
  alertCount,
  onReset,
}: Props) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="mark">
          <div className="glyph" aria-hidden />
          <h1>{t("app.name")}</h1>
        </div>
        <p className="tagline">{t("app.tagline")}</p>
      </div>

      <nav className="nav">
        {NAV.map((item) => (
          <button
            key={item.id}
            className={page === item.id ? "active" : ""}
            onClick={() => onPage(item.id)}
          >
            <span>{t(item.key)}</span>
            {item.id === "alerts" && alertCount > 0 && (
              <span className="count tnum">{alertCount}</span>
            )}
          </button>
        ))}
      </nav>

      <div className="side-group">
        <span className="side-label">{t("lang.label")}</span>
        <LangToggle lang={lang} onChange={onLang} t={t} />
        <button className="ghost-btn" onClick={onReset}>
          {t("common.changeData")}
        </button>
      </div>
    </aside>
  );
}
