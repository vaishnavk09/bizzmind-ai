import { useRef, useState } from "react";
import type { DashboardData, Lang } from "../types";
import { loadDemo, uploadCsv } from "../api";
import LangToggle from "./LangToggle";

interface Props {
  lang: Lang;
  onLang: (l: Lang) => void;
  t: (key: string) => string;
  onReady: (data: DashboardData) => void;
}

export default function Landing({ lang, onLang, t, onReady }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  async function run(action: () => Promise<DashboardData>) {
    setBusy(true);
    setError(null);
    try {
      onReady(await action());
    } catch (e) {
      setError(e instanceof Error ? e.message : t("common.error"));
      setBusy(false);
    }
  }

  function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) run(() => uploadCsv(file));
  }

  return (
    <div className="landing">
      <div className="landing-toggle">
        <LangToggle lang={lang} onChange={onLang} t={t} />
      </div>

      <div className="landing-card">
        <div className="mark">
          <div className="glyph" aria-hidden />
          <span>{t("app.name")}</span>
        </div>

        <h2>{t("landing.title")}</h2>
        <p className="lead">{t("landing.body")}</p>

        {error && <div className="banner error">{error}</div>}

        <div className="landing-actions">
          <input
            ref={fileRef}
            type="file"
            accept=".csv"
            onChange={onFile}
            style={{ display: "none" }}
          />
          <button
            className="btn"
            disabled={busy}
            onClick={() => fileRef.current?.click()}
          >
            {busy ? <span className="spinner" /> : null}
            {busy ? t("landing.loading") : t("landing.upload")}
          </button>
          <button
            className="ghost-btn"
            disabled={busy}
            onClick={() => run(loadDemo)}
          >
            {t("landing.demo")}
          </button>
        </div>

        <div className="format">{t("landing.format")}</div>
      </div>
    </div>
  );
}
