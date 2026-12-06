import { useState } from "react";
import type { Lang } from "../types";
import { downloadReport } from "../api";

interface Props {
  sessionId: string;
  lang: Lang;
  t: (key: string) => string;
}

export default function Report({ sessionId, t }: Props) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function generate() {
    setBusy(true);
    setDone(false);
    setError(null);
    try {
      await downloadReport(sessionId);
      setDone(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("common.error"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="page-head">
        <h2>{t("report.title")}</h2>
        <p>{t("report.subtitle")}</p>
      </div>

      <div className="card" style={{ maxWidth: 520 }}>
        {error && <div className="banner error">{error}</div>}
        {done && !error && <div className="banner ok">{t("report.done")}</div>}
        <button className="btn" onClick={generate} disabled={busy}>
          {busy ? <span className="spinner" /> : null}
          {busy ? t("report.generating") : t("report.generate")}
        </button>
      </div>
    </div>
  );
}
