import { useCallback, useEffect, useState } from "react";
import type { AlertsData, Lang } from "../types";
import { getAlerts } from "../api";

interface Props {
  sessionId: string;
  lang: Lang;
  t: (key: string) => string;
  onCount: (n: number) => void;
}

export default function Alerts({ sessionId, lang, t, onCount }: Props) {
  const [data, setData] = useState<AlertsData | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await getAlerts(sessionId, lang);
      setData(res);
      onCount(res.anomalies.length + res.restock.length);
    } catch (e) {
      setError(e instanceof Error ? e.message : t("common.error"));
    } finally {
      setBusy(false);
    }
  }, [sessionId, lang, onCount, t]);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div>
      <div className="page-head" style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end" }}>
        <div>
          <h2>{t("alerts.title")}</h2>
          <p>{t("alerts.subtitle")}</p>
        </div>
        <button className="ghost-btn" onClick={load} disabled={busy}>
          {t("alerts.refresh")}
        </button>
      </div>

      {error && <div className="banner error">{error}</div>}
      {busy && !data && (
        <p className="alert-empty">
          <span className="spinner dark" />
          {t("alerts.loading")}
        </p>
      )}

      {data && (
        <div className="alert-cols">
          <div className="card">
            <h3>{t("alerts.anomalies")}</h3>
            <AlertColumn lines={data.anomalies} empty={t("alerts.none")} />
          </div>
          <div className="card">
            <h3>{t("alerts.restock")}</h3>
            <AlertColumn lines={data.restock} empty={t("alerts.none")} />
          </div>
        </div>
      )}
    </div>
  );
}

function AlertColumn({
  lines,
  empty,
}: {
  lines: AlertsData["anomalies"];
  empty: string;
}) {
  if (lines.length === 0) return <p className="alert-empty">{empty}</p>;
  return (
    <div className="alert-list">
      {lines.map((a, i) => (
        <div className={`alert ${a.severity}`} key={i}>
          <span className="dot" />
          <span>{a.text}</span>
        </div>
      ))}
    </div>
  );
}
