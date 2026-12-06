import type {
  DashboardData,
  ChatResponse,
  AlertsData,
  Lang,
} from "./types";

const BASE = "/api";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? detail;
    } catch {
      /* ignore parse errors */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function loadDemo(): Promise<DashboardData> {
  return fetch(`${BASE}/demo`, { method: "POST" }).then(json<DashboardData>);
}

export function uploadCsv(file: File): Promise<DashboardData> {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${BASE}/upload`, { method: "POST", body: form }).then(
    json<DashboardData>
  );
}

export function sendChat(
  sessionId: string,
  message: string,
  language: Lang
): Promise<ChatResponse> {
  return fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message, language }),
  }).then(json<ChatResponse>);
}

export function getAlerts(
  sessionId: string,
  language: Lang
): Promise<AlertsData> {
  return fetch(`${BASE}/alerts/${sessionId}?language=${language}`).then(
    json<AlertsData>
  );
}

export async function downloadReport(sessionId: string): Promise<void> {
  const res = await fetch(`${BASE}/report/${sessionId}`, { method: "POST" });
  if (!res.ok) throw new Error("Report generation failed.");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "bizmind_weekly_report.pdf";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
