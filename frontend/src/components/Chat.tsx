import { useEffect, useRef, useState } from "react";
import type { ChatMessage, Lang } from "../types";
import { sendChat } from "../api";

interface Props {
  sessionId: string;
  lang: Lang;
  t: (key: string) => string;
}

export default function Chat({ sessionId, lang, t }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const streamRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    streamRef.current?.scrollTo({
      top: streamRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, busy]);

  async function ask(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", content: question }]);
    setBusy(true);
    try {
      const res = await sendChat(sessionId, question, lang);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: res.answer, trace: res.trace },
      ]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: e instanceof Error ? e.message : t("common.error"),
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask(input);
    }
  }

  const suggestions = [t("chat.suggest1"), t("chat.suggest2"), t("chat.suggest3")];

  return (
    <div>
      <div className="page-head">
        <h2>{t("chat.title")}</h2>
        <p>{t("chat.subtitle")}</p>
      </div>

      <div className="chat">
        <div className="chat-stream" ref={streamRef}>
          {messages.length === 0 && !busy && (
            <div className="chat-empty">
              <p>{t("chat.empty")}</p>
              <div className="suggest-row">
                {suggestions.map((s) => (
                  <button key={s} onClick={() => ask(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <Message key={i} msg={m} t={t} />
          ))}

          {busy && (
            <div className="msg assistant">
              <div className="bubble">
                <span className="spinner dark" />
                {t("chat.thinking")}
              </div>
            </div>
          )}
        </div>

        <div className="composer">
          <textarea
            rows={1}
            value={input}
            placeholder={t("chat.placeholder")}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <button className="btn" disabled={busy || !input.trim()} onClick={() => ask(input)}>
            {t("chat.send")}
          </button>
        </div>
      </div>
    </div>
  );
}

function Message({ msg, t }: { msg: ChatMessage; t: (k: string) => string }) {
  const [main, action] = splitAction(msg.content);
  return (
    <div className={`msg ${msg.role}`}>
      <div className="bubble">
        {main}
        {action && <span className="action">{action}</span>}
      </div>
      {msg.trace && msg.trace.length > 0 && (
        <details className="trace">
          <summary>
            {t("chat.tools")} ({msg.trace.length})
          </summary>
          {msg.trace.map((s, i) => (
            <div className="step" key={i}>
              <code>{s.tool}</code>
              <div className="out">{s.output}</div>
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

// Pull a trailing "→ Action:" line out so it can be styled distinctly.
function splitAction(text: string): [string, string | null] {
  const idx = text.indexOf("→");
  if (idx === -1) return [text.trim(), null];
  return [text.slice(0, idx).trim(), text.slice(idx).trim()];
}
