import type { Lang } from "../types";

interface Props {
  lang: Lang;
  onChange: (lang: Lang) => void;
  t: (key: string) => string;
}

export default function LangToggle({ lang, onChange, t }: Props) {
  return (
    <div className="lang-toggle" role="group" aria-label={t("lang.label")}>
      <button
        className={lang === "en" ? "active" : ""}
        onClick={() => onChange("en")}
      >
        {t("lang.en")}
      </button>
      <button
        className={lang === "hi" ? "active" : ""}
        onClick={() => onChange("hi")}
      >
        {t("lang.hi")}
      </button>
    </div>
  );
}
