import type { Lang } from "./types";

const locale = (lang: Lang) => (lang === "hi" ? "hi-IN" : "en-IN");

export function rupees(value: number, lang: Lang): string {
  return new Intl.NumberFormat(locale(lang), {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value);
}

export function count(value: number, lang: Lang): string {
  return new Intl.NumberFormat(locale(lang)).format(value);
}

export function compactRupees(value: number, lang: Lang): string {
  return new Intl.NumberFormat(locale(lang), {
    style: "currency",
    currency: "INR",
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(value);
}

// Chart palette — muted, earthy, works in light mode and reads as one system.
export const PALETTE = [
  "#1f5c43",
  "#7a9b76",
  "#b0603a",
  "#b8902a",
  "#4a5568",
  "#9a8b6f",
];
