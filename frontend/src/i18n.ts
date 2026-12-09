import type { Lang } from "./types";

type Dict = Record<string, string>;

const en: Dict = {
  "app.name": "BizMind AI",
  "app.tagline": "Business intelligence for every shop, big or small.",

  "nav.dashboard": "Dashboard",
  "nav.chat": "Assistant",
  "nav.alerts": "Alerts",
  "nav.report": "Report",

  "lang.label": "Language",
  "lang.en": "English",
  "lang.hi": "हिंदी",

  "landing.title": "Understand your shop at a glance.",
  "landing.body":
    "Upload a daily sales CSV, or explore a sample dataset. BizMind reads your numbers and answers questions in plain language.",
  "landing.upload": "Upload sales CSV",
  "landing.demo": "Try sample data",
  "landing.loading": "Preparing your workspace…",
  "landing.format": "Needs a date plus quantity & price (or a total amount). Product, customer, category and payment mode are optional — common column names like Qty, Price, Order Date are recognised.",

  "dash.overview": "Business overview",
  "dash.range": "Period",
  "metric.revenue": "Total revenue",
  "metric.orders": "Total orders",
  "metric.customers": "Unique customers",
  "metric.products": "Products sold",
  "metric.topProduct": "Leading product",
  "metric.topCategory": "Leading category",

  "chart.revenueByDay": "Revenue by day of week",
  "chart.topProducts": "Top products by revenue",
  "chart.revenueTrend": "Revenue over time",
  "chart.paymentSplit": "Payment mode split",
  "chart.categoryPerf": "Category performance",

  "chat.title": "Ask about your business",
  "chat.subtitle":
    "Trends, forecasts, stock, anomalies — ask in your own words.",
  "chat.placeholder": "e.g. Which product sells the most?",
  "chat.send": "Send",
  "chat.thinking": "Analysing…",
  "chat.empty": "Start by asking a question about your sales.",
  "chat.tools": "Tools used",
  "chat.suggest1": "Which product sells the most?",
  "chat.suggest2": "What is unusual about this week?",
  "chat.suggest3": "Forecast next week's revenue.",

  "alerts.title": "Smart alerts",
  "alerts.subtitle": "Signals worth acting on, surfaced from your data.",
  "alerts.anomalies": "Anomaly detection",
  "alerts.restock": "Restock predictions",
  "alerts.refresh": "Refresh",
  "alerts.loading": "Scanning your data…",
  "alerts.none": "Nothing needs your attention right now.",

  "report.title": "Weekly report",
  "report.subtitle":
    "A one-page PDF with key metrics, top products and AI insights.",
  "report.generate": "Generate PDF report",
  "report.generating": "Compiling insights…",
  "report.done": "Report downloaded.",

  "common.changeData": "Change data",
  "common.error": "Something went wrong. Please try again.",
};

const hi: Dict = {
  "app.name": "BizMind AI",
  "app.tagline": "हर दुकान के लिए व्यापार विश्लेषण, छोटी हो या बड़ी।",

  "nav.dashboard": "डैशबोर्ड",
  "nav.chat": "सहायक",
  "nav.alerts": "अलर्ट",
  "nav.report": "रिपोर्ट",

  "lang.label": "भाषा",
  "lang.en": "English",
  "lang.hi": "हिंदी",

  "landing.title": "अपनी दुकान को एक नज़र में समझें।",
  "landing.body":
    "रोज़ की बिक्री की CSV फ़ाइल अपलोड करें, या नमूना डेटा देखें। BizMind आपके आँकड़े पढ़कर सरल भाषा में सवालों के जवाब देता है।",
  "landing.upload": "बिक्री CSV अपलोड करें",
  "landing.demo": "नमूना डेटा आज़माएँ",
  "landing.loading": "आपका कार्यक्षेत्र तैयार हो रहा है…",
  "landing.format": "तारीख और मात्रा व कीमत (या कुल राशि) ज़रूरी है। उत्पाद, ग्राहक, श्रेणी और भुगतान का तरीका वैकल्पिक हैं — Qty, Price, Order Date जैसे आम कॉलम नाम पहचाने जाते हैं।",

  "dash.overview": "व्यापार का विवरण",
  "dash.range": "अवधि",
  "metric.revenue": "कुल आय",
  "metric.orders": "कुल ऑर्डर",
  "metric.customers": "अलग-अलग ग्राहक",
  "metric.products": "बेचे गए उत्पाद",
  "metric.topProduct": "सबसे बड़ा उत्पाद",
  "metric.topCategory": "सबसे बड़ी श्रेणी",

  "chart.revenueByDay": "सप्ताह के दिन के अनुसार आय",
  "chart.topProducts": "आय के अनुसार शीर्ष उत्पाद",
  "chart.revenueTrend": "समय के साथ आय",
  "chart.paymentSplit": "भुगतान माध्यम का बँटवारा",
  "chart.categoryPerf": "श्रेणी का प्रदर्शन",

  "chat.title": "अपने व्यापार के बारे में पूछें",
  "chat.subtitle":
    "रुझान, अनुमान, स्टॉक, असामान्यताएँ — अपने शब्दों में पूछें।",
  "chat.placeholder": "जैसे, सबसे ज़्यादा कौन-सा उत्पाद बिकता है?",
  "chat.send": "भेजें",
  "chat.thinking": "विश्लेषण हो रहा है…",
  "chat.empty": "अपनी बिक्री के बारे में एक सवाल पूछकर शुरू करें।",
  "chat.tools": "उपयोग किए गए साधन",
  "chat.suggest1": "सबसे ज़्यादा कौन-सा उत्पाद बिकता है?",
  "chat.suggest2": "इस सप्ताह में क्या असामान्य है?",
  "chat.suggest3": "अगले सप्ताह की आय का अनुमान लगाएँ।",

  "alerts.title": "स्मार्ट अलर्ट",
  "alerts.subtitle": "आपके डेटा से निकले, ध्यान देने योग्य संकेत।",
  "alerts.anomalies": "असामान्यता की पहचान",
  "alerts.restock": "पुनः स्टॉक के अनुमान",
  "alerts.refresh": "ताज़ा करें",
  "alerts.loading": "आपका डेटा जाँचा जा रहा है…",
  "alerts.none": "अभी कुछ भी ध्यान देने योग्य नहीं है।",

  "report.title": "साप्ताहिक रिपोर्ट",
  "report.subtitle":
    "मुख्य आँकड़ों, शीर्ष उत्पादों और AI अंतर्दृष्टि के साथ एक पृष्ठ की PDF।",
  "report.generate": "PDF रिपोर्ट बनाएँ",
  "report.generating": "अंतर्दृष्टि संकलित हो रही है…",
  "report.done": "रिपोर्ट डाउनलोड हो गई।",

  "common.changeData": "डेटा बदलें",
  "common.error": "कुछ गड़बड़ हो गई। कृपया फिर से कोशिश करें।",
};

const dicts: Record<Lang, Dict> = { en, hi };

export function translator(lang: Lang) {
  return (key: string): string => dicts[lang][key] ?? en[key] ?? key;
}
