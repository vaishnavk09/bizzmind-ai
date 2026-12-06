export type Lang = "en" | "hi";

export interface Metrics {
  total_revenue: number;
  total_orders: number;
  unique_customers: number;
  unique_products: number;
  date_range: string;
  top_product: string;
  top_category: string;
}

export interface Point {
  label: string;
  value: number;
}

export interface Charts {
  revenue_by_day: Point[];
  top_products: Point[];
  revenue_trend: Point[];
  payment_split: Point[];
  category_performance: Point[];
}

export interface DashboardData {
  session_id?: string;
  metrics: Metrics;
  charts: Charts;
}

export interface ToolStep {
  tool: string;
  output: string;
}

export interface ChatResponse {
  answer: string;
  trace: ToolStep[];
}

export interface AlertLine {
  severity: "high" | "medium" | "low";
  text: string;
}

export interface AlertsData {
  anomalies: AlertLine[];
  restock: AlertLine[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  trace?: ToolStep[];
}
