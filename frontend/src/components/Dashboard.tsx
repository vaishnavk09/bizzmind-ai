import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import type { DashboardData, Lang } from "../types";
import { rupees, count, compactRupees, PALETTE } from "../format";

interface Props {
  data: DashboardData;
  lang: Lang;
  t: (key: string) => string;
}

export default function Dashboard({ data, lang, t }: Props) {
  const { metrics, charts } = data;

  const axisY = (v: number) => compactRupees(v, lang);
  const tip = (v: number | string) =>
    typeof v === "number" ? rupees(v, lang) : v;

  const tooltipStyle = {
    background: "var(--surface)",
    border: "1px solid var(--line-strong)",
    borderRadius: 9,
    fontSize: 13,
    fontFamily: "var(--sans)",
    boxShadow: "var(--shadow)",
    color: "var(--ink)",
  } as const;

  return (
    <div>
      <div className="page-head">
        <h2>{t("dash.overview")}</h2>
        <div className="range">
          <b>{t("dash.range")}:</b> <span className="tnum">{metrics.date_range}</span>
        </div>
      </div>

      <div className="metric-grid">
        <Metric k={t("metric.revenue")} v={rupees(metrics.total_revenue, lang)} />
        <Metric k={t("metric.orders")} v={count(metrics.total_orders, lang)} />
        <Metric k={t("metric.customers")} v={count(metrics.unique_customers, lang)} />
        <Metric k={t("metric.products")} v={count(metrics.unique_products, lang)} />
        <Metric k={t("metric.topProduct")} v={metrics.top_product} wide />
        <Metric k={t("metric.topCategory")} v={metrics.top_category} wide />
      </div>

      <div className="chart-grid">
        <div className="card span-2">
          <h3>{t("chart.revenueTrend")}</h3>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={charts.revenue_trend} margin={{ left: 8, right: 12, top: 6 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={32} />
              <YAxis tickFormatter={axisY} tickLine={false} axisLine={false} width={64} />
              <Tooltip
                contentStyle={tooltipStyle}
                formatter={(v) => tip(v as number)}
                cursor={{ stroke: "var(--line-strong)" }}
              />
              <Line
                type="monotone"
                dataKey="value"
                stroke={PALETTE[0]}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <h3>{t("chart.revenueByDay")}</h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={charts.revenue_by_day} margin={{ left: 8, right: 8, top: 6 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} tickFormatter={(d) => String(d).slice(0, 3)} />
              <YAxis tickFormatter={axisY} tickLine={false} axisLine={false} width={56} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => tip(v as number)} cursor={{ fill: "var(--surface-sunk)" }} />
              <Bar dataKey="value" fill={PALETTE[0]} radius={[5, 5, 0, 0]} maxBarSize={38} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <h3>{t("chart.paymentSplit")}</h3>
          <ResponsiveContainer width="100%" height={240}>
            <PieChart>
              <Pie
                data={charts.payment_split}
                dataKey="value"
                nameKey="label"
                innerRadius={52}
                outerRadius={82}
                paddingAngle={2}
                stroke="var(--surface)"
                strokeWidth={2}
              >
                {charts.payment_split.map((_, i) => (
                  <Cell key={i} fill={PALETTE[i % PALETTE.length]} />
                ))}
              </Pie>
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => tip(v as number)} />
            </PieChart>
          </ResponsiveContainer>
          <Legend items={charts.payment_split.map((p) => p.label)} />
        </div>

        <div className="card">
          <h3>{t("chart.topProducts")}</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart
              data={charts.top_products}
              layout="vertical"
              margin={{ left: 8, right: 16, top: 4 }}
            >
              <CartesianGrid stroke="var(--line)" horizontal={false} />
              <XAxis type="number" tickFormatter={axisY} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="label" width={92} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => tip(v as number)} cursor={{ fill: "var(--surface-sunk)" }} />
              <Bar dataKey="value" fill={PALETTE[1]} radius={[0, 5, 5, 0]} maxBarSize={20} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <h3>{t("chart.categoryPerf")}</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={charts.category_performance} margin={{ left: 8, right: 8, top: 4 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="label" tickLine={false} axisLine={false} interval={0} angle={-18} textAnchor="end" height={60} />
              <YAxis tickFormatter={axisY} tickLine={false} axisLine={false} width={56} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => tip(v as number)} cursor={{ fill: "var(--surface-sunk)" }} />
              <Bar dataKey="value" radius={[5, 5, 0, 0]} maxBarSize={44}>
                {charts.category_performance.map((_, i) => (
                  <Cell key={i} fill={PALETTE[i % PALETTE.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

function Metric({ k, v, wide }: { k: string; v: string; wide?: boolean }) {
  return (
    <div className={wide ? "metric wide" : "metric"}>
      <div className="k">{k}</div>
      <div className="v tnum">{v}</div>
    </div>
  );
}

function Legend({ items }: { items: string[] }) {
  return (
    <div
      style={{
        display: "flex",
        flexWrap: "wrap",
        gap: "10px 16px",
        justifyContent: "center",
        marginTop: 10,
        fontSize: 12.5,
        color: "var(--muted)",
      }}
    >
      {items.map((label, i) => (
        <span key={label} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: 2,
              background: PALETTE[i % PALETTE.length],
            }}
          />
          {label}
        </span>
      ))}
    </div>
  );
}
