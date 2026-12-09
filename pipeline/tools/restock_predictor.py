from langchain.tools import tool
import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.tools.base import ToolContext


def predict_restock_structured(df: pd.DataFrame, product_name: str = "all") -> list[dict]:
    """Return restock estimates as structured records: [{"severity", "text", "days_left"}].

    Severity is derived here from days-until-stockout, so callers never guess it
    from display text. For 'all', only urgent/soon items are returned; a healthy
    item is included only when that specific product was requested.
    """
    df = df.copy()
    specific = product_name.lower() != "all"
    if specific:
        df = df[df["product"].str.lower() == product_name.lower()]
        if df.empty:
            return []

    predictions: list[dict] = []
    for product in df["product"].unique():
        prod = df[df["product"] == product]

        days_active = (prod["date"].max() - prod["date"].min()).days or 1
        avg_daily = prod["quantity_sold"].sum() / days_active

        weekly = prod.groupby(pd.Grouper(key="date", freq="W"))["quantity_sold"].sum()
        max_weekly = weekly.max()

        cutoff = prod["date"].max() - pd.Timedelta(days=7)
        recent = prod[prod["date"] >= cutoff]["quantity_sold"].sum()
        estimated_stock = max(0, (max_weekly * 2) - recent)

        days_left = int(estimated_stock / avg_daily) if avg_daily > 0 else 999

        if days_left <= 7:
            predictions.append({"severity": "high", "days_left": days_left,
                                "text": f"{product}: ~{days_left}d left. ⚠️  RESTOCK NOW."})
        elif days_left <= 14:
            predictions.append({"severity": "medium", "days_left": days_left,
                                "text": f"{product}: ~{days_left}d left. Order within a week."})
        elif specific:
            predictions.append({"severity": "low", "days_left": days_left,
                                "text": f"{product}: ~{days_left}d left. Stock is healthy."})

    return predictions


def run_restock_prediction(df: pd.DataFrame, product_name: str) -> str:
    """String form for the agent tool. Session-safe (no module state)."""
    if product_name.lower() != "all":
        if df[df["product"].str.lower() == product_name.lower()].empty:
            return f"No data found for product: {product_name}."
    items = predict_restock_structured(df, product_name)
    return "\n".join(i["text"] for i in items) if items else "No restock urgency detected."


def make_restock_tool(ctx: "ToolContext"):
    """Returns a predict_restock tool bound to the given ToolContext."""

    @tool
    def predict_restock(product_name: str) -> str:
        """
        Estimates days until stockout for a product based on average daily sales velocity.
        Input: product name or 'all'.
        """
        if ctx.df is None or ctx.df.empty:
            return "Error: No data available."
        return run_restock_prediction(ctx.df, product_name)

    return predict_restock
