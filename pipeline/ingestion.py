import logging
import os
import re

import pandas as pd

logger = logging.getLogger(__name__)

# Cap how many rows get embedded for RAG. One chunk per transaction does not
# scale (embedding memory + FAISS build time) and was a source of memory spikes
# on large datasets; the most recent rows are the most useful for semantic
# questions, and exact aggregates come from the deterministic tools anyway.
MAX_RAG_ROWS = int(os.environ.get("MAX_RAG_ROWS", "1500"))

# Canonical columns the whole pipeline (features, charts, tools) works with.
# Only `date` plus either (quantity_sold + unit_price) or revenue must come from
# the user's file; the rest are filled with "Unknown" when absent.
REQUIRED_COLUMNS = [
    "date", "product", "quantity_sold", "unit_price",
    "customer_id", "category", "payment_mode",
]
OPTIONAL_COLUMNS = ["product", "customer_id", "category", "payment_mode"]

# Fields a row cannot be useful without. Rows missing any of these are dropped;
# other nulls are filled rather than discarding the whole row.
_ESSENTIAL_FIELDS = ["date", "quantity_sold", "unit_price"]

# Alternative header names (already normalised: lowercase, snake_case) that map
# to each canonical column. First match in the file wins.
COLUMN_ALIASES = {
    "date": [
        "date", "order_date", "invoice_date", "sale_date", "sales_date",
        "transaction_date", "txn_date", "bill_date", "purchase_date", "created_at",
        "timestamp", "datetime",
    ],
    "product": [
        "product", "product_name", "item", "item_name", "sku", "product_title",
        "description", "item_description", "article", "name",
    ],
    "quantity_sold": [
        "quantity_sold", "quantity", "qty", "units", "units_sold", "qty_sold",
        "no_of_units", "count", "pcs", "pieces",
    ],
    "unit_price": [
        "unit_price", "price", "rate", "price_per_unit", "unit_cost", "selling_price",
        "mrp", "sale_price", "item_price", "unitprice",
    ],
    "revenue": [
        "revenue", "amount", "total", "total_amount", "sales", "sales_amount",
        "net_amount", "line_total", "total_price", "bill_amount", "value",
    ],
    "customer_id": [
        "customer_id", "customer", "customer_name", "cust_id", "client",
        "client_id", "buyer", "customer_code", "user_id",
    ],
    "category": [
        "category", "product_category", "item_category", "type", "segment",
        "department", "group", "product_type",
    ],
    "payment_mode": [
        "payment_mode", "payment_method", "payment", "payment_type", "mode",
        "pay_mode", "tender", "tender_type", "mode_of_payment",
    ],
}


def _normalise_header(name) -> str:
    """'Unit Price (₹)' -> 'unit_price'; ' Order-Date ' -> 'order_date'."""
    s = str(name).strip().lower()
    s = re.sub(r"\(.*?\)", "", s)          # drop "(₹)", "(INR)" etc.
    s = re.sub(r"[^a-z0-9]+", "_", s)      # spaces, dashes, dots -> _
    return s.strip("_")


def _to_number(series: pd.Series) -> pd.Series:
    """Parse numbers that may contain currency symbols or thousands separators."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned.replace("", None), errors="coerce")


class DataIngestionPipeline:
    """
    Handles loading, cleaning, and preprocessing of sales CSV data.
    """
    def __init__(self):
        pass

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """
        Loads a CSV. Raises ValueError with a clear, user-facing message on a
        malformed or empty file.
        """
        try:
            df = pd.read_csv(filepath)
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded CSV is empty.")
        except Exception as e:
            raise ValueError(f"Could not read the CSV file: {e}")
        if df.empty:
            raise ValueError("The uploaded CSV has no rows.")
        return df

    def map_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename the user's headers to canonical names. Matching ignores case,
        spacing and punctuation, and accepts common aliases (qty, price,
        order_date, ...). Columns that match nothing are kept untouched.
        """
        normalised = {col: _normalise_header(col) for col in df.columns}
        rename, used = {}, set()
        for canonical, aliases in COLUMN_ALIASES.items():
            for alias in aliases:
                match = next(
                    (orig for orig, norm in normalised.items()
                     if norm == alias and orig not in used),
                    None,
                )
                if match is not None:
                    rename[match] = canonical
                    used.add(match)
                    break
        # Don't let an unmatched column collide with a canonical name.
        df = df.drop(columns=[c for c in df.columns
                              if c not in rename and c in rename.values()])
        mapped = {orig: new for orig, new in rename.items() if orig != new}
        if mapped:
            logger.info("Mapped columns: %s", mapped)
        return df.rename(columns=rename)

    def validate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure the essential columns exist (after mapping), with a clear error
        if not: a date, plus either quantity + unit price or a revenue/amount.
        """
        has_qty_price = "quantity_sold" in df.columns and "unit_price" in df.columns
        problems = []
        if "date" not in df.columns:
            problems.append("a date column (e.g. date, order_date, invoice_date)")
        if not has_qty_price and "revenue" not in df.columns:
            problems.append(
                "either quantity + unit price columns (e.g. qty, price) "
                "or a total amount column (e.g. revenue, amount, total)"
            )
        if problems:
            raise ValueError(
                "Your CSV needs " + " and ".join(problems) + ". "
                f"Columns found: {', '.join(map(str, df.columns))}."
            )
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map headers, validate schema, parse types, and clean nulls column-aware:
        drop a row only when an *essential* field (date / quantity / price) is
        missing or unparseable; fill other nulls instead of discarding the row.
        """
        df = self.map_columns(df)
        self.validate_columns(df)
        df = df.copy()

        # Type coercion — bad values become NaN/NaT rather than raising.
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        if 'revenue' in df.columns:
            df['revenue'] = _to_number(df['revenue'])
        if 'quantity_sold' in df.columns and 'unit_price' in df.columns:
            df['quantity_sold'] = _to_number(df['quantity_sold'])
            df['unit_price'] = _to_number(df['unit_price'])
        elif 'quantity_sold' in df.columns:
            # Quantity + total: derive the unit price.
            df['quantity_sold'] = _to_number(df['quantity_sold'])
            df['unit_price'] = df['revenue'] / df['quantity_sold'].where(df['quantity_sold'] != 0)
        else:
            # Only a total amount per row: treat each row as one unit.
            if 'unit_price' in df.columns:
                df['unit_price'] = _to_number(df['unit_price'])
                df['quantity_sold'] = df['revenue'] / df['unit_price'].where(df['unit_price'] != 0)
            else:
                df['quantity_sold'] = 1
                df['unit_price'] = df['revenue']

        # Fill in optional columns the file doesn't have.
        for col in OPTIONAL_COLUMNS:
            if col not in df.columns:
                df[col] = "Unknown"

        # Drop only rows missing an essential field; keep the rest.
        before = len(df)
        df = df.dropna(subset=_ESSENTIAL_FIELDS)
        dropped = before - len(df)
        if dropped:
            logger.info("Dropped %d row(s) missing essential fields (of %d).", dropped, before)

        if df.empty:
            raise ValueError(
                "No usable rows after cleaning — check that date, quantity_sold "
                "and unit_price are filled and valid."
            )

        # Fill non-essential categorical nulls rather than dropping the row.
        for col in ["product", "customer_id", "category", "payment_mode"]:
            df[col] = df[col].fillna("Unknown")

        return df

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds day_of_week, week_number, month_name, is_weekend, and revenue.
        """
        if 'date' in df.columns:
            df['day_of_week'] = df['date'].dt.day_name()
            df['week_number'] = df['date'].dt.isocalendar().week
            df['month_name'] = df['date'].dt.month_name()
            df['is_weekend'] = df['date'].dt.dayofweek >= 5

        if 'quantity_sold' in df.columns and 'unit_price' in df.columns:
            computed = df['quantity_sold'] * df['unit_price']
            if 'revenue' not in df.columns:
                df['revenue'] = computed
            else:
                # Keep the file's own totals; fill gaps from qty * price.
                df['revenue'] = df['revenue'].fillna(computed)

        return df

    def get_summary_stats(self, df: pd.DataFrame) -> dict:
        """
        Returns summary metrics: total_revenue, total_orders, unique_customers, 
        unique_products, date_range, top_product, top_category.
        """
        total_revenue = df['revenue'].sum() if 'revenue' in df.columns else 0
        total_orders = len(df)
        unique_customers = df['customer_id'].nunique() if 'customer_id' in df.columns else 0
        unique_products = df['product'].nunique() if 'product' in df.columns else 0
        
        date_range = "Unknown"
        if 'date' in df.columns and not df['date'].empty:
            date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
            
        top_product = df.groupby('product')['revenue'].sum().idxmax() if 'product' in df.columns and 'revenue' in df.columns else "None"
        top_category = df.groupby('category')['revenue'].sum().idxmax() if 'category' in df.columns and 'revenue' in df.columns else "None"

        return {
            "total_revenue": total_revenue,
            "total_orders": total_orders,
            "unique_customers": unique_customers,
            "unique_products": unique_products,
            "date_range": date_range,
            "top_product": top_product,
            "top_category": top_category
        }

    def to_text_chunks(self, df: pd.DataFrame) -> list:
        """
        Converts rows to text chunks for FAISS indexing.
        Format: 'On {date}, {customer_id} bought {qty} units of {product} ({category}) for ₹{revenue} via {payment_mode}'

        Only the most recent MAX_RAG_ROWS rows are embedded, to bound memory and
        index-build time on large datasets.
        """
        if len(df) > MAX_RAG_ROWS and "date" in df.columns:
            df = df.sort_values("date").tail(MAX_RAG_ROWS)
            logger.info("RAG chunks capped to most recent %d rows.", MAX_RAG_ROWS)

        chunks = []
        for _, row in df.iterrows():
            date_str = row['date'].strftime('%Y-%m-%d') if pd.notnull(row.get('date')) else 'Unknown date'
            chunk = (
                f"On {date_str}, {row.get('customer_id', 'Unknown')} bought "
                f"{row.get('quantity_sold', 0)} units of {row.get('product', 'Unknown')} "
                f"({row.get('category', 'Unknown')}) for ₹{row.get('revenue', 0)} "
                f"via {row.get('payment_mode', 'Unknown')}"
            )
            chunks.append(chunk)
        return chunks

if __name__ == "__main__":
    # Test block
    pipeline = DataIngestionPipeline()
    import os
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "mock_store.csv")
    if os.path.exists(csv_path):
        df = pipeline.load_csv(csv_path)
        df = pipeline.clean_data(df)
        df = pipeline.add_features(df)
        stats = pipeline.get_summary_stats(df)
        print("Summary Stats:", stats)
        chunks = pipeline.to_text_chunks(df)
        print("First 3 chunks:")
        for c in chunks[:3]:
            print(c)
    else:
        print("CSV not found. Generate it first.")
