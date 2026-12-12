"""Load the 9 Olist CSVs into a local SQLite database and run queries against it."""
from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "olist.db"

# CSV file name -> table name
TABLES = {
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_customers_dataset.csv": "customers",
    "olist_sellers_dataset.csv": "sellers",
    "olist_products_dataset.csv": "products",
    "olist_geolocation_dataset.csv": "geolocation",
    "product_category_name_translation.csv": "category_translation",
}


def build_database(db_path: Path = DB_PATH) -> None:
    """Create (or replace) the SQLite database from the raw CSVs."""
    missing = [f for f in TABLES if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing CSVs in {DATA_DIR}: {missing}")
    with sqlite3.connect(db_path) as con:
        for csv_name, table in TABLES.items():
            df = pd.read_csv(DATA_DIR / csv_name)
            df.to_sql(table, con, if_exists="replace", index=False)
            print(f"{table:<22} {len(df):>9,} rows")
    create_views(db_path)


def create_views(db_path: Path = DB_PATH) -> None:
    """Create the order-level views defined in sql/00_views.sql."""
    with sqlite3.connect(db_path) as con:
        con.executescript((ROOT / "sql" / "00_views.sql").read_text(encoding="utf-8"))
    print("views created")


def query(sql: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Run a SQL string and return a DataFrame."""
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(sql, con)


def run_sql_file(name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Run a query stored in sql/<name>.sql."""
    return query((ROOT / "sql" / f"{name}.sql").read_text(encoding="utf-8"), db_path)


if __name__ == "__main__":
    build_database()
