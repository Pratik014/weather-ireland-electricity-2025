"""Database connections and save helpers.

PostgreSQL : raw tables, clean tables and the analytics tables
MongoDB    : raw Open-Meteo JSON documents (semi-structured)

Connection strings are never written in the code. They are read from:
  1. a .env file in the project folder (PG_URL=..., MONGO_URI=...), or
  2. environment variables, or
  3. Google Colab Secrets, when running in Colab.
"""

import csv
import os
from io import StringIO

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from team6.utils.paths import cleaned_data_direct, project_root, sql_direct

try:
    from dotenv import load_dotenv
    load_dotenv(project_root / ".env")
except ImportError:  # python-dotenv is optional
    pass

_engine = None
_mongo_client = None


def get_setting(name, required=True):
    """Read a setting from the environment / .env, or from Colab Secrets."""
    value = os.environ.get(name)
    if not value:
        try:
            from google.colab import userdata  # only exists in Colab
            value = userdata.get(name)
        except Exception:
            value = None
    if required and not value:
        raise RuntimeError(f"Setting '{name}' not found. Copy .env.example to .env and fill it in.")
    return value.strip() if value else value


# ---------------------------------------------------------------- PostgreSQL
def get_pg_url():
    """PG_URL with the psycopg2 driver named (works for every SQLAlchemy version)."""
    url = get_setting("PG_URL")
    return make_url(url).set(drivername="postgresql+psycopg2").render_as_string(hide_password=False)


def get_engine():
    """One shared SQLAlchemy engine for PostgreSQL."""
    global _engine
    if _engine is None:
        _engine = create_engine(get_pg_url(), pool_pre_ping=True)
    return _engine


def run_sql(sql):
    """Run SQL that returns no rows (CREATE, DROP, ALTER ...)."""
    with get_engine().begin() as conn:
        conn.execute(text(sql))


def read_sql(query, params=None):
    """Run a SELECT and return a DataFrame."""
    return pd.read_sql(text(query), get_engine(), params=params)


def count_rows(table):
    with get_engine().connect() as conn:
        return conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()


def create_schemas():
    """Create the raw / clean / analytics schemas (sql/create_tables.sql)."""
    sql = (sql_direct / "create_tables.sql").read_text(encoding="utf-8")
    code = "\n".join(l for l in sql.splitlines() if not l.strip().startswith("--"))
    with get_engine().begin() as conn:
        for statement in code.split(";"):
            if statement.strip():
                conn.execute(text(statement))


def save_table(df, schema, table, primary_key=None):
    """Replace schema.table with df.

    The table structure is created by pandas (same as to_sql(if_exists="replace")),
    then the rows are loaded with PostgreSQL COPY, which is much faster than INSERTs
    for large tables. Returns the number of rows stored.
    """
    engine = get_engine()
    df.head(0).to_sql(table, engine, schema=schema, if_exists="replace", index=False)
    buffer = StringIO()
    df.to_csv(buffer, index=False, header=False, quoting=csv.QUOTE_MINIMAL)
    buffer.seek(0)
    columns = ", ".join(f'"{c}"' for c in df.columns)
    with engine.begin() as conn:
        cursor = conn.connection.cursor()
        try:
            cursor.copy_expert(f"COPY {schema}.{table} ({columns}) FROM STDIN WITH (FORMAT CSV)", buffer)
        finally:
            cursor.close()
        if primary_key:
            keys = ", ".join(primary_key) if isinstance(primary_key, (list, tuple)) else primary_key
            conn.execute(text(f"ALTER TABLE {schema}.{table} ADD PRIMARY KEY ({keys})"))
    return count_rows(f"{schema}.{table}")


def save_cleaned_csv(df, name):
    """CSV copy of a clean table in data/cleaned/."""
    path = cleaned_data_direct / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- MongoDB
def get_mongo_db(database="team6"):
    """MongoDB database for the raw weather JSON (MONGO_URI, default: local server)."""
    global _mongo_client
    if _mongo_client is None:
        from pymongo import MongoClient
        uri = get_setting("MONGO_URI", required=False) or "mongodb://localhost:27017"
        _mongo_client = MongoClient(uri, serverSelectionTimeoutMS=8000)
    return _mongo_client[database]
