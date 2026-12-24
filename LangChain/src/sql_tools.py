import sqlite3
import os
from langchain_core.tools import tool

DB_PATH = "Chinook.db"

def check_db():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database file {DB_PATH} not found! Please download it.")
    # Check if empty
    if os.path.getsize(DB_PATH) == 0:
         raise ValueError(f"Database file {DB_PATH} is empty! You created a blank file.")

@tool
def list_tables() -> str:
    """List all table names in the database.""" # docstring
    check_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    conn.close()
    # Return a clear list for the LLM
    return f"The database contains these tables: {[t[0] for t in tables]}"

@tool
def get_schema(table_name: str) -> str:
    """Get the schema and column names for a specific table."""
    check_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Use parameter binding to prevent SQL injection/errors
    cursor.execute(f"PRAGMA table_info({table_name});")
    schema = cursor.fetchall()
    conn.close()
    
    if not schema:
        return f"Error: Table '{table_name}' not found. Please check spelling (case sensitive)."
    
    # Format nicely for the LLM
    formatted_schema = [f"{col[1]} ({col[2]})" for col in schema]
    return f"Schema for {table_name}: {formatted_schema}"

@tool
def execute_sql(query: str) -> str:
    """Execute a valid SQL query. 
    CRITICAL: Only use tables that actually exist.
    """
    check_db()
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        conn.close()
        return str(results)
    except Exception as e:
        return f"SQL Error: {str(e)}"