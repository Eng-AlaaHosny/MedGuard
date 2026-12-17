import sqlite3
from pathlib import Path

db = Path(__file__).resolve().parent / "data" / "drugbank.db"
c = sqlite3.connect(db)
print("tables", [t[0] for t in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()])
print("drugs", c.execute("SELECT COUNT(*) FROM drugs").fetchone()[0])
try:
    print("synonyms", c.execute("SELECT COUNT(*) FROM drugbank_synonyms").fetchone()[0])
except Exception as e:
    print("synonyms_err", e)
