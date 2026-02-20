import sqlite3

conn = sqlite3.connect("enterprise.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS sales (
    id INTEGER PRIMARY KEY,
    customer TEXT,
    region TEXT,
    revenue INTEGER
)
""")

cursor.executemany("""
INSERT INTO sales (customer, region, revenue)
VALUES (?, ?, ?)
""", [
    ("ABC Corp", "North", 50000),
    ("XYZ Ltd", "South", 75000),
    ("Mega Inc", "West", 120000),
    ("Alpha Co", "East", 30000),
])

conn.commit()
conn.close()

print("Enterprise DB ready.")

