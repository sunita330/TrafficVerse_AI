"""
Run this once to create all tables in PostgreSQL:

    python init_db.py

Make sure DATABASE_URL is set (see .env.example) and the database
itself already exists, e.g.:

    createdb trafficverse
"""
from database import init_db

if __name__ == "__main__":
    init_db()
    print("✅ Tables created successfully in PostgreSQL.")
