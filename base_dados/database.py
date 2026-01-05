import sqlite3
import pandas as pd

DB_PATH = "housing.db"

def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS housing_training_data (
            longitude REAL,
            latitude REAL,
            housing_median_age REAL,
            total_rooms REAL,
            total_bedrooms REAL,
            population REAL,
            households REAL,
            median_income REAL,
            ocean_proximity TEXT,
            median_house_value REAL
        )
    """)

    conn.commit()
    conn.close()

def seed_database():
    df = pd.read_csv("../data/housing.csv")

    conn = get_connection()
    df.to_sql(
        "housing_training_data",
        conn,
        if_exists="replace",
        index=False
    )
    conn.close()

create_table()
seed_database();