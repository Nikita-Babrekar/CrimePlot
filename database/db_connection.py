import os

import mysql.connector
from mysql.connector import Error


def _db_config(include_database: bool = True) -> dict:
    config = {
        "host": os.getenv("CRIMEPLOT_DB_HOST", "localhost"),
        "port": int(os.getenv("CRIMEPLOT_DB_PORT", "3306")),
        "user": os.getenv("CRIMEPLOT_DB_USER", "root"),
        "password": os.getenv("CRIMEPLOT_DB_PASSWORD", ""),
    }
    if include_database:
        config["database"] = os.getenv("CRIMEPLOT_DB_NAME", "crimeplot")
    return config


# Backward-compatible default config (values resolved from env at import time)
DB_CONFIG = _db_config(include_database=True)


def get_connection(include_database=True):
    config = _db_config(include_database=include_database)
    return mysql.connector.connect(**config)


def create_database():
    connection = None
    cursor = None

    try:
        connection = get_connection(include_database=False)
        cursor = connection.cursor()
        db_name = os.getenv("CRIMEPLOT_DB_NAME", "crimeplot")
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`")
        print(f"Database '{db_name}' is ready.")

    except Error as e:
        print("Database creation error:", e)
        raise

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def create_table():
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        query = """
        CREATE TABLE IF NOT EXISTS crime_records (
            ID BIGINT PRIMARY KEY,
            Case_Number VARCHAR(30),
            Crime_Date DATETIME,
            Primary_Type VARCHAR(100),
            Description TEXT,
            Location_Description VARCHAR(255),
            Arrest BOOLEAN,
            Domestic BOOLEAN,
            District VARCHAR(50),
            Community_Area VARCHAR(50),
            Latitude DECIMAL(10,7),
            Longitude DECIMAL(10,7)
        )
        """

        cursor.execute(query)
        connection.commit()

        print("Crime records table is ready.")

    except Error as e:
        print("Table creation error:", e)
        raise

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def insert_crime_records(df):
    connection = None
    cursor = None

    columns = [
        "ID",
        "Case Number",
        "Date",
        "Primary Type",
        "Description",
        "Location Description",
        "Arrest",
        "Domestic",
        "District",
        "Community Area",
        "Latitude",
        "Longitude",
    ]

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df[columns].copy()
    data = data.astype(object).where(data.notna(), None)

    records = [tuple(row) for row in data.itertuples(index=False, name=None)]

    query = """
    INSERT INTO crime_records (
        ID, Case_Number, Crime_Date, Primary_Type,
        Description, Location_Description, Arrest,
        Domestic, District, Community_Area,
        Latitude, Longitude
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        Case_Number = VALUES(Case_Number),
        Crime_Date = VALUES(Crime_Date),
        Primary_Type = VALUES(Primary_Type),
        Description = VALUES(Description),
        Location_Description = VALUES(Location_Description),
        Arrest = VALUES(Arrest),
        Domestic = VALUES(Domestic),
        District = VALUES(District),
        Community_Area = VALUES(Community_Area),
        Latitude = VALUES(Latitude),
        Longitude = VALUES(Longitude)
    """

    try:
        connection = get_connection()
        cursor = connection.cursor()

        batch_size = 1000
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            cursor.executemany(query, batch)
            connection.commit()

        print(f"{len(records)} records processed successfully.")

    except Error as e:
        if connection:
            connection.rollback()
        raise e

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


def execute_query(query, params=None):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(query, params or ())
        return cursor.fetchall()

    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()
