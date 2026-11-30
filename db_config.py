
import os
import mysql.connector
from dotenv import load_dotenv
from pathlib import Path

# Get the project folder location
BASE_DIR = Path(__file__).resolve().parent

# Load .env from the exact project folder
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


def get_db_connection():
    try:
        # Check required configuration
        required_variables = [
            "DB_HOST",
            "DB_USER",
            "DB_PASSWORD",
            "DB_NAME"
        ]

        for variable in required_variables:
            if not os.getenv(variable):
                raise ValueError(
                    f"Missing environment variable: {variable}"
                )

        # Connect to MySQL
        connection = mysql.connector.connect(
            host=os.getenv("DB_HOST"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            database=os.getenv("DB_NAME")
        )

        print("MediCare AI: MySQL connection successful!", flush=True)
        return connection

    except Exception as error:
        print(
            "MediCare AI database connection error:",
            repr(error),
            flush=True
        )
        return None
