
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "Falta configurar DATABASE_URL en las variables de entorno."
    )

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)
