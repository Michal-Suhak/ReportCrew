"""Async SQLAlchemy engine and session factory."""

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings

# DATABASE_URL is a plain "postgresql://" URL; SQLAlchemy talks to it through psycopg 3.
DATABASE_URL = make_url(settings.database_url).set(drivername="postgresql+psycopg")

engine = create_async_engine(DATABASE_URL)
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
