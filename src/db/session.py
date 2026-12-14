"""SQLAlchemy 2.0 engine and session factory (SQLite default, PostgreSQL-ready)."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.db.orm import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with appropriate dialect flags."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured sessionmaker bound to the engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
