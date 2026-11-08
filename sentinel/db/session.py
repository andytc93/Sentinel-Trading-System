"""Engine/session helpers. SQLite by default; PostgreSQL via ``DATABASE_URL``."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .models import ALL_MODELS, Base, SystemState, utcnow_naive

DEFAULT_SQLITE_PATH = "/srv/sentinel-trading/sentinel.db"
DEFAULT_SQLITE_URL = f"sqlite:///{DEFAULT_SQLITE_PATH}"

KILL_SWITCH_KEY = "kill_switch"
KILL_SWITCH_NOTE_KEY = "kill_switch_note"


def resolve_database_url(url: str | None = None) -> str:
    """``DATABASE_URL`` wins over settings; SQLite in this environment by default."""
    chosen = url or os.environ.get("DATABASE_URL") or DEFAULT_SQLITE_URL
    return chosen.strip()


def make_engine(url: str | None = None, echo: bool = False) -> Engine:
    resolved = resolve_database_url(url)
    kwargs: dict = {"echo": echo, "future": True}
    if resolved.startswith("sqlite"):
        # SQLite needs the parent directory to exist and allows cross-thread use
        # (the FastAPI dashboard in Task 2 reads the same file).
        path = resolved.split("sqlite:///")[-1]
        if path and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(resolved, **kwargs)


def init_db(url: str | None = None, echo: bool = False) -> Engine:
    """Create every table if missing and seed the control-plane rows.

    Purely additive: ``create_all`` never drops or alters existing tables.
    """
    engine = make_engine(url, echo=echo)
    Base.metadata.create_all(engine, tables=[m.__table__ for m in ALL_MODELS])
    factory = make_session_factory(engine)
    with factory() as session:
        if session.get(SystemState, KILL_SWITCH_KEY) is None:
            session.add(SystemState(key=KILL_SWITCH_KEY, value=False, note="initialised: disengaged"))
        session.commit()
    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_kill_switch(factory: sessionmaker[Session]) -> bool:
    with factory() as session:
        row = session.get(SystemState, KILL_SWITCH_KEY)
        if row is None:
            return False
        return bool(row.value)


def set_kill_switch(factory: sessionmaker[Session], engaged: bool, note: str = "") -> dict:
    """Flip the global kill switch. Recorded with a timestamp and a note."""
    with session_scope(factory) as session:
        row = session.get(SystemState, KILL_SWITCH_KEY)
        if row is None:
            row = SystemState(key=KILL_SWITCH_KEY, value=bool(engaged))
            session.add(row)
        row.value = bool(engaged)
        row.updated_at = utcnow_naive()
        row.note = note or ("engaged by operator" if engaged else "disengaged by operator")
        note_row = session.get(SystemState, KILL_SWITCH_NOTE_KEY)
        if note_row is None:
            note_row = SystemState(key=KILL_SWITCH_NOTE_KEY, value=row.note)
            session.add(note_row)
        note_row.value = row.note
        note_row.updated_at = row.updated_at
        return {"engaged": bool(engaged), "updated_at": row.updated_at.isoformat(), "note": row.note}


def system_state_rows(factory: sessionmaker[Session]) -> list[dict]:
    with factory() as session:
        rows = session.execute(select(SystemState)).scalars().all()
        return [
            {"key": r.key, "value": r.value, "updated_at": r.updated_at.isoformat() if r.updated_at else None, "note": r.note}
            for r in rows
        ]
