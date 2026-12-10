"""Database: collections of documents, each with its annotated entities.

SQLite is used by default (one file, nothing to install). For large deployments set
DISCONER_DB to a PostgreSQL URL, e.g. postgresql+psycopg://user:pass@host/disconer:
the code is the same, only the connection string changes.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (JSON, DateTime, ForeignKey, Index, Integer, LargeBinary, String, Text,
                        create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

DATA_DIR = Path(os.environ.get("DISCONER_DATA", Path(__file__).resolve().parent.parent / "data"))
DATABASE_URL = os.environ.get("DISCONER_DB", f"sqlite:///{DATA_DIR / 'disconer.db'}")


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Collection(Base):
    """A group of documents, e.g. 'CADEC' or 'My clinical notes'."""
    __tablename__ = "collections"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    documents: Mapped[list["Document"]] = relationship(back_populates="collection", cascade="all, delete-orphan", passive_deletes=True)


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    collection_id: Mapped[int] = mapped_column(ForeignKey("collections.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(500))
    source_format: Mapped[str] = mapped_column(String(20))            # txt, pdf, html, docx, json, brat
    text: Mapped[str] = mapped_column(Text)
    entity_types: Mapped[list] = mapped_column(JSON)                  # [{"name": "ADR", "color": "#d64545", "description"?}, ...]
    layout: Mapped[list] = mapped_column(JSON, default=list)         # tables and images: see extract.py
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)   # new, in_progress, done
    n_entities: Mapped[int] = mapped_column(Integer, default=0)
    n_discontinuous: Mapped[int] = mapped_column(Integer, default=0)
    version: Mapped[int] = mapped_column(Integer, default=1)          # increases at every save (conflict check)
    drive_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    collection: Mapped[Collection] = relationship(back_populates="documents")
    entities: Mapped[list["Entity"]] = relationship(back_populates="document", cascade="all, delete-orphan",
                                                    passive_deletes=True, order_by="Entity.id")
    assets: Mapped[list["Asset"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    predictions: Mapped[list["Prediction"]] = relationship(cascade="all, delete-orphan", passive_deletes=True,
                                                          order_by="Prediction.id")
    __table_args__ = (Index("ix_documents_collection_name", "collection_id", "name"),)


class Entity(Base):
    """One (possibly discontinuous) entity: a type and a list of character spans."""
    __tablename__ = "entities"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    ent_id: Mapped[str] = mapped_column(String(50))                   # "T1", as shown in the app
    type: Mapped[str] = mapped_column(String(100), index=True)
    spans: Mapped[list] = mapped_column(JSON)                         # [[13, 17], [33, 37]]
    n_fragments: Mapped[int] = mapped_column(Integer, index=True)     # > 1 means discontinuous
    start: Mapped[int] = mapped_column(Integer)                       # first character, for sorting
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    document: Mapped[Document] = relationship(back_populates="entities")


class Asset(Base):
    """An image found in an uploaded document (HTML, Word, PDF), shown in the document view."""
    __tablename__ = "assets"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    mime: Mapped[str] = mapped_column(String(100))
    data: Mapped[bytes] = mapped_column(LargeBinary)


class Prediction(Base):
    """Entities predicted by the language model for a document (kept apart from the human annotation)."""
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    model: Mapped[str] = mapped_column(String(200))
    entities: Mapped[list] = mapped_column(JSON)                      # [{"id","type","spans"}]
    info: Mapped[dict] = mapped_column(JSON, default=dict)            # examples used, chunks, dropped fragments, seconds
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Job(Base):
    """A background task (upload, model prediction) whose progress the browser polls."""
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued, running, done, failed
    done: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


def make_engine(url=None):
    url = url or DATABASE_URL
    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, future=True)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _pragmas(conn, _):
            cur = conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")      # needed for ON DELETE CASCADE
            cur.execute("PRAGMA journal_mode=WAL")     # readers do not block the writer
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()
    Base.metadata.create_all(engine)
    return engine


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def get_session():
    with SessionLocal() as session:
        yield session
