"""DiscoNER server: stores documents and annotations in a database and serves the app.

Run from the DiscoNER folder:
    pip install -r backend/requirements.txt
    uvicorn backend.app:app --port 8000
then open http://localhost:8000
"""
import json
import os
import re
import sqlite3
import threading
import time
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import case, delete, func, select
from sqlalchemy.orm import Session

from . import jobs, llm
from .db import DATA_DIR, Asset, Collection, Document, Entity, Job, Prediction, SessionLocal, engine, get_session, now
from .drive import IMPORT_MIMES, drive
from .extract import extract_files, norm_spans

ROOT = Path(__file__).resolve().parent.parent
STATUSES = ("new", "in_progress", "done")
app = FastAPI(title="DiscoNER API", version="3.0")


# ================================================================ helpers
def get_collection(session, name):
    name = (name or "").strip() or "My documents"
    col = session.scalar(select(Collection).where(Collection.name == name))
    if col is None:
        col = Collection(name=name)
        session.add(col)
        session.flush()
    return col


def get_doc(session, doc_id) -> Document:
    doc = session.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    return doc


def set_entities(session, doc, entities):
    """Replace all entities of a document. entities: [{"id","type","spans","note"?}] (already valid)."""
    session.execute(delete(Entity).where(Entity.document_id == doc.id))
    session.add_all(Entity(document_id=doc.id, ent_id=e["id"], type=e["type"], spans=e["spans"],
                           n_fragments=len(e["spans"]), start=e["spans"][0][0], note=e.get("note"))
                    for e in entities)
    doc.n_entities = len(entities)
    doc.n_discontinuous = sum(len(e["spans"]) > 1 for e in entities)


def entity_dicts(doc):
    return [{"id": e.ent_id, "type": e.type, "spans": e.spans, **({"note": e.note} if e.note else {})}
            for e in doc.entities]


def export_json(doc: Document):
    """The JSON format of DiscoNER (see README and Appendix A of the report)."""
    ents = sorted(doc.entities, key=lambda e: (e.start, e.id))
    out = {
        "text": doc.text,
        "entity_types": doc.entity_types,
        "entities": [{"id": e.ent_id, "type": e.type, "spans": e.spans,
                      "fragments": [doc.text[s:t] for s, t in e.spans],
                      "text": " … ".join(doc.text[s:t] for s, t in e.spans),
                      "discontinuous": len(e.spans) > 1, **({"note": e.note} if e.note else {})}
                     for e in ents],
    }
    if doc.layout:
        out["layout"] = doc.layout
    return out


def export_brat(doc: Document):
    lines = []
    for i, e in enumerate(sorted(doc.entities, key=lambda e: (e.start, e.id)), 1):
        offs = ";".join(f"{s} {t}" for s, t in e.spans)
        lines.append(f"{e.ent_id}\t{e.type} {offs}\t{' '.join(re.sub(r'\s+', ' ', doc.text[s:t]) for s, t in e.spans)}")
        if e.note:
            lines.append(f"#{i}\tAnnotatorNotes {e.ent_id}\t{e.note}")
    return "\n".join(lines) + "\n"


def base_name(name):
    return re.sub(r"\.(txt|json|ann|pdf|html?|docx)$", "", name, flags=re.I)


def clean_types(types):
    out = []
    for t in types:
        t = dict(t)
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(t.get("color", ""))):
            t["color"] = "#888888"
        out.append({k: t[k] for k in ("name", "color", "description") if t.get(k) not in (None, "")})
    return out


def push_annotations(doc_id):
    """Queue an upload of the document's JSON to Drive (no-op when Drive is off)."""
    if not drive.enabled:
        return

    def job():
        with SessionLocal() as s:
            doc = s.get(Document, doc_id)
            if doc is None:
                return
            data = json.dumps(export_json(doc), ensure_ascii=False, indent=2).encode()
            fid = drive.upload(f"{doc.id}_{base_name(doc.name)}.json", data, "application/json",
                               "annotations", doc.drive_file_id)
            if fid != doc.drive_file_id:
                doc.drive_file_id = fid
                s.commit()
    drive.submit(job)


def store_documents(session, collection, docs, progress=None, offset=0, total=None):
    created = []
    for k, d in enumerate(docs):
        doc = Document(collection_id=collection.id, name=d["name"][:500], source_format=d["format"],
                       text=d["text"], entity_types=d["entity_types"], layout=d.get("layout") or [],
                       status="in_progress" if d["entities"] else "new")
        session.add(doc)
        session.flush()
        set_entities(session, doc, d["entities"])
        session.add_all(Asset(document_id=doc.id, **a) for a in d.get("assets", []))
        created.append({"id": doc.id, "name": doc.name, "format": doc.source_format,
                        "n_entities": doc.n_entities, "n_discontinuous": doc.n_discontinuous,
                        "n_tables": sum(b["type"] == "table" for b in doc.layout),
                        "n_images": sum(b["type"] == "image" for b in doc.layout),
                        **({"skipped": d["skipped"]} if d.get("skipped") else {}),
                        **({"mismatched": d["mismatched"]} if d.get("mismatched") else {})})
        if (k + 1) % 200 == 0:
            session.commit()
            if progress:
                progress(offset + k + 1, total, "saving documents")
    session.commit()
    return created


def process_upload(progress, raw, collection_name):
    """Job: extract text (and tables/images) from the files and store the documents."""
    progress(0, len(raw), "reading files")
    docs, errors = extract_files(raw, progress=lambda d, t: progress(d, t * 2, "reading files"))
    n = len(docs)
    progress(n, 2 * n, "saving documents")
    with SessionLocal() as s:
        col = get_collection(s, collection_name)
        created = store_documents(s, col, docs, progress, offset=n, total=2 * n)
        col_id = col.id
    progress(2 * n, 2 * n, "done")
    for name, data in raw:                               # keep the originals on Drive
        if data:
            drive.submit(drive.upload, name, data, "application/octet-stream", "originals")
    return {"collection_id": col_id, "created": created, "errors": errors}


# ---------------------------------------------------------------- the trained model
class TrainedModel:
    """The model trained on CADEC with training/train_cadec_model.ipynb (backend/w2ner.py).
    Put the unzipped ner_model folder in data/ner_model, or set DISCONER_NER_MODEL."""
    def __init__(self):
        self.folder = Path(os.environ.get("DISCONER_NER_MODEL", DATA_DIR / "ner_model"))
        self._predictor = None
        self._lock = threading.Lock()

    def status(self):
        cfg = self.folder / "config.json"
        if not cfg.exists():
            return {"available": False, "folder": str(self.folder),
                    "hint": f"No trained model in {self.folder}: train it with training/train_cadec_model.ipynb "
                            "and unzip ner_model.zip there"}
        try:
            import torch, transformers  # noqa: F401
        except ImportError:
            return {"available": False, "folder": str(self.folder),
                    "hint": "Install the model libraries: pip install -r backend/requirements-model.txt"}
        c = json.loads(cfg.read_text())
        test = (c.get("scores") or {}).get("test") or {}
        return {"available": True, "folder": str(self.folder), "types": c["types"], "base": c.get("base"),
                "test_f1": {k: round(v["f1"], 4) for k, v in test.items()} if test else None, "loaded": self._predictor is not None}

    def predictor(self):
        with self._lock:
            if self._predictor is None:
                from .w2ner import Predictor
                self._predictor = Predictor(self.folder)
            return self._predictor


trained = TrainedModel()


# ---------------------------------------------------------------- model helpers
def select_examples(session, collection_id, types, exclude_id=None, k=3):
    """Few-shot examples for the model: pieces of annotated documents of a collection,
    preferring finished documents and discontinuous entities."""
    if not collection_id or k <= 0:
        return []
    stmt = (select(Document).where(Document.collection_id == collection_id, Document.n_entities > 0,
                                   Document.id != (exclude_id or -1))
            .order_by((Document.status == "done").desc(), Document.n_discontinuous.desc(), Document.id).limit(40))
    out = []
    for doc in session.scalars(stmt):
        ex = llm.example_from(doc.text, entity_dicts(doc), types)
        if ex:
            out.append(ex)
        if len(out) >= k:
            break
    return out


def run_prediction(session, doc, which, examples_from, k, progress=None):
    if which == "trained":
        t0 = time.time()
        pr = trained.predictor()
        entities = pr.predict(doc.text, progress=progress)
        info = {"model": f"trained on CADEC ({pr.config.get('base', 'transformer')})", "kind": "trained",
                "examples": 0, "seconds": round(time.time() - t0, 1), "n_dropped": 0}
        col = None
    else:
        types = doc.entity_types or []
        col = doc.collection_id if examples_from == "same" else examples_from
        examples = select_examples(session, col, types, doc.id, k) if col else []
        entities, info = llm.predict(doc.text, types, examples, progress=progress)
        info["kind"] = "llm"
    pred = Prediction(document_id=doc.id, model=info["model"], entities=entities,
                      info={**info, "examples_from": col})
    session.add(pred)
    session.commit()
    return pred


def prediction_dict(p: Prediction):
    return {"id": p.id, "document_id": p.document_id, "model": p.model, "entities": p.entities,
            "info": p.info, "created_at": p.created_at.isoformat()}


# ================================================================ request bodies
class EntityIn(BaseModel):
    id: str = Field(min_length=1, max_length=50)
    type: str = Field(min_length=1, max_length=100)
    spans: list[list[int]] = Field(min_length=1)
    note: str | None = None


class TypeIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str = "#888888"
    description: str | None = Field(None, max_length=500)


class SaveIn(BaseModel):
    entities: list[EntityIn]
    entity_types: list[TypeIn] | None = None
    status: str | None = None
    version: int | None = None        # the version the client loaded; 409 if someone saved since


class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class DriveImportIn(BaseModel):
    folder_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w-]+$")
    collection: str | None = None


class PredictIn(BaseModel):
    model: str = Field("trained", pattern="^(trained|llm)$")   # the model trained on CADEC, or the local LLM
    examples_from: int | str | None = "same"     # LLM only: "same" collection, another collection id, or None
    k: int = Field(3, ge=0, le=8)
    only_missing: bool = True                    # for collections: skip documents that already have a prediction


# ================================================================ app + health
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health(session: Session = Depends(get_session)):
    return {"ok": True, "version": app.version, "database": engine.dialect.name,
            "documents": session.scalar(select(func.count(Document.id))),
            "drive": drive.status()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, session: Session = Depends(get_session)):
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return jobs.as_dict(job)


# ================================================================ collections
@app.get("/api/collections")
def list_collections(session: Session = Depends(get_session)):
    rows = session.execute(
        select(Collection.id, Collection.name, func.count(Document.id),
               func.coalesce(func.sum(case((Document.status == "done", 1), else_=0)), 0))
        .outerjoin(Document).group_by(Collection.id).order_by(Collection.name)).all()
    return [{"id": i, "name": n, "n_documents": c, "n_done": d} for i, n, c, d in rows]


@app.post("/api/collections", status_code=201)
def create_collection(body: CollectionIn, session: Session = Depends(get_session)):
    if session.scalar(select(Collection).where(Collection.name == body.name.strip())):
        raise HTTPException(409, "a collection with this name already exists")
    col = get_collection(session, body.name)
    session.commit()
    return {"id": col.id, "name": col.name}


@app.delete("/api/collections/{col_id}")
def delete_collection(col_id: int, session: Session = Depends(get_session)):
    col = session.get(Collection, col_id)
    if col is None:
        raise HTTPException(404, "collection not found")
    session.delete(col)
    session.commit()
    return {"deleted": col_id}


# ================================================================ documents
@app.post("/api/documents", status_code=202)
async def upload_documents(files: list[UploadFile] = File(...), collection: str = Form("My documents"),
                           wait: bool = Query(False)):
    """Upload files. The text extraction runs in the background: the answer is a job id to poll
    at /api/jobs/{id} (or, with ?wait=true, the finished result)."""
    raw = [(f.filename, await f.read()) for f in files]   # size limits are checked by extract_files
    job_id, future = jobs.submit("upload", process_upload, raw, collection, total=len(raw))
    if wait:
        future.result()
        with SessionLocal() as s:
            job = s.get(Job, job_id)
            if job.status == "failed":
                raise HTTPException(500, job.message)
            return JSONResponse(job.result, status_code=201)
    return {"job_id": job_id}


@app.get("/api/documents")
def list_documents(collection_id: int | None = None, q: str | None = None, contains: str | None = None,
                   status: str | None = None, discontinuous: bool | None = None,
                   sort: str = Query("name", pattern="^(name|updated|entities)$"),
                   offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500),
                   session: Session = Depends(get_session)):
    """Paginated list: only the page asked for is read, so it stays fast with millions of rows."""
    conds = []
    if collection_id is not None:
        conds.append(Document.collection_id == collection_id)
    if q:
        conds.append(Document.name.ilike(f"%{q}%"))
    if contains:
        conds.append(Document.text.ilike(f"%{contains}%"))
    if status:
        conds.append(Document.status == status)
    if discontinuous is not None:
        conds.append(Document.n_discontinuous > 0 if discontinuous else Document.n_discontinuous == 0)
    order = {"name": (Document.name, Document.id), "updated": (Document.updated_at.desc(), Document.id),
             "entities": (Document.n_entities.desc(), Document.id)}[sort]
    total = session.scalar(select(func.count(Document.id)).where(*conds))
    cols = (Document.id, Document.name, Document.source_format, Document.status, Document.n_entities,
            Document.n_discontinuous, Document.collection_id, Document.updated_at, func.length(Document.text))
    rows = session.execute(select(*cols).where(*conds).order_by(*order).offset(offset).limit(limit)).all()
    items = [{"id": r[0], "name": r[1], "format": r[2], "status": r[3], "n_entities": r[4],
              "n_discontinuous": r[5], "collection_id": r[6], "updated_at": r[7].isoformat(), "length": r[8]}
             for r in rows]
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/documents/{doc_id}")
def read_document(doc_id: int, session: Session = Depends(get_session)):
    doc = get_doc(session, doc_id)
    pred = session.scalar(select(Prediction.id).where(Prediction.document_id == doc_id).order_by(Prediction.id.desc()).limit(1))
    return {"id": doc.id, "name": doc.name, "format": doc.source_format, "status": doc.status,
            "version": doc.version, "collection_id": doc.collection_id, "text": doc.text,
            "entity_types": doc.entity_types, "layout": doc.layout or [],
            "entities": entity_dicts(doc), "has_prediction": pred is not None}


@app.get("/api/documents/{doc_id}/assets/{name}")
def read_asset(doc_id: int, name: str, session: Session = Depends(get_session)):
    a = session.scalar(select(Asset).where(Asset.document_id == doc_id, Asset.name == name))
    if a is None:
        raise HTTPException(404, "image not found")
    mime = a.mime if a.mime.startswith("image/") and a.mime != "image/svg+xml" else "application/octet-stream"
    return Response(a.data, media_type=mime, headers={"Cache-Control": "max-age=86400",
                                                      "Content-Security-Policy": "default-src 'none'"})


@app.put("/api/documents/{doc_id}")
def save_document(doc_id: int, body: SaveIn, session: Session = Depends(get_session)):
    doc = get_doc(session, doc_id)
    if body.version is not None and body.version != doc.version:
        raise HTTPException(409, {"message": "this document was saved by someone else in the meantime",
                                  "version": doc.version})
    if body.status is not None and body.status not in STATUSES:
        raise HTTPException(422, f"status must be one of {STATUSES}")
    n = len(doc.text)
    entities, seen = [], set()
    for e in body.entities:
        if any(len(s) != 2 or not (0 <= s[0] < s[1] <= n) for s in e.spans):
            raise HTTPException(422, f"entity {e.id}: every span must be [start, end] with 0 <= start < end <= {n}")
        if e.id in seen:
            raise HTTPException(422, f"duplicate entity id {e.id}")
        seen.add(e.id)
        entities.append({"id": e.id, "type": e.type, "spans": norm_spans(e.spans), "note": e.note})
    set_entities(session, doc, entities)
    if body.entity_types is not None:
        doc.entity_types = clean_types(t.model_dump() for t in body.entity_types)
    if body.status:
        doc.status = body.status
    elif doc.status == "new" and entities:
        doc.status = "in_progress"
    doc.version += 1
    doc.updated_at = now()
    session.commit()
    push_annotations(doc.id)
    return {"id": doc.id, "version": doc.version, "status": doc.status,
            "n_entities": doc.n_entities, "updated_at": doc.updated_at.isoformat()}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, session: Session = Depends(get_session)):
    session.delete(get_doc(session, doc_id))
    session.commit()
    return {"deleted": doc_id}


@app.get("/api/documents/{doc_id}/export")
def export_document(doc_id: int, format: str = Query("json", pattern="^(json|ann)$"),
                    session: Session = Depends(get_session)):
    doc = get_doc(session, doc_id)
    if format == "json":
        body, mime, ext = json.dumps(export_json(doc), ensure_ascii=False, indent=2), "application/json", "_annotated.json"
    else:
        body, mime, ext = export_brat(doc), "text/plain", ".ann"
    fname = base_name(doc.name) + ext
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.get("/api/collections/{col_id}/export")
def export_collection(col_id: int, format: str = Query("json", pattern="^(json|ann)$"),
                      session: Session = Depends(get_session)):
    """All documents of a collection in one zip (with their images), written in batches."""
    col = session.get(Collection, col_id)
    if col is None:
        raise HTTPException(404, "collection not found")
    tmp = tempfile.SpooledTemporaryFile(max_size=50 * 1024 * 1024)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        stmt = select(Document).where(Document.collection_id == col_id).order_by(Document.id)
        for doc in session.scalars(stmt.execution_options(yield_per=200)):
            stem = f"{doc.id}_{base_name(doc.name)}"
            if format == "json":
                zf.writestr(stem + ".json", json.dumps(export_json(doc), ensure_ascii=False, indent=2))
            else:
                zf.writestr(stem + ".txt", doc.text)
                zf.writestr(stem + ".ann", export_brat(doc))
            for a in doc.assets:
                zf.writestr(f"images/{stem}/{a.name}", a.data)
    tmp.seek(0)
    fname = re.sub(r"[^\w.-]+", "_", col.name) + f"_{format}.zip"
    return Response(tmp.read(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.get("/api/stats")
def stats(collection_id: int | None = None, session: Session = Depends(get_session)):
    where_doc = [Document.collection_id == collection_id] if collection_id is not None else []
    by_status = dict(session.execute(select(Document.status, func.count()).where(*where_doc)
                                     .group_by(Document.status)).all())
    ent_q = select(Entity.type, func.count(), func.sum(case((Entity.n_fragments > 1, 1), else_=0)))
    if collection_id is not None:
        ent_q = ent_q.join(Document).where(Document.collection_id == collection_id)
    by_type = [{"type": t, "n": n, "n_discontinuous": int(d or 0)}
               for t, n, d in session.execute(ent_q.group_by(Entity.type).order_by(func.count().desc())).all()]
    return {"documents": sum(by_status.values()), "by_status": by_status,
            "entities": sum(t["n"] for t in by_type),
            "discontinuous": sum(t["n_discontinuous"] for t in by_type), "by_type": by_type}


# ================================================================ language model
@app.get("/api/model")
def model_status():
    t, l = trained.status(), llm.status()
    return {"default": "trained" if t["available"] else ("llm" if l["available"] else None), "trained": t, "llm": l}


def check_model(which):
    st = trained.status() if which == "trained" else llm.status()
    if not st["available"]:
        raise HTTPException(503, st["hint"])


@app.post("/api/documents/{doc_id}/predict", status_code=202)
def predict_document(doc_id: int, body: PredictIn, wait: bool = Query(False), session: Session = Depends(get_session)):
    """Run the model on one document in the background; poll /api/jobs/{id}, then read the prediction."""
    get_doc(session, doc_id)
    check_model(body.model)

    def work(progress):
        with SessionLocal() as s:
            pred = run_prediction(s, s.get(Document, doc_id), body.model, body.examples_from, body.k,
                                  progress=lambda d, t: progress(d, t, "model reading the text"))
            return {"prediction_id": pred.id, "document_id": doc_id, "n_entities": len(pred.entities)}
    job_id, future = jobs.submit("predict", work, total=1)
    if wait:
        future.result()
        return job_status(job_id, session)
    return {"job_id": job_id}


@app.get("/api/documents/{doc_id}/prediction")
def read_prediction(doc_id: int, session: Session = Depends(get_session)):
    p = session.scalar(select(Prediction).where(Prediction.document_id == doc_id).order_by(Prediction.id.desc()).limit(1))
    if p is None:
        raise HTTPException(404, "the model has not annotated this document yet")
    return prediction_dict(p)


@app.post("/api/collections/{col_id}/predict", status_code=202)
def predict_collection(col_id: int, body: PredictIn, session: Session = Depends(get_session)):
    """Run the model on every document of a collection, in the background."""
    if session.get(Collection, col_id) is None:
        raise HTTPException(404, "collection not found")
    check_model(body.model)
    stmt = select(Document.id).where(Document.collection_id == col_id).order_by(Document.id)
    if body.only_missing:
        stmt = stmt.where(~select(Prediction.id).where(Prediction.document_id == Document.id).exists())
    ids = list(session.scalars(stmt))

    def work(progress):
        done = failed = 0
        for k, doc_id in enumerate(ids):
            progress(k, len(ids), "model annotating the collection")
            with SessionLocal() as s:
                try:
                    run_prediction(s, s.get(Document, doc_id), body.model, body.examples_from, body.k)
                    done += 1
                except llm.ModelUnavailable:
                    raise
                except Exception:
                    failed += 1
        progress(len(ids), len(ids), "done")
        return {"documents": done, "failed": failed}
    job_id, _ = jobs.submit("predict_collection", work, total=len(ids))
    return {"job_id": job_id, "documents": len(ids)}


# ================================================================ Google Drive
@app.get("/api/drive")
def drive_status():
    return drive.status()


@app.post("/api/drive/backup")
def drive_backup():
    """Upload a consistent snapshot of the database to DiscoNER/backups on Drive."""
    if not drive.enabled:
        raise HTTPException(400, drive.status()["hint"])
    if engine.dialect.name != "sqlite":
        raise HTTPException(400, "Drive backup is for the SQLite database; back up PostgreSQL with pg_dump")
    src = engine.url.database
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        with sqlite3.connect(src) as a, sqlite3.connect(tmp.name) as b:
            a.backup(b)                                  # safe while the app keeps writing
        data = Path(tmp.name).read_bytes()
    name = f"disconer-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.db"
    file_id = drive.submit(drive.upload, name, data, "application/x-sqlite3", "backups").result()
    if drive.last_error:
        raise HTTPException(502, drive.last_error)
    return {"file": name, "id": file_id, "bytes": len(data)}


@app.post("/api/drive/import", status_code=202)
def drive_import(body: DriveImportIn, wait: bool = Query(False)):
    """Import every supported file of a Drive folder (PDF, HTML, txt, docx, json, zip) as documents."""
    if not drive.enabled:
        raise HTTPException(400, drive.status()["hint"])

    def work(progress):
        listing = drive.list_folder(body.folder_id)
        files = []
        for k, f in enumerate(listing):
            progress(k, len(listing), "downloading from Drive")
            ext = IMPORT_MIMES.get(f["mimeType"]) or Path(f["name"]).suffix.lower()
            if ext in {".pdf", ".html", ".htm", ".txt", ".json", ".zip", ".docx", ".ann"}:
                name = f["name"] if f["name"].lower().endswith(ext) else f["name"] + ext
                files.append((name, drive.download(f["id"])))
        return process_upload(progress, files, body.collection or "Imported from Drive")
    job_id, future = jobs.submit("drive_import", work)
    if wait:
        future.result()
        with SessionLocal() as s:
            job = s.get(Job, job_id)
            if job.status == "failed":
                raise HTTPException(502, job.message)
            return JSONResponse(job.result, status_code=201)
    return {"job_id": job_id}
