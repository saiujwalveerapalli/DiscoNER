#!/usr/bin/env python3
"""DiscoNER server: runs the annotation tool with a SQLite database for large datasets.

Uses only the Python standard library (no pip install needed).

    python3 server.py                                # start at http://localhost:8000
    python3 server.py --import "path/to/cadec"       # load CADEC (text/ + original/) into the database first
    python3 server.py --export-ann out_folder        # write every document back as .txt + .ann (BRAT)
    python3 server.py --db mydata.db --port 8080     # other database file / port

When DiscoNER is opened from this server, the app finds /api/health and stores the
document workspace in SQLite instead of the browser. Offsets are Unicode code points,
the same convention as Python and BRAT.

API (JSON):
    GET    /api/health          {"ok": true, "backend": "sqlite", "documents": N}
    GET    /api/docs            list of {id, name, chars, n, disc, updated}
    GET    /api/docs/<id>       one document {id, name, text, entity_types, entities}
    POST   /api/docs            save a list of documents (insert or replace)
    PUT    /api/docs/<id>       save one document
    DELETE /api/docs            remove all documents
"""
import argparse, json, os, re, sqlite3, sys, time
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id       TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    text     TEXT NOT NULL,
    types    TEXT NOT NULL,      -- JSON list of {name, color}
    entities TEXT NOT NULL,      -- JSON list of {id, type, spans, note?}
    chars    INTEGER NOT NULL,
    n        INTEGER NOT NULL,   -- number of entities
    disc     INTEGER NOT NULL,   -- number of discontinuous entities
    updated  REAL NOT NULL
);
"""
DEFAULT_TYPES = [{"name": "ADR", "color": "#d64545"}, {"name": "Drug", "color": "#2f6fde"},
                 {"name": "Disease", "color": "#8a4fd8"}, {"name": "Symptom", "color": "#d9900b"},
                 {"name": "Finding", "color": "#12937f"}]
MAX_BODY = 512 * 1024 * 1024


def connect(path):
    db = sqlite3.connect(path, check_same_thread=False)
    db.executescript(SCHEMA)
    db.execute("PRAGMA journal_mode=WAL")
    return db


def clean_doc(d):
    """Validate one document from the client and return a database row."""
    if not isinstance(d, dict) or not isinstance(d.get("text"), str) or not d.get("id"):
        raise ValueError("each document needs an id and a text")
    text, ents = d["text"], []
    for e in d.get("entities") or []:
        spans = [[int(a), int(b)] for a, b in e["spans"]]
        if not spans or any(not (0 <= a < b <= len(text)) for a, b in spans):
            raise ValueError(f"entity {e.get('id')} in {d['id']} has offsets outside the text")
        ent = {"id": str(e["id"]), "type": str(e["type"]), "spans": spans}
        if e.get("note"):
            ent["note"] = str(e["note"])
        ents.append(ent)
    types = d.get("entity_types") or DEFAULT_TYPES
    return (str(d["id"]), str(d.get("name") or d["id"]), text, json.dumps(types), json.dumps(ents),
            len(text), len(ents), sum(len(e["spans"]) > 1 for e in ents), time.time())


def save(db, docs):
    rows = [clean_doc(d) for d in docs]
    with db:
        db.executemany("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def read_ann(path, text):
    """Parse a BRAT .ann file (CADEC format) into DiscoNER entities."""
    ents = []
    for line in open(path, encoding="utf-8"):
        cols = line.rstrip("\n").split("\t")
        if not re.fullmatch(r"T\d+", cols[0]) or len(cols) < 2 or " " not in cols[1]:
            continue
        typ, rest = cols[1].split(" ", 1)
        try:
            spans = sorted([int(a), int(b)] for a, b in (p.split() for p in rest.split(";")))
        except ValueError:
            continue
        if all(0 <= a < b <= len(text) for a, b in spans):
            ents.append({"id": cols[0], "type": typ, "spans": spans})
    return ents


def import_folder(db, folder):
    """Import CADEC-style data: text/*.txt with original/*.ann, or .txt/.ann side by side."""
    text_dir = os.path.join(folder, "text") if os.path.isdir(os.path.join(folder, "text")) else folder
    ann_dir = os.path.join(folder, "original") if os.path.isdir(os.path.join(folder, "original")) else text_dir
    docs, t0 = [], time.time()
    for fn in sorted(os.listdir(text_dir)):
        if not fn.endswith(".txt"):
            continue
        text = open(os.path.join(text_dir, fn), encoding="utf-8").read()
        ann = os.path.join(ann_dir, fn[:-4] + ".ann")
        ents = read_ann(ann, text) if os.path.exists(ann) else []
        docs.append({"id": fn[:-4], "name": fn, "text": text, "entity_types": DEFAULT_TYPES, "entities": ents})
    n = save(db, docs)
    print(f"Imported {n} documents from {folder} in {time.time() - t0:.1f}s")


def export_ann(db, out):
    os.makedirs(out, exist_ok=True)
    n = 0
    for id_, name, text, ents in db.execute("SELECT id, name, text, entities FROM documents"):
        base = re.sub(r"[^\w.\-]+", "_", id_)
        open(os.path.join(out, base + ".txt"), "w", encoding="utf-8").write(text)
        lines = []
        for e in json.loads(ents):
            spans = sorted(e["spans"])
            frag = " ".join(re.sub(r"\s+", " ", text[a:b]) for a, b in spans)
            lines.append(f"{e['id']}\t{e['type']} {';'.join(f'{a} {b}' for a, b in spans)}\t{frag}")
        open(os.path.join(out, base + ".ann"), "w", encoding="utf-8").write("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    print(f"Wrote {n} .txt + .ann pairs to {out}")


class Handler(BaseHTTPRequestHandler):
    db = None
    server_version = "DiscoNER/1.0"

    def send(self, code, body=b"", ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"null")

    def route(self):
        p = urlparse(self.path).path
        if p.startswith("/api/docs/"):
            return "doc", unquote(p[len("/api/docs/"):])
        return {"/": "app", "/index.html": "app", "/api/health": "health", "/api/docs": "docs"}.get(p), None

    def do_GET(self):
        r, arg = self.route()
        if r == "app":
            return self.send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if r == "health":
            (n,) = self.db.execute("SELECT COUNT(*) FROM documents").fetchone()
            return self.send(200, {"ok": True, "backend": "sqlite", "documents": n})
        if r == "docs":
            rows = self.db.execute("SELECT id, name, chars, n, disc, updated FROM documents ORDER BY name").fetchall()
            return self.send(200, [dict(zip(("id", "name", "chars", "n", "disc", "updated"), x)) for x in rows])
        if r == "doc":
            row = self.db.execute("SELECT id, name, text, types, entities FROM documents WHERE id=?", (arg,)).fetchone()
            if not row:
                return self.send(404, {"error": "not found"})
            return self.send(200, {"id": row[0], "name": row[1], "text": row[2],
                                   "entity_types": json.loads(row[3]), "entities": json.loads(row[4])})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        r, _ = self.route()
        if r != "docs":
            return self.send(404, {"error": "not found"})
        try:
            docs = self.body()
            self.send(200, {"saved": save(self.db, docs if isinstance(docs, list) else [docs])})
        except (ValueError, KeyError, TypeError) as err:
            self.send(400, {"error": str(err)})

    def do_PUT(self):
        r, arg = self.route()
        if r != "doc":
            return self.send(404, {"error": "not found"})
        try:
            d = self.body()
            d["id"] = arg
            self.send(200, {"saved": save(self.db, [d])})
        except (ValueError, KeyError, TypeError) as err:
            self.send(400, {"error": str(err)})

    def do_DELETE(self):
        r, _ = self.route()
        if r != "docs":
            return self.send(404, {"error": "not found"})
        with self.db:
            self.db.execute("DELETE FROM documents")
        self.send(204)

    def log_message(self, fmt, *args):
        if "--quiet" not in sys.argv:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=os.path.join(HERE, "disconer.db"), help="SQLite database file")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer")
    ap.add_argument("--import", dest="imp", metavar="FOLDER", help="import a CADEC-style folder, then start")
    ap.add_argument("--export-ann", metavar="FOLDER", help="write all documents as .txt + .ann, then exit")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    db = connect(a.db)
    if a.imp:
        import_folder(db, a.imp)
    if a.export_ann:
        return export_ann(db, a.export_ann)
    Handler.db = db
    srv = HTTPServer((a.host, a.port), Handler)
    print(f"DiscoNER running at http://{'localhost' if a.host == '127.0.0.1' else a.host}:{a.port}  (database: {a.db})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
