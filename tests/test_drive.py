"""Google Drive integration, tested against an in-memory fake of the Drive v3 API."""
import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend import app as app_module
from backend.drive import DriveStore

HERE = Path(__file__).resolve().parent


class _Call:
    def __init__(self, fn):
        self.fn = fn

    def execute(self):
        return self.fn()


class FakeFiles:
    """Stores files in a dict, like Drive would: id -> {name, mimeType, parents, data}."""
    def __init__(self):
        self.store, self.n = {}, 0

    def _new_id(self):
        self.n += 1
        return f"id{self.n}"

    def list(self, q="", **kw):
        def run():
            hits = []
            for fid, f in self.store.items():
                if "mimeType = 'application/vnd.google-apps.folder'" in q and f["mimeType"] != "application/vnd.google-apps.folder":
                    continue
                if "name = '" in q and f"name = '{f['name']}'" not in q:
                    continue
                parents = [p for p in f["parents"] if f"'{p}' in parents" in q]
                if "in parents" in q and not parents:
                    continue
                hits.append({"id": fid, "name": f["name"], "mimeType": f["mimeType"], "size": len(f["data"])})
            return {"files": hits}
        return _Call(run)

    def create(self, body, media_body=None, **kw):
        def run():
            fid = self._new_id()
            data = media_body._fd.getvalue() if media_body is not None else b""
            self.store[fid] = {"name": body["name"], "mimeType": body.get("mimeType", media_body.mimetype() if media_body else ""),
                               "parents": body.get("parents", []), "data": data}
            return {"id": fid}
        return _Call(run)

    def update(self, fileId, media_body, **kw):
        def run():
            self.store[fileId]["data"] = media_body._fd.getvalue()
            return {"id": fileId}
        return _Call(run)


class FakeService:
    def __init__(self):
        self._files = FakeFiles()

    def files(self):
        return self._files


def fake_drive(monkeypatch):
    store = DriveStore()
    store.enabled = True
    store._service = FakeService()
    store.download = lambda fid: store._service._files.store[fid]["data"]
    monkeypatch.setattr(app_module, "drive", store)
    return store


def test_save_pushes_json_and_updates_same_file(monkeypatch, tmp_path):
    drv = fake_drive(monkeypatch)
    client = TestClient(app_module.app)
    res = client.post("/api/documents?wait=true", files=[("files", ("visit.txt", b"Lipitor gave me pain in legs and arms."))],
                      data={"collection": "DriveTest"}).json()
    doc_id = res["created"][0]["id"]
    drv.wait()
    files = drv._service._files.store
    names = {f["name"] for f in files.values()}
    assert {"DiscoNER", "originals", "visit.txt"} <= names            # original kept on Drive

    for version, spans in [(1, [[0, 7]]), (2, [[0, 7], [24, 28]])]:
        client.put(f"/api/documents/{doc_id}", json={"version": version,
                                                     "entities": [{"id": "T1", "type": "Drug", "spans": spans}]})
        drv.wait()
    json_files = [f for f in files.values() if f["name"].endswith(".json")]
    assert len(json_files) == 1                                         # updated in place, not duplicated
    saved = json.loads(json_files[0]["data"])
    assert saved["entities"][0]["fragments"] == ["Lipitor", "legs"]
    assert drv.status()["last_error"] is None


def test_backup_and_import_from_drive_folder(monkeypatch, tmp_path):
    drv = fake_drive(monkeypatch)
    client = TestClient(app_module.app)
    r = client.post("/api/drive/backup").json()
    assert r["file"].endswith(".db") and r["bytes"] > 0

    subprocess.run([sys.executable, str(HERE / "make_samples.py"), str(tmp_path)], check=True, capture_output=True)
    folder = drv._service._files.create({"name": "to annotate", "mimeType": "application/vnd.google-apps.folder"}).execute()["id"]
    for p in sorted(tmp_path.iterdir()):
        drv._service._files.store[f"f-{p.name}"] = {"name": p.name, "mimeType": "application/octet-stream",
                                                    "parents": [folder], "data": p.read_bytes()}
    res = client.post("/api/drive/import?wait=true", json={"folder_id": folder, "collection": "From Drive"}).json()
    assert res["errors"] == [] and {d["format"] for d in res["created"]} == {"txt", "pdf", "html", "docx", "json"}


def test_drive_off_by_default():
    client = TestClient(app_module.app)
    st = client.get("/api/drive").json()
    assert st["enabled"] is False and st["hint"]
    assert client.post("/api/drive/backup").status_code == 400
