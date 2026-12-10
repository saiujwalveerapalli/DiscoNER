"""API tests: python -m pytest tests -q   (uses a temporary database)"""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import app

HERE = Path(__file__).resolve().parent
client = TestClient(app)


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    out = tmp_path_factory.mktemp("samples")
    subprocess.run([sys.executable, str(HERE / "make_samples.py"), str(out)], check=True, capture_output=True)
    return out


def upload(paths, collection="Test"):
    files = [("files", (p.name, p.read_bytes())) for p in paths]
    r = client.post("/api/documents?wait=true", files=files, data={"collection": collection})
    assert r.status_code == 201, r.text
    return r.json()


def test_health():
    r = client.get("/api/health").json()
    assert r["ok"] and r["database"] == "sqlite" and r["drive"]["enabled"] is False


def test_upload_every_format(samples):
    res = upload(sorted(samples.iterdir()), "Formats")
    assert res["errors"] == []
    assert {d["format"] for d in res["created"]} == {"txt", "pdf", "html", "docx", "json"}
    by_name = {d["name"]: d for d in res["created"]}
    assert by_name["annotated.json"]["n_entities"] == 2 and by_name["annotated.json"]["n_discontinuous"] == 1
    html = client.get(f"/api/documents/{by_name['note.html']['id']}").json()
    assert "cough with white or bloody sputum" in html["text"] and "not text" not in html["text"]
    pdf = client.get(f"/api/documents/{by_name['report.pdf']['id']}").json()
    assert pdf["text"].startswith("Case report\n") and "muscle cramps" in pdf["text"]


def test_unsupported_and_bad_files():
    files = [("files", ("a.exe", b"MZ")), ("files", ("b.json", b"{nope")), ("files", ("c.ann", b"T1\tADR 0 3\tabc")),
             ("files", ("d.pdf", b"%PDF-broken"))]
    res = client.post("/api/documents?wait=true", files=files, data={"collection": "Bad"}).json()
    assert res["created"] == [] and len(res["errors"]) == 4


def test_annotate_from_scratch_save_reload_export(samples):
    """Use case 1 through the API: raw text in, annotations saved in the database, JSON out."""
    doc = upload([samples / "note.txt"], "UC1")["created"][0]
    d = client.get(f"/api/documents/{doc['id']}").json()
    assert d["entities"] == [] and d["status"] == "new" and d["version"] == 1
    t = d["text"]
    ents = [{"id": "T1", "type": "Symptom", "spans": [[t.index("cough"), t.index("cough") + 5],
                                                     [t.index("white"), t.index("white") + 5],
                                                     [t.index("sputum"), t.index("sputum") + 6]]},
            {"id": "T2", "type": "Drug", "spans": [[t.index("Lipitor"), t.index("Lipitor") + 7]]}]
    r = client.put(f"/api/documents/{doc['id']}", json={"entities": ents, "version": 1}).json()
    assert r["version"] == 2 and r["status"] == "in_progress" and r["n_entities"] == 2
    again = client.get(f"/api/documents/{doc['id']}").json()
    assert [e["spans"] for e in again["entities"]] == [e["spans"] for e in ents]
    out = client.get(f"/api/documents/{doc['id']}/export?format=json")
    assert out.headers["content-disposition"].endswith('note_annotated.json"')
    j = out.json()
    assert j["entities"][0]["fragments"] == ["cough", "white", "sputum"] and j["entities"][0]["discontinuous"]
    ann = client.get(f"/api/documents/{doc['id']}/export?format=ann").text
    assert "T1\tSymptom" in ann and ";" in ann.splitlines()[0]


def test_conflict_and_validation(samples):
    doc = upload([samples / "note.txt"], "Conflicts")["created"][0]
    ok = {"entities": [{"id": "T1", "type": "Drug", "spans": [[0, 7]]}], "version": 1}
    assert client.put(f"/api/documents/{doc['id']}", json=ok).status_code == 200
    assert client.put(f"/api/documents/{doc['id']}", json=ok).status_code == 409       # stale version
    bad = {"entities": [{"id": "T1", "type": "Drug", "spans": [[5, 99999]]}]}
    assert client.put(f"/api/documents/{doc['id']}", json=bad).status_code == 422
    dup = {"entities": [{"id": "T1", "type": "Drug", "spans": [[0, 3]]}, {"id": "T1", "type": "Drug", "spans": [[4, 6]]}]}
    assert client.put(f"/api/documents/{doc['id']}", json=dup).status_code == 422
    done = client.put(f"/api/documents/{doc['id']}", json={"entities": [], "status": "done"}).json()
    assert done["status"] == "done"


def test_list_search_pagination_stats(samples):
    res = upload(sorted(samples.iterdir()), "Paging")
    col = res["collection_id"]
    page = client.get(f"/api/documents?collection_id={col}&limit=2").json()
    n = len(list(samples.iterdir()))
    assert page["total"] == n and len(page["items"]) == 2
    page2 = client.get(f"/api/documents?collection_id={col}&limit=2&offset={n - 1}").json()
    assert len(page2["items"]) == 1
    assert client.get(f"/api/documents?collection_id={col}&q=summary").json()["total"] == 1
    assert client.get(f"/api/documents?collection_id={col}&contains=muscle cramps").json()["total"] == 1
    assert client.get(f"/api/documents?collection_id={col}&discontinuous=true").json()["total"] == 1
    st = client.get(f"/api/stats?collection_id={col}").json()
    assert st["documents"] == n and st["entities"] == 2 and st["discontinuous"] == 1
    cols = {c["name"]: c for c in client.get("/api/collections").json()}
    assert cols["Paging"]["n_documents"] == n


def test_collection_export_and_delete(samples):
    res = upload(sorted(samples.iterdir()), "Export")
    col = res["collection_id"]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/collections/{col}/export?format=ann").content))
    names = z.namelist()
    n = len(list(samples.iterdir()))
    assert sum(x.endswith(".ann") for x in names) == n and sum(x.startswith("images/") for x in names) == 2
    doc_id = res["created"][0]["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/collections/{col}").status_code == 200
    assert client.get(f"/api/documents?collection_id={col}").json()["total"] == 0


def test_brat_pair_and_zip():
    text = "I had severe pain in my legs and arms."
    ann = "T1\tADR 13 28\tpain in my legs\nT2\tADR 13 17;33 37\tpain arms\n#1\tAnnotatorNotes T2\tPain in arms\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("cadec/text/POST.1.txt", text)
        z.writestr("cadec/original/POST.1.ann", ann)
        z.writestr("cadec/meddra/POST.1.ann", "TT1\t10033371 13 28\tpain in my legs\n")   # must be ignored
        z.writestr("__MACOSX/._POST.1.txt", "junk")
    res = client.post("/api/documents?wait=true", files=[("files", ("cadec.zip", buf.getvalue()))],
                      data={"collection": "CADEC mini"}).json()
    assert res["errors"] == [] and len(res["created"]) == 1
    d = client.get(f"/api/documents/{res['created'][0]['id']}").json()
    assert d["entities"][1] == {"id": "T2", "type": "ADR", "spans": [[13, 17], [33, 37]], "note": "Pain in arms"}


def test_tables_and_images(samples):
    res = upload([samples / "trial.html", samples / "trial.docx"], "Layout")
    for d in res["created"]:
        assert d["n_tables"] == 1 and d["n_images"] == 1
        doc = client.get(f"/api/documents/{d['id']}").json()
        t, table = doc["text"], doc["layout"][0]
        assert [t[s:e] for s, e in table["rows"][1]][:2] == ["Lipitor", "pain in legs and arms"]
        img = doc["layout"][1]
        assert t[img["start"]:img["end"]] == "Figure 1. Muscle pain by week"
        r = client.get(f"/api/documents/{d['id']}/assets/{img['asset']}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
        # an entity inside a table cell is saved and exported like any other
        s0 = t.index("pain in legs")
        client.put(f"/api/documents/{d['id']}", json={"entities": [{"id": "T1", "type": "ADR", "spans": [[s0, s0 + 4], [t.index("arms", s0), t.index("arms", s0) + 4]]}]})
        j = client.get(f"/api/documents/{d['id']}/export").json()
        assert j["layout"] == doc["layout"] and j["entities"][0]["fragments"] == ["pain", "arms"]


def test_other_languages_keep_offsets(samples):
    res = upload([samples / "nota_it.txt", samples / "note_hi.txt", samples / "note_zh.txt"], "Languages")
    for d in res["created"]:
        doc = client.get(f"/api/documents/{d['id']}").json()
        t = doc["text"]
        word = {"nota_it.txt": "braccia", "note_hi.txt": "दर्द", "note_zh.txt": "疼"}[d["name"]]
        i = t.index(word)
        client.put(f"/api/documents/{d['id']}", json={"entities": [{"id": "T1", "type": "ADR", "spans": [[i, i + len(word)]]}]})
        j = client.get(f"/api/documents/{d['id']}/export").json()
        assert j["entities"][0]["fragments"] == [word]          # offsets are Unicode code points
        ann = client.get(f"/api/documents/{d['id']}/export?format=ann").text
        assert ann.split("\t")[2].strip() == word


def test_upload_runs_in_background_job(samples):
    files = [("files", (p.name, p.read_bytes())) for p in sorted(samples.iterdir())]
    r = client.post("/api/documents", files=files, data={"collection": "Async"})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    import time
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "done" and job["done"] == job["total"] > 0
    assert len(job["result"]["created"]) == len(files) and job["result"]["errors"] == []
