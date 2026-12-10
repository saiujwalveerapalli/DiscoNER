# DiscoNER

**DiscoNER** is a web application for annotating **discontinuous named entities**: entities whose words are not next to each other in the text. It was built for COM S 5790 (Natural Language Processing), Iowa State University, Fall 2026.

In *"productive cough with white or bloody sputum"* there are two entities, *cough … white … sputum* and *cough … bloody sputum*. Both are split by other words, and both share the word *cough*. Common annotation tools store an entity as one continuous span of text, so they cannot represent this. DiscoNER can: you select the pieces with the mouse, DiscoNER links them with arcs, and saves the result as JSON.

---

## Contents
1. [What the app does](#1-what-the-app-does)
2. [How it works](#2-how-it-works)
3. [Install](#3-install)
4. [Start and stop](#4-start-and-stop)
5. [Using the app](#5-using-the-app)
6. [The model trained on CADEC](#6-the-model-trained-on-cadec)
7. [Optional: local LLM, Google Drive, PostgreSQL](#7-optional-local-llm-google-drive-postgresql)
8. [The JSON format](#8-the-json-format)
9. [Project files](#9-project-files)
10. [API](#10-api)
11. [Tests](#11-tests)
12. [Troubleshooting](#12-troubleshooting)
13. [Limitations](#13-limitations)

---

## 1. What the app does

| | |
|---|---|
| **Input** | Any document: PDF, HTML, Word (.docx), plain text, DiscoNER JSON, BRAT `.txt` + `.ann` (the CADEC format), or a `.zip` containing any of these. Any language (tested: English, Italian, Hindi, Chinese). Tables and images are kept. |
| **Annotation** | Mouse only: drag over words to create an entity, add more pieces to make it discontinuous, change its type, move the edges of a piece, delete. Overlapping entities are shown as stacked underlines, and pieces of the same entity are linked by arcs. |
| **Model** | A model trained on CADEC annotates the same document. Its suggestions appear dashed in the text and can be added with one click. The app shows where you and the model agree or disagree. |
| **Storage** | Every document and annotation is saved automatically in a database, organised in collections. Large collections (hundreds of thousands of documents) are supported. |
| **Output** | JSON (or BRAT `.ann`) for one document or a whole collection: for each entity, its type and the character positions of all its pieces. This is training data for NER models. |

The two use cases of the assignment:
- **Use case 1**: upload a raw `.txt` (or PDF, HTML, Word), annotate it, download JSON.
- **Use case 2**: upload a JSON that already contains entities, see them, add / delete / modify entities, download JSON.

---

## 2. How it works

```
 Browser (index.html)                        Server (Python, FastAPI)                   Storage
 ─────────────────────                       ────────────────────────                   ───────
  Library: collections, search,   ── HTTP ──▶  /api/documents   upload, list, save  ──▶  Database
           upload (drag & drop)                  text extraction from PDF/HTML/Word        (SQLite file, or
  Document: text, tables, images,                 /api/jobs        background tasks          PostgreSQL)
           entities, arcs                         /api/.../predict run a model        ──▶  Google Drive
  Side panels: model, entity,     ◀── JSON ──     /api/.../export  JSON / BRAT / zip        (optional copies)
           types, entity list
                                                 Models
                                                  ├─ trained on CADEC  (backend/w2ner.py, PyTorch)
                                                  └─ local LLM         (backend/llm.py, Ollama, optional)
```

**The browser app** (`index.html`) is a single HTML/JavaScript file. It draws the text, the underlines, the type labels and the arcs, and turns mouse selections into character positions. Selections snap to whole words in any script: Devanagari vowel signs stay attached to their word, and each Chinese character counts as one word. If it is opened without the server (as a file, or from GitHub Pages), it still works in the browser only: it opens `.txt`, `.html`, `.md`, `.json` and `.txt` + `.ann` files, can keep a whole folder in the browser database (**Open folder**, IndexedDB, autosave), and can open files from **Google Drive** (picker). Long documents are split into **pages** of about 20,000 characters, cut only where no entity, table or image crosses, so editing stays fast (about 0.05 s per edit on a 578,000-character document). HTML input is parsed without running any of its scripts.

**The server** (`backend/`) stores documents and annotations in a database.
- It extracts text from uploaded files, together with their tables and images.
- Long tasks run as background jobs: a large upload, or running the model on a whole collection. The browser shows their progress and never freezes.
- Every edit is saved automatically about one second after it is made. A version number prevents two people from overwriting each other's work.

**Representation of an entity.** An entity is a type plus a list of character spans, for example `{"type": "Symptom", "spans": [[27, 32], [38, 43], [54, 60]]}`. One span means a continuous entity; two or more spans mean a discontinuous one. The same format is used in the browser, in the database, in the JSON files, and in the model's output.

**The model** treats discontinuous NER as a **graph over the words of a sentence**, as in W2NER (Li et al., 2022). For every pair of words it predicts one of three labels:
- **NNW** (*next neighbouring word*): the second word follows the first one inside the same entity;
- **THW-type** (*tail-head word*): an edge from the last word of an entity back to its first word, carrying the entity type;
- nothing.

Each entity is then a cycle in this graph: head → … → tail along NNW edges, closed by the THW edge. This representation handles discontinuous and overlapping entities. The words are encoded with XLM-RoBERTa, a multilingual transformer, so the model trained on English CADEC also runs on other languages. It is trained once on CADEC (Colab notebook) and then annotates any document the user uploads.

---

## 3. Install

You need **Python 3.10 or newer** (check with `python3 --version`, or `python --version` on Windows) and about 3 GB of disk space for the model libraries.

**macOS / Linux**
```bash
cd DiscoNER
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt            # the app
pip install -r backend/requirements-model.txt      # PyTorch + Transformers, to run the trained model
```

**Windows (PowerShell)**
```powershell
cd DiscoNER
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
pip install -r backend\requirements-model.txt
```

Then put the trained model in `DiscoNER/data/ner_model/` (see [section 6](#6-the-model-trained-on-cadec)). The app also works without it; only the **Model** panel stays empty.

---

## 4. Start and stop

From the `DiscoNER` folder, with the virtual environment active:
```bash
uvicorn backend.app:app --port 8000
```
Open **http://localhost:8000** in Chrome, Firefox, Edge or Safari. Stop the server with **Ctrl+C** in the terminal.

- The database is the file `data/disconer.db`. Delete the `data` folder to start from an empty database (keep `data/ner_model`).
- To let other computers on the same network use it: `uvicorn backend.app:app --host 0.0.0.0 --port 8000`, then open `http://<your-ip>:8000`.
- Interactive API documentation: http://localhost:8000/docs.

---

## 5. Using the app

The screen has three columns: the **Library** on the left, the **document** in the middle, and the panels on the right (**Model**, selected entity, **Entity types**, **Entities**).

### Library: collections and documents
- **Collections** group documents, for example *CADEC* or *Clinical notes*. Choose one in the menu, or click **New**.
- **Add documents**: drop files on the dashed box, or click *choose files*. You can select many files at once, or a `.zip` (the whole CADEC corpus uploads in about a second). A progress counter is shown while the server extracts the text.
- **Find documents**: search by name, filter by status (*new*, *in progress*, *done*), or show only documents with discontinuous entities. The list is paginated, 50 documents per page.
- Each row shows the format, the number of entities and the status. ✕ deletes a document: click it twice to confirm.
- **Export collection** downloads every document of the collection as JSON in a zip, with its images.

### Annotating
| To… | Do this |
|---|---|
| Create an entity | Drag across the words; a menu opens; click a type. |
| Make it discontinuous | Click the entity (its highlight or its label), drag across the next piece, choose **Add as another piece of T…**. Repeat for more pieces. |
| Annotate overlapping entities | Just create them: each gets its own underline. Clicking the shared text again cycles through the entities there. |
| Change the type | Click the entity, then a type in the right panel. |
| Move the edges of a piece | Click the entity; next to each piece, ⟵ ⟶ move its start or end by one word. |
| Remove a piece / the entity | ✕ next to the piece / **Delete T…**, or the **Delete** key. |
| Undo / redo | **Undo** / **Redo** buttons, or Ctrl+Z / Ctrl+Y. |
| Finish a document | **Mark as done** (or **Reopen**). |

When an entity is selected, the other entities fade and its pieces are numbered 1, 2, 3… in the text.

**Entity types.**
- Add a type with a name and a colour.
- Click the colour square to hide or show a type in the text.
- Click the type name to write a short description; the LLM reads it.
- A type can be removed when no entity uses it.

**Tables and images.** Tables from HTML and Word files are drawn as tables, and the text of their cells can be annotated like any other text. Images are shown in the document; their caption is annotatable text.

**Saving.** There is no save button. The indicator at the top shows *Unsaved changes*, then *Saving…*, then *Saved*. If the connection drops, the app retries by itself.

### The Model panel
1. Choose the model (**Trained on CADEC**, or the **Local LLM** if installed) and click **Run model**. For a whole collection, click **Whole collection**; it runs in the background.
2. The model's entities that you have not annotated appear **dashed** in the text. Click one to add it, or use **Add** / **Add all** in the panel.
3. The panel shows the **agreement** between you and the model as F1, computed three ways: on type and pieces, on pieces only, and on discontinuous entities only. It also lists the entities **only in yours**. These are worth checking, since they are either model mistakes or your own.

The model is a second opinion, not the truth. For new text there is no answer key: the human annotation is the reference being created.

### Download
- **Download JSON**: the current document in the [DiscoNER JSON format](#8-the-json-format).
- **Download .ann**: the same entities in BRAT format, as in CADEC.
- **Download HTML**: a standalone page that shows the annotated text with its arcs; the JSON is embedded, so opening it again in DiscoNER restores the annotation.

### Evaluate vs. reference (optional)
Scores the current annotation against another file of the same document: a colleague's annotation, to measure agreement between annotators, or CADEC's expert annotation, to measure annotation accuracy. It reports precision, recall and F1, the missed and extra entities, and the time spent.

### Batch evaluate
Scores a whole folder of predictions against a folder of gold files (`.ann` or `.json`, matched by name): micro precision, recall and F1 (strict, ignoring type, discontinuous only), per type and per document, downloadable as CSV.

---

## 6. The model trained on CADEC

**Train (once, on Google Colab with a GPU):**
1. Open `training/train_cadec_model.ipynb` in Colab and choose *Runtime → Change runtime type → GPU*.
2. In the Files panel, upload `backend/w2ner.py` and the CADEC zip (the one with the `text/` and `original/` folders).
3. Run all cells (about 30–60 minutes). The notebook:
   - splits CADEC by post into 70% train, 15% validation and 15% test (875 / 187 / 188 posts, fixed seed);
   - trains for up to 10 epochs and keeps the epoch with the best validation F1;
   - prints precision, recall and F1 on the test posts: overall, for discontinuous entities, and for each type;
   - downloads `ner_model.zip` (about 0.5 GB).

**Install in the app:** unzip `ner_model.zip` inside `DiscoNER/data/`, so that `DiscoNER/data/ner_model/config.json` exists, then restart the server. The Model panel shows *Trained on CADEC (test F1 …%)*. To keep the model somewhere else, set `DISCONER_NER_MODEL=/path/to/ner_model`.

**Baseline for comparison.** `baseline_model.py` is a dictionary model (longest match of the entity strings seen in the training posts). It uses the same split and the same scoring as the notebook, so its numbers are directly comparable with the trained model:
```
python3 baseline_model.py /path/to/cadec [/path/to/output]
```
On the 188 test posts: strict P 54.2, R 48.0, **F1 50.9**; ignoring type F1 56.7; discontinuous F1 0.0 (it cannot produce discontinuous entities). With an output folder it also writes `pred/` and `gold/` `.ann` files for the Batch evaluate dialog.

**Scoring.** CADEC sometimes splits adjacent words into separate pieces: *uterine* and *cramping* instead of *uterine cramping*. Before comparing, pieces separated only by spaces are merged, in both the gold annotation and the predictions. After this merge, 723 of CADEC's 1,066 discontinuous entities remain truly discontinuous.

---

## 7. Optional: local LLM, Google Drive, PostgreSQL

### Local LLM (for entity types other than CADEC's)
1. Install Ollama from https://ollama.com (version 0.5 or later).
2. Run `ollama pull qwen2.5:7b` (about 4.7 GB). On a computer with little memory, use `qwen2.5:3b` and start the server with `DISCONER_LLM_MODEL=qwen2.5:3b`.
3. Start DiscoNER. *Local LLM* appears in the Model panel.

The LLM uses your entity types and their descriptions, plus a few already-annotated examples (from the same collection, from another collection such as CADEC, or none). It runs entirely on your computer.

To compare it with the trained model on the same CADEC test posts:
```bash
python3 evaluate_model.py /path/to/cadec --k 0 3
```

### Google Drive
1. In [Google Cloud Console](https://console.cloud.google.com/), create a project and enable the **Google Drive API**.
2. Go to *APIs & Services → OAuth consent screen*, choose *External*, and add your Google account as a test user.
3. Go to *Credentials → Create credentials → OAuth client ID → Desktop app*, and download the JSON as `client_secret.json`. Never commit it.
4. Authorise once, then start the server with the same variable:
```bash
export DISCONER_DRIVE_CLIENT_SECRET=client_secret.json    # Windows: $env:DISCONER_DRIVE_CLIENT_SECRET="client_secret.json"
python -m backend.drive_auth                               # opens the browser once; saves data/drive_token.json
uvicorn backend.app:app --port 8000
```
DiscoNER creates a `DiscoNER` folder in Drive with three subfolders:
- `originals/`: the uploaded files;
- `annotations/`: one JSON per document, updated at every save;
- `backups/`: database copies, made from **Back up** in the Library.

To use an existing folder, set `DISCONER_DRIVE_FOLDER=<folder id>` (the last part of the folder's URL).

### PostgreSQL (very large or shared deployments)
SQLite is enough for hundreds of thousands of documents. In our test with 100,000 documents and 729,000 entities, a page of the list loads in 9–40 ms. For a server shared by many users:
```bash
pip install "psycopg[binary]"
export DISCONER_DB=postgresql+psycopg://user:password@host:5432/disconer
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

### All settings
| Variable | Default | Meaning |
|---|---|---|
| `DISCONER_DATA` | `DiscoNER/data` | folder of the SQLite database, Drive token and model |
| `DISCONER_DB` | SQLite in `DISCONER_DATA` | database URL (e.g. PostgreSQL) |
| `DISCONER_NER_MODEL` | `data/ner_model` | folder of the trained model |
| `DISCONER_OLLAMA_URL` | `http://localhost:11434` | Ollama address |
| `DISCONER_LLM_MODEL` | `qwen2.5:7b` | Ollama model |
| `DISCONER_DRIVE_CLIENT_SECRET` | – | enables Google Drive (OAuth) |
| `DISCONER_DRIVE_SERVICE_ACCOUNT` | – | enables Google Drive (service account) |
| `DISCONER_DRIVE_FOLDER` | new `DiscoNER` folder | Drive folder to use |

---

## 8. The JSON format

One file per document. Offsets count **Unicode code points** (as in Python and BRAT); the start is included and the end is excluded. (The `layout` part of the example below comes from a longer document with a table and an image.)
```json
{
  "text": "Patient reports productive cough with white or bloody sputum.",
  "entity_types": [{"name": "Symptom", "color": "#d9900b", "description": "a symptom of the illness"}],
  "entities": [
    {"id": "T1", "type": "Symptom", "spans": [[27, 32], [38, 43], [54, 60]],
     "fragments": ["cough", "white", "sputum"], "text": "cough … white … sputum", "discontinuous": true},
    {"id": "T2", "type": "Symptom", "spans": [[27, 32], [47, 60]],
     "fragments": ["cough", "bloody sputum"], "text": "cough … bloody sputum", "discontinuous": true}
  ],
  "layout": [
    {"type": "table", "start": 70, "end": 120, "rows": [[[70, 74], [75, 86]], [[87, 94], [95, 120]]]},
    {"type": "image", "start": 121, "end": 150, "asset": "img1.png"}
  ]
}
```
| Field | Meaning |
|---|---|
| `text` | the document text (extracted from PDF / HTML / Word) |
| `entity_types` | the types: `name`, display `color`, optional `description` |
| `entities[].id` | identifier shown in the app (T1, T2, …) |
| `entities[].type` | one of the entity types |
| `entities[].spans` | **the entity**: sorted, non-overlapping `[start, end]` pairs; more than one pair = discontinuous |
| `entities[].fragments`, `text`, `discontinuous` | derived from `spans`, only for readability; ignored when the file is loaded |
| `entities[].note` | optional note (BRAT AnnotatorNotes) |
| `layout` | optional: table cells (`rows` of `[start, end]`) and image captions, as ranges of `text`. In the text, cells are separated by a tab and rows by a line break, so a table still reads naturally without the layout |

When loading, DiscoNER also accepts `start`/`end` instead of `spans`, `label` instead of `type`, and `annotations` instead of `entities`.

---

## 9. Project files
```
DiscoNER/
├── index.html                  the browser app (works alone, or served by the backend)
├── backend/
│   ├── app.py                  the server: API, upload, save, export, models, Drive
│   ├── db.py                   database tables: collections, documents, entities, images, predictions, jobs
│   ├── extract.py              text, tables and images from PDF / HTML / Word / JSON / BRAT / zip
│   ├── jobs.py                 background jobs with progress
│   ├── w2ner.py                the model: word splitting, NNW/THW labels, network, decoding, scoring
│   ├── llm.py                  the optional local LLM (Ollama)
│   ├── drive.py, drive_auth.py Google Drive storage
│   ├── requirements.txt        libraries of the app
│   └── requirements-model.txt  PyTorch + Transformers for the trained model
├── training/
│   ├── train_cadec_model.ipynb Colab notebook that trains the model on CADEC
│   └── make_notebook.py        generates the notebook
├── baseline_model.py           dictionary baseline on the same CADEC test posts
├── evaluate_model.py           LLM on the CADEC test posts (comparison with the trained model)
├── corpus_test.py              the browser app on all 1,250 CADEC posts (lossless load/save check)
├── examples/                   sample files: PDF, HTML, Word, TXT in 4 languages, JSON, tables and images
├── tests/                      automatic tests (pytest)
└── data/                       created at run time: database, trained model, Drive token (not in git)
```

---

## 10. API
| Method and path | What it does |
|---|---|
| `POST /api/documents` | upload files (`files`, `collection`); returns a job id (`?wait=true` waits for the result) |
| `GET /api/jobs/{id}` | progress of a background job |
| `GET /api/documents` | list, with `collection_id`, `q` (name), `contains` (text), `status`, `discontinuous`, `sort`, `offset`, `limit` |
| `GET /api/documents/{id}` | text, entity types, entities and layout |
| `GET /api/documents/{id}/assets/{name}` | an image of the document |
| `PUT /api/documents/{id}` | save entities, types and `status`; `version` prevents overwriting someone else's save |
| `DELETE /api/documents/{id}` | delete a document |
| `GET /api/documents/{id}/export?format=json\|ann` | download one document |
| `GET /api/model` | which models are available (trained, LLM) |
| `POST /api/documents/{id}/predict` | run a model on a document (`model`: `trained` or `llm`) |
| `GET /api/documents/{id}/prediction` | the model's latest entities for a document |
| `POST /api/collections/{id}/predict` | run a model on a whole collection in the background |
| `GET /api/collections`, `POST`, `DELETE /api/collections/{id}` | manage collections |
| `GET /api/collections/{id}/export?format=json\|ann` | download a whole collection as a zip |
| `GET /api/stats` | documents by status, entities and discontinuous entities by type |
| `GET /api/drive`, `POST /api/drive/backup`, `POST /api/drive/import` | Google Drive status, database backup, import a Drive folder |

---

## 11. Tests
```bash
pip install pytest httpx reportlab pillow
python -m pytest tests -q                   # 24 tests: formats, languages, tables/images, jobs, conflicts,
                                            # trained model (tiny stand-in), LLM (fake Ollama), Drive (fake Drive)
python3 corpus_test.py /path/to/cadec       # the browser app on all 1,250 CADEC posts
```

---

## 12. Troubleshooting
| Problem | Solution |
|---|---|
| `Address already in use` | Another program uses port 8000: start with `--port 8001` and open http://localhost:8001. |
| The page has no Library panel | You opened `index.html` as a file. Start the server and open http://localhost:8000. |
| Model panel: *No trained model in …* | Unzip `ner_model.zip` so that `data/ner_model/config.json` exists, and restart the server. |
| Model panel: *Install the model libraries* | `pip install -r backend/requirements-model.txt` |
| *Ollama is not running* | Start the Ollama app, then `ollama pull qwen2.5:7b`. |
| A PDF gives *no extractable text* | It is a scanned image; DiscoNER needs PDFs with selectable text. |
| Errors about missing columns after an update | The database was created by an older version: delete `data/disconer.db` (keep `data/ner_model`). |
| *Changed elsewhere: reopen the document* | Someone else saved the same document; click it in the Library to load their version. |
| Google Drive: *last sync failed* | Hover over the message; usually the token expired: run `python -m backend.drive_auth` again. |

---

## 13. Limitations
- The trained model knows only CADEC's five types (ADR, Drug, Disease, Symptom, Finding), and it was trained on English patient posts. It also runs on other domains and languages, but less accurately. For other entity types, use the LLM, or retrain the notebook on your own annotations exported from DiscoNER.
- Tables in PDFs are extracted as plain text, because PDFs do not record table cells. Tables in HTML and Word files keep their structure.
- Text inside images is not read (no OCR).
- A selection cannot start in one table cell and end in another.
