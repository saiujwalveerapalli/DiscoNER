# DiscoNER

An interactive web tool for annotating **discontinuous named entities**, built for COM S 5790 (Natural Language Processing), Iowa State University, Fall 2026.

**Live app:** https://saiujwalveerapalli.github.io/DiscoNER/

A discontinuous entity is one entity split into pieces by other words. In "pain in my legs and arms", the side effect *pain … arms* has two pieces. DiscoNER stores an entity as a type plus a list of character spans, links its pieces with an arc, and draws overlapping entities as stacked underlines.

## Features

**Display and annotation**
- In-text display: arcs link the pieces of one entity; overlapping entities get one underline each
- Mouse-only annotation: create, add a piece (*Add as another piece*), change type, remove a piece, delete
- Multiple entity types (CADEC: ADR, Drug, Disease, Symptom, Finding) plus your own types and colors
- Undo / redo
- Any language: word snapping works for Latin, Cyrillic, Devanagari, Arabic (right to left), and Chinese, Japanese and Thai (no spaces)

**Input and output**
- Open `.txt`, `.html` (visible text only, tables as `cell | cell`, images as `[image: alt text]`, scripts never run), `.md`, `.json`, or a CADEC/BRAT `.txt` + `.ann` pair
- Save as JSON, BRAT `.ann`, or an annotated HTML page that opens in any browser and can be reopened in DiscoNER
- Open files from Google Drive (direct picker needs Google API keys in the `GDRIVE` settings; otherwise use Google Drive for desktop)

**Large data**
- Long documents are split into pages at paragraph breaks no entity crosses (tested on 5.8 million characters)
- **Open folder** loads a whole folder (e.g. all of CADEC) into a document database in the browser, with a document list, search and autosave
- Optional `server.py`: the same, with an SQLite database on your computer

**Evaluation**
- **Compare with gold**: precision, recall and F1 (strict, ignoring type, discontinuous only), missed and extra entities, time spent
- **Batch evaluate**: score a whole folder of predictions (e.g. from an NER model) against a folder of gold files, with a CSV per document

## Usage

Open the live app in Chrome, click **Open file** (one document) or **Open folder** (many), annotate, and download.

### Optional server with SQLite

Needs only Python 3 (no packages):

```
python3 server.py --import "path/to/CADEC"    # load CADEC (text/ + original/) into disconer.db
python3 server.py                             # start at http://localhost:8000
python3 server.py --export-ann out_folder     # write every document as .txt + .ann
```

Open http://localhost:8000; the app detects the server and saves to SQLite automatically. Stop with Control+C.

## Scripts

- `corpus_test.py`: runs the app's own code on every CADEC post (load, render, export, re-import, compare). Needs Playwright: `pip install playwright && python3 -m playwright install chromium`, then `python3 corpus_test.py "path/to/CADEC"`
- `baseline_model.py`: a simple dictionary NER model for CADEC, used to demonstrate batch evaluation. `python3 baseline_model.py "path/to/CADEC" out` writes `out/pred` and `out/gold`; load both folders in **Batch evaluate**

## Data

CADEC (Karimi et al., 2015) is not included because of its licence. Load it from your own copy.

## Team

Sai Ujwal Veerapalli, Mattia Schina, Giuliano Pitari
