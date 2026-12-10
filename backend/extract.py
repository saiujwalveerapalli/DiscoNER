"""Turn uploaded files into documents (text + optional entities).

Supported inputs:
  .txt               plain text, annotated from scratch
  .pdf               text extracted page by page (pypdf)
  .html / .htm       visible text, one line per block element; tables and images kept (BeautifulSoup)
  .docx              paragraphs, tables and images in document order (python-docx)
  .json              DiscoNER JSON (text + entities), same rules as the browser app
  .txt + .ann        BRAT standoff pair, the format CADEC is distributed in
  .zip               any mix of the above (e.g. the whole CADEC corpus at once)
"""
import io
import json
import re
import zipfile
from pathlib import PurePosixPath

DEFAULT_TYPES = [
    {"name": "ADR", "color": "#d64545"}, {"name": "Drug", "color": "#2f6fde"},
    {"name": "Disease", "color": "#8a4fd8"}, {"name": "Symptom", "color": "#d9900b"},
    {"name": "Finding", "color": "#12937f"},
]
PALETTE = ["#d64545", "#2f6fde", "#8a4fd8", "#d9900b", "#12937f", "#c2418f", "#5a8f29", "#b8662a"]
TEXT_FORMATS = {".txt", ".pdf", ".html", ".htm", ".docx", ".json"}
MAX_FILE_BYTES = 50 * 1024 * 1024          # one uploaded file
MAX_ZIP_TOTAL_BYTES = 1024 * 1024 * 1024   # everything inside one zip, once unpacked


class ExtractError(ValueError):
    pass


# ---------------------------------------------------------------- helpers
def decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def default_types():
    return [dict(t) for t in DEFAULT_TYPES]


def norm_spans(spans):
    """Sort fragments and merge the ones that overlap (same rule as the browser app)."""
    out = []
    for s, e in sorted((int(a), int(b)) for a, b in spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def add_type(types, name):
    if not any(t["name"] == name for t in types):
        types.append({"name": name, "color": PALETTE[len(types) % len(PALETTE)]})


# ---------------------------------------------------------------- layout
class Builder:
    """Builds the document text and its layout. The text stays one plain string (entities are
    character offsets into it); the layout says which ranges are table cells or image captions:
      {"type": "table", "start": s, "end": e, "rows": [[[s, e], [s, e]], ...]}   cell ranges
      {"type": "image", "start": s, "end": e, "asset": "img1.png", "url"?: "..."} caption range
    In the text, the cells of a row are separated by a tab and rows by a line break, so a
    table still reads naturally when the layout is ignored (e.g. by a model)."""
    MIN_IMAGE_BYTES = 1500          # skip icons and spacer images
    MAX_IMAGES = 40

    def __init__(self):
        self.parts, self.n, self.layout, self.assets = [], 0, [], []

    def _add(self, s):
        self.parts.append(s)
        self.n += len(s)

    def _sep(self):
        if self.n:
            self._add("\n")

    def para(self, s):
        s = " ".join(s.split())
        if s:
            self._sep()
            self._add(s)

    def table(self, rows):
        rows = [[" ".join(str(c or "").split()) for c in r] for r in rows]
        rows = [r for r in rows if any(r)]
        if not rows:
            return
        width = max(len(r) for r in rows)
        self._sep()
        start, out = self.n, []
        for ri, row in enumerate(rows):
            if ri:
                self._add("\n")
            cells = []
            for ci in range(width):
                if ci:
                    self._add("\t")
                cs = self.n
                self._add(row[ci] if ci < len(row) else "")
                cells.append([cs, self.n])
            out.append(cells)
        self.layout.append({"type": "table", "start": start, "end": self.n, "rows": out})

    def image(self, data=None, mime=None, caption=None, url=None):
        if data is not None and (len(data) < self.MIN_IMAGE_BYTES or len(self.assets) >= self.MAX_IMAGES):
            return
        if data is None and not url:
            return
        caption = " ".join((caption or "").split()) or "[Image]"
        self._sep()
        s = self._add_ret(caption)
        block = {"type": "image", "start": s, "end": self.n}
        if data is not None:
            ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
                   "image/svg+xml": ".svg", "image/bmp": ".bmp", "image/tiff": ".tif"}.get(mime, ".bin")
            name = f"img{len(self.assets) + 1}{ext}"
            self.assets.append({"name": name, "mime": mime or "application/octet-stream", "data": data})
            block["asset"] = name
        else:
            block["url"] = url
        self.layout.append(block)

    def _add_ret(self, s):
        start = self.n
        self._add(s)
        return start

    def result(self):
        return "".join(self.parts), self.layout, self.assets


def valid_layout(layout, n):
    """Keep only well-formed layout blocks (used for JSON uploads)."""
    ok = []
    for b in layout if isinstance(layout, list) else []:
        try:
            if not (isinstance(b, dict) and 0 <= int(b["start"]) <= int(b["end"]) <= n):
                continue
            if b.get("type") == "table":
                rows = [[[int(c[0]), int(c[1])] for c in r] for r in b["rows"]]
                if all(int(b["start"]) <= c[0] <= c[1] <= int(b["end"]) for r in rows for c in r):
                    ok.append({"type": "table", "start": int(b["start"]), "end": int(b["end"]), "rows": rows})
            elif b.get("type") == "image":
                ok.append({k: b[k] for k in ("type", "start", "end", "asset", "url") if k in b})
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return ok


# ---------------------------------------------------------------- formats
def from_pdf(data: bytes):
    # pypdf follows the order of the PDF content stream, so two-column papers come out
    # column by column (pdfplumber reads across columns and drops spaces in tight text).
    # Tables in PDFs have no structure to recover: their text keeps the reading order.
    from pypdf import PdfReader
    b = Builder()
    try:
        reader = PdfReader(io.BytesIO(data))
        for pno, page in enumerate(reader.pages, 1):
            text = _join_pdf_lines(page.extract_text() or "")
            for par in text.split("\n"):
                b.para(par)
            try:
                images = list(page.images)
            except Exception:          # unsupported image encodings: keep the text
                images = []
            for img in images:
                ext = PurePosixPath(img.name).suffix.lower()
                mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                        ".tif": "image/tiff", ".tiff": "image/tiff", ".bmp": "image/bmp"}.get(ext)
                if mime:
                    b.image(img.data, mime, f"[Image, page {pno}]")
    except Exception as err:  # pypdf raises many different types on broken files
        raise ExtractError(f"could not read the PDF ({err.__class__.__name__})")
    text, layout, assets = b.result()
    if not text.strip() or all(blk["type"] == "image" for blk in layout) and not text.replace("[Image", "").strip():
        raise ExtractError("the PDF has no extractable text (it may be a scanned image)")
    return text, layout, assets


def _join_pdf_lines(page_text: str) -> str:
    """PDF text has a line break at the end of every printed line. Join the lines of a
    paragraph, keep a break after a short line that ends a sentence, and undo hyphenation."""
    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    if not lines:
        return ""
    full = sorted(len(l) for l in lines)[len(lines) // 2]   # typical line length
    out = lines[0]
    for prev, line in zip(lines, lines[1:]):
        if re.search(r"[A-Za-z]-$", prev) and line[:1].islower():
            out = out[:-1] + line                               # hy-\nphen -> hyphen
        elif (re.search(r"[.!?:。！？।]$", prev) and len(prev) < 0.85 * full) or len(prev) < 0.6 * full:
            out += "\n" + line                                  # end of a paragraph, or a heading
        elif _is_cjk(prev[-1:]) and _is_cjk(line[:1]):
            out += line                                         # Chinese/Japanese: no space between lines
        else:
            out += " " + line
    return out


def _is_cjk(ch):
    return bool(ch) and bool(re.match(r"[぀-ヿ㐀-䶿一-鿿豈-﫿　-〿＀-￯]", ch))


BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
              "header", "footer", "blockquote", "pre", "dt", "dd", "dl", "main", "aside", "figcaption",
              "caption", "address", "details", "summary", "form", "fieldset", "legend", "hr"}
SKIP_TAGS = {"head", "script", "style", "noscript", "template", "svg", "nav", "iframe", "button", "select", "option"}


def from_html(data: bytes):
    from bs4 import BeautifulSoup, NavigableString, Tag
    soup = BeautifulSoup(decode_text(data), "html.parser")
    b, buf = Builder(), []

    def flush():
        if buf:
            b.para("".join(buf))
            buf.clear()

    def image(tag, caption=None):
        src = tag.get("src") or ""
        alt = caption or tag.get("alt") or tag.get("title")
        m = re.match(r"data:(image/[\w+.-]+);base64,(.*)", src, re.S)
        if m:
            import base64
            try:
                b.image(base64.b64decode(m.group(2)), m.group(1), alt)
            except ValueError:
                pass
        elif re.match(r"https?://", src):
            b.image(None, None, alt, url=src)          # remote image: shown from its address
        elif alt:                                       # relative path we cannot reach: keep its description
            b.para(f"[Image: {alt}]")

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                if child.__class__.__name__ in ("Comment", "Doctype", "Declaration", "ProcessingInstruction", "CData"):
                    continue
                buf.append(str(child))
                continue
            if not isinstance(child, Tag) or child.name in SKIP_TAGS:
                continue
            if child.name == "br":
                flush()
            elif child.name == "table":
                flush()
                rows = [[c.get_text(" ") for c in tr.find_all(["td", "th"], recursive=False)]
                        for tr in child.find_all("tr")]
                if child.caption:
                    b.para(child.caption.get_text(" "))
                b.table(rows)
            elif child.name == "img":
                flush()
                image(child)
            elif child.name == "figure":
                flush()
                cap = child.find("figcaption")
                imgs = child.find_all("img")
                for i, img in enumerate(imgs):
                    image(img, cap.get_text(" ") if (cap and i == len(imgs) - 1) else None)
                if not imgs:
                    walk(child)
            elif child.name in BLOCK_TAGS:
                flush()
                walk(child)
                flush()
            else:
                walk(child)

    walk(soup.body or soup)
    flush()
    text, layout, assets = b.result()
    if not text.strip():
        raise ExtractError("the HTML page has no visible text")
    return text, layout, assets


def from_docx(data: bytes):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as err:
        raise ExtractError(f"could not read the Word file ({err.__class__.__name__})")
    b = Builder()
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    caption_re = re.compile(r"^\s*(fig(ure|ura|\.)?|image|immagine|chart|grafico|图|चित्र)\s*\S", re.I)
    pending = []                                  # images waiting for a caption paragraph

    def flush_images(caption=None):
        for k, (blob, mime) in enumerate(pending):
            b.image(blob, mime, caption if k == len(pending) - 1 else None)
        pending.clear()

    for el in d.element.body.iterchildren():
        if el.tag == W + "p":
            par = Paragraph(el, d)
            text = par.text.strip()
            if pending and text and caption_re.match(text):
                flush_images(text)                # "Figure 1. ..." right after a picture is its caption
                continue
            flush_images()
            for blip in el.iter(A + "blip"):
                part = d.part.related_parts.get(blip.get(R + "embed"))
                if part is not None:
                    pending.append((part.blob, part.content_type))
            if pending and text:                  # picture and text in the same paragraph
                flush_images(text)
            else:
                b.para(text)
        elif el.tag == W + "tbl":
            flush_images()
            table = Table(el, d)
            rows = []
            for row in table.rows:
                cells, last = [], None
                for cell in row.cells:            # merged cells repeat: keep them once
                    if cell._tc is last:
                        continue
                    last = cell._tc
                    cells.append(cell.text)
                rows.append(cells)
            b.table(rows)
    flush_images()
    text, layout, assets = b.result()
    if not text.strip():
        raise ExtractError("the Word file has no text")
    return text, layout, assets


def from_json(data: bytes):
    """DiscoNER JSON, plus the common variants the browser app accepts."""
    try:
        obj = json.loads(decode_text(data))
    except json.JSONDecodeError:
        raise ExtractError("not valid JSON")
    if not isinstance(obj, dict):
        raise ExtractError('the JSON must be an object with a "text" field')
    text = obj.get("text", obj.get("document"))
    if not isinstance(text, str):
        raise ExtractError('the JSON needs a "text" field with the document text')
    if isinstance(obj.get("entity_types"), list):
        types = []
        for i, t in enumerate(obj["entity_types"]):
            if isinstance(t, str):
                types.append({"name": t, "color": PALETTE[i % len(PALETTE)]})
            elif isinstance(t, dict) and t.get("name"):
                color = t.get("color") if re.fullmatch(r"#[0-9a-fA-F]{6}", str(t.get("color", ""))) else PALETTE[i % len(PALETTE)]
                types.append({"name": str(t["name"]), "color": color})
    else:
        types = default_types()
    entities, skipped, auto, seen = [], 0, 1, set()
    for r in obj.get("entities") or obj.get("annotations") or []:
        if not isinstance(r, dict):
            skipped += 1; continue
        etype = r.get("type") or r.get("label") or r.get("entity_type")
        spans = r.get("spans") or r.get("offsets")
        if spans is None and r.get("start") is not None:
            spans = [[r.get("start"), r.get("end")]]
        try:
            spans = [[int(s[0]), int(s[1])] if isinstance(s, (list, tuple)) else [int(s["start"]), int(s["end"])] for s in spans]
        except (TypeError, KeyError, ValueError, IndexError):
            skipped += 1; continue
        if not etype or not spans or any(not (0 <= s < e <= len(text)) for s, e in spans):
            skipped += 1; continue
        add_type(types, str(etype))
        eid = str(r["id"]) if r.get("id") else f"T{auto}"
        auto += 1
        if eid in seen:
            eid = f"{eid}_{len(entities)}"
        seen.add(eid)
        ent = {"id": eid, "type": str(etype), "spans": norm_spans(spans)}
        if r.get("note"):
            ent["note"] = str(r["note"])
        entities.append(ent)
    return text, entities, types, skipped, valid_layout(obj.get("layout"), len(text))


def parse_brat(text: str, ann: str):
    """BRAT standoff: 'T9<TAB>ADR 437 441;448 453<TAB>bit ... weird' (+ AnnotatorNotes)."""
    types, entities, notes = default_types(), [], {}
    skipped = mismatched = 0
    for line in re.split(r"\r?\n", ann):
        if not line.strip():
            continue
        cols = line.split("\t")
        if re.fullmatch(r"T\d+", cols[0]) and len(cols) >= 2:
            info = cols[1].strip()
            etype, _, offs = info.partition(" ")
            try:
                spans = [[int(x) for x in part.split()] for part in offs.split(";")]
            except ValueError:
                skipped += 1; continue
            if not etype or any(len(s) != 2 or not (0 <= s[0] < s[1] <= len(text)) for s in spans):
                skipped += 1; continue
            if len(cols) > 2:
                want = " ".join(cols[2].split())
                got = " ".join(" ".join(text[s:e] for s, e in spans).split())
                if want != got:
                    mismatched += 1
            add_type(types, etype)
            entities.append({"id": cols[0], "type": etype, "spans": norm_spans(spans)})
        elif re.fullmatch(r"#\d+", cols[0]) and len(cols) > 1 and cols[1].startswith("AnnotatorNotes"):
            parts = cols[1].split()
            if len(parts) > 1:
                notes[parts[1]] = (cols[2] if len(cols) > 2 else "").strip()
    for e in entities:
        if notes.get(e["id"]):
            e["note"] = notes[e["id"]]
    return entities, types, skipped, mismatched


# ---------------------------------------------------------------- dispatcher
def _doc(name, fmt, text, entities=None, types=None, layout=None, assets=None, **info):
    return {"name": name, "format": fmt, "text": text, "entities": entities or [],
            "entity_types": types or default_types(), "layout": layout or [], "assets": assets or [], **info}


def extract_files(files, progress=None):
    """files: list of (filename, bytes). Returns (documents, errors).
    A .txt and a .ann with the same name become one annotated document.
    progress(done, total) is called while the files are processed."""
    docs, errors = [], []
    expanded = []
    for name, data in files:
        if PurePosixPath(name).suffix.lower() == ".zip":
            try:
                expanded.extend(_unzip(name, data))
            except ExtractError as err:
                errors.append({"file": name, "error": str(err)})
        else:
            expanded.append((name, data))

    by_stem = {}
    for name, data in expanded:
        p = PurePosixPath(name)
        by_stem.setdefault(str(p.with_suffix("")), {})[p.suffix.lower()] = (p.name, data)

    for k, (stem, group) in enumerate(sorted(by_stem.items())):
        if progress and k % 25 == 0:
            progress(k, len(by_stem))
        if ".ann" in group and ".txt" in group:
            (tname, tdata), (_, adata) = group.pop(".txt"), group.pop(".ann")
            text = decode_text(tdata)   # offsets refer to the raw text: no newline normalisation
            ents, types, skipped, mismatched = parse_brat(text, decode_text(adata))
            docs.append(_doc(tname, "brat", text, ents, types, skipped=skipped, mismatched=mismatched))
        elif ".ann" in group:
            aname, _ = group.pop(".ann")
            errors.append({"file": aname, "error": "a .ann file needs its .txt file with the same name"})
        for ext, (fname, data) in group.items():
            try:
                if len(data) > MAX_FILE_BYTES:
                    raise ExtractError("file larger than 50 MB")
                if ext == ".txt":
                    text = decode_text(data).replace("\r\n", "\n")
                    if not text.strip():
                        raise ExtractError("the file is empty")
                    docs.append(_doc(fname, "txt", text))
                elif ext == ".pdf":
                    text, layout, assets = from_pdf(data)
                    docs.append(_doc(fname, "pdf", text, layout=layout, assets=assets))
                elif ext in (".html", ".htm"):
                    text, layout, assets = from_html(data)
                    docs.append(_doc(fname, "html", text, layout=layout, assets=assets))
                elif ext == ".docx":
                    text, layout, assets = from_docx(data)
                    docs.append(_doc(fname, "docx", text, layout=layout, assets=assets))
                elif ext == ".json":
                    text, ents, types, skipped, layout = from_json(data)
                    docs.append(_doc(fname, "json", text, ents, types, layout=layout, skipped=skipped))
                else:
                    raise ExtractError(f"unsupported file type {ext or '(none)'}; use .txt, .pdf, .html, .docx, .json, .txt+.ann or .zip")
            except ExtractError as err:
                errors.append({"file": fname, "error": str(err)})
    return docs, errors


def _unzip(name, data):
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ExtractError("not a valid zip file")
    chosen, total = {}, 0
    for info in zf.infolist():
        p = PurePosixPath(info.filename)
        if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() not in TEXT_FORMATS | {".ann"}:
            continue
        # Folders are flattened so that X.txt and X.ann end up next to each other (CADEC keeps
        # them in text/ and original/). CADEC also has meddra/ and sct/ .ann files with the same
        # names, which link entities to vocabularies: the original/ annotations win.
        rank = 0 if "original" in p.parts else 1
        if p.name in chosen and chosen[p.name][0] <= rank:
            continue
        total += info.file_size
        if total > MAX_ZIP_TOTAL_BYTES:
            raise ExtractError("zip content larger than 1 GB")
        chosen[p.name] = (rank, info)
    if not chosen:
        raise ExtractError("the zip contains no supported files")
    return [(n, zf.read(info)) for n, (_, info) in chosen.items()]
