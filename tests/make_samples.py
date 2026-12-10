"""Create small sample files (PDF, HTML, DOCX, TXT, JSON) used by the tests and the demo."""
import json, sys
from pathlib import Path
out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples_demo"); out.mkdir(exist_ok=True)
TEXT = ("Patient reports productive cough with white or bloody sputum. "
        "After two weeks of Lipitor she had severe pain in her legs and arms, and her left knee was stiff and swollen.")
(out / "note.txt").write_text(TEXT + "\n")
(out / "note.html").write_text(f"""<!doctype html><html><head><title>Clinic note</title><style>p{{color:red}}</style>
<script>var x = "not text";</script></head><body><nav>Home | About</nav><h1>Clinic note</h1>
<p>Patient reports productive <b>cough</b> with white or
bloody sputum.</p><ul><li>Drug: Lipitor</li><li>Side effect: pain in her legs and arms</li></ul></body></html>""")
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
st = getSampleStyleSheet()
SimpleDocTemplate(str(out / "report.pdf"), pagesize=letter).build(
    [Paragraph("Case report", st["Title"]), Paragraph(" ".join([TEXT] * 3), st["BodyText"]),
     Paragraph("The patient stopped the treatment and the muscle cramps finally stopped.", st["BodyText"])])
import docx
d = docx.Document(); d.add_heading("Discharge summary", 1); d.add_paragraph(TEXT); d.save(out / "summary.docx")
i = TEXT.index
(out / "annotated.json").write_text(json.dumps({"text": TEXT, "entities": [
    {"id": "T1", "type": "Symptom", "spans": [[i("cough"), i("cough") + 5], [i("white"), i("white") + 5], [i("sputum"), i("sputum") + 6]]},
    {"id": "T2", "type": "Drug", "start": i("Lipitor"), "end": i("Lipitor") + 7}]}, indent=1))

# ---- documents in other languages (Italian, Hindi, Chinese)
(out / "nota_it.txt").write_text("Dopo due settimane di Lipitor ho avuto un forte dolore alle gambe e alle braccia, "
                                 "e il ginocchio sinistro era rigido e gonfio.\n", encoding="utf-8")
(out / "note_hi.txt").write_text("लिपिटर लेने के बाद मेरे पैरों और बाहों में तेज़ दर्द था। मुझे रात में नींद नहीं आती थी।\n", encoding="utf-8")
(out / "note_zh.txt").write_text("服用立普妥两周后，我的腿和手臂都很疼。晚上也睡不着觉。\n", encoding="utf-8")

# ---- documents with tables and images
import base64, io, random
from PIL import Image, ImageDraw
def png(seed):
    random.seed(seed); im = Image.new("RGB", (160, 90), "white"); d = ImageDraw.Draw(im)
    for _ in range(60):
        x, y = random.randrange(160), random.randrange(90)
        d.ellipse([x, y, x + 9, y + 9], fill=(random.randrange(256), random.randrange(120), random.randrange(256)))
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()
img = base64.b64encode(png(1)).decode()
(out / "trial.html").write_text(f"""<!doctype html><html><body><h1>Trial results</h1>
<p>Side effects reported during the trial:</p>
<table><caption>Table 1. Adverse events</caption><tr><th>Drug</th><th>Side effect</th><th>Patients</th></tr>
<tr><td>Lipitor</td><td>pain in legs and arms</td><td>12</td></tr><tr><td>Voltaren</td><td>stomach pain</td><td>7</td></tr></table>
<figure><img src="data:image/png;base64,{img}" alt="chart"><figcaption>Figure 1. Muscle pain by week</figcaption></figure>
<p>Most patients recovered after the treatment stopped.</p></body></html>""", encoding="utf-8")
d = docx.Document(); d.add_heading("Trial results", 1); d.add_paragraph("Side effects reported during the trial:")
t = d.add_table(rows=3, cols=2)
for r, row in enumerate([["Drug", "Side effect"], ["Lipitor", "pain in legs and arms"], ["Voltaren", "stomach pain"]]):
    for c, v in enumerate(row):
        t.cell(r, c).text = v
bio = io.BytesIO(png(2)); d.add_picture(bio); d.add_paragraph("Figure 1. Muscle pain by week")
d.save(out / "trial.docx")
print("samples in", out)
