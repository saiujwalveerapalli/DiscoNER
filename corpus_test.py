"""Corpus-scale test of DiscoNER on the full CADEC dataset.

For every CADEC post, this script uses DiscoNER's own code (index.html, run in a
headless Chromium browser) to:
  1. load the post from its BRAT .txt + .ann files,
  2. render it on screen (and time the rendering),
  3. export it to BRAT and to JSON, re-import both, and check that every entity
     (id, type and fragments) comes back exactly the same,
  4. count entities whose stored text does not match their character offsets.

Usage (from the DiscoNER folder):
    pip install playwright
    python3 -m playwright install chromium
    python3 corpus_test.py "/path/to/cadec"      # folder that contains text/ and original/
"""
import asyncio
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

from playwright.async_api import async_playwright

APP = Path(__file__).resolve().parent / "index.html"

CHECK_ONE_POST = r"""([text, ann]) => {
  const d = parseBrat(text, ann);
  const t0 = performance.now();
  loadDoc(d.text, d.entities, d.types, 'post.txt');
  const renderMs = performance.now() - t0;
  const key = es => es.map(e => e.id + '|' + e.type + '|' +
      normSpans(e.spans).map(s => s.join('-')).join(',')).sort().join(';');
  const original = key(state.entities);
  const bratOK = key(parseBrat(state.text, exportBrat()).entities) === original;
  const j = parseJSONDoc(JSON.parse(JSON.stringify(exportJSON())));
  const jsonOK = key(j.entities) === original && j.text === state.text;
  const cover = new Array(text.length).fill(0);
  state.entities.forEach(e => normSpans(e.spans).forEach(([s, t]) => { for (let i = s; i < t; i++) cover[i]++; }));
  const sharing = state.entities.filter(e => normSpans(e.spans).some(([s, t]) => {
      for (let i = s; i < t; i++) if (cover[i] > 1) return true; return false; })).length;
  return {
    raw: ann.split(/\r?\n/).filter(l => /^T\d+\t/.test(l)).length,
    loaded: d.entities.length, skipped: d.skipped, mismatched: d.mismatched,
    pieces: d.entities.map(e => e.spans.length), types: d.entities.map(e => e.type),
    discTypes: d.entities.filter(e => e.spans.length > 1).map(e => e.type),
    renderMs, bratOK, jsonOK, sharing, maxCover: Math.max(0, ...cover)
  };
}"""


async def run(cadec_dir):
    names = sorted(f[:-4] for f in os.listdir(cadec_dir / "text") if f.endswith(".txt"))
    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(APP.as_uri())
        await page.wait_for_timeout(500)
        for n in names:
            text = (cadec_dir / "text" / f"{n}.txt").read_text(encoding="utf-8")
            ann = (cadec_dir / "original" / f"{n}.ann").read_text(encoding="utf-8")
            r = await page.evaluate(CHECK_ONE_POST, [text, ann])
            r["name"] = n
            results.append(r)
        await browser.close()
    return results, errors


def report(R, errors):
    total = lambda k: sum(r[k] for r in R)
    pieces = Counter(x for r in R for x in r["pieces"])
    disc = sum(v for k, v in pieces.items() if k > 1)
    types = Counter(t for r in R for t in r["types"])
    disc_types = Counter(t for r in R for t in r["discTypes"])
    ms = sorted(r["renderMs"] for r in R)
    print(f"Posts:                          {len(R)}")
    print(f"Posts with a discontinuous ent: {sum(1 for r in R if any(x > 1 for x in r['pieces']))}")
    print(f"Entities in .ann files:         {total('raw')}")
    print(f"Entities loaded:                {total('loaded')}  (skipped: {total('skipped')})")
    print(f"Discontinuous entities:         {disc}  (2/3/4 pieces: "
          f"{pieces.get(2, 0)}/{pieces.get(3, 0)}/{pieces.get(4, 0)})")
    print(f"Discontinuous ADR:              {disc_types.get('ADR', 0)} of {types.get('ADR', 0)}")
    print(f"Entities sharing text:          {total('sharing')}  (max entities on one char: "
          f"{max(r['maxCover'] for r in R)})")
    print(f"Lossless BRAT round trip:       {sum(r['bratOK'] for r in R)} / {len(R)} posts")
    print(f"Lossless JSON round trip:       {sum(r['jsonOK'] for r in R)} / {len(R)} posts")
    print(f"Render time median / max (ms):  {statistics.median(ms):.1f} / {ms[-1]:.1f}")
    print(f"Text/offset mismatches found:   {total('mismatched')}  in "
          f"{[r['name'] for r in R if r['mismatched']]}")
    print(f"JavaScript errors:              {len(errors)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    results, errors = asyncio.run(run(Path(sys.argv[1])))
    report(results, errors)
