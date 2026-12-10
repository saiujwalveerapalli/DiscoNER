"""Dictionary baseline for CADEC, scored exactly like the trained W2NER model.

Same 70/15/15 split (backend/w2ner.split_posts, seed 42) and same scoring
(backend/w2ner.score: strict, fragments, discontinuous, per type) as
training/train_cadec_model.ipynb, so the two models can be compared directly.

Train: collect every continuous gold entity string (lower-cased) and its most frequent
type from the TRAINING posts. Predict: on each test post, mark the longest matching
dictionary phrase at word boundaries, left to right. The baseline can only produce
continuous entities, so its discontinuous recall is 0 by design.

Usage: python3 baseline_model.py /path/to/cadec [/path/to/output]
  cadec folder contains text/ and original/.
  Prints the test scores and writes baseline_scores.json. With an output folder it also
  writes output/pred/*.ann and output/gold/*.ann, which can be opened in DiscoNER's
  "Batch evaluate" dialog.
"""
import collections
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import w2ner  # noqa: E402

TYPES = ['ADR', 'Drug', 'Disease', 'Symptom', 'Finding']
cadec = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None

posts = w2ner.load_brat_folder(cadec)
train, val, test = w2ner.split_posts(posts, seed=42)

lex = collections.defaultdict(collections.Counter)
for p in train:
    for e in p['entities']:
        if len(e['spans']) == 1:
            s, t = e['spans'][0]
            phrase = re.sub(r'\s+', ' ', p['text'][s:t].lower()).strip()
            if len(phrase) >= 3:
                lex[phrase][e['type']] += 1
lexicon = {ph: c.most_common(1)[0][0] for ph, c in lex.items()}
maxw = max(len(ph.split()) for ph in lexicon)


def predict(text):
    words = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text)]
    ents, i = [], 0
    while i < len(words):
        hit = None
        for n in range(min(maxw, len(words) - i), 0, -1):
            s, e = words[i][0], words[i + n - 1][1]
            if re.sub(r'\s+', ' ', text[s:e].lower()) in lexicon:
                hit = (n, s, e)
                break
        if hit:
            n, s, e = hit
            ents.append({'type': lexicon[re.sub(r'\s+', ' ', text[s:e].lower())], 'spans': [[s, e]]})
            i += n
        else:
            i += 1
    return ents


def to_ann(ents, text):
    return ''.join(f"T{k}\t{e['type']} {';'.join(f'{s} {t}' for s, t in e['spans'])}\t"
                   f"{' '.join(text[s:t] for s, t in e['spans'])}\n" for k, e in enumerate(ents, 1))


triples = []
for p in test:
    pred = predict(p['text'])
    triples.append((pred, p['entities'], p['text']))
    if out:
        for sub, ents in (('pred', pred), ('gold', p['entities'])):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
            Path(out, sub, p['name'] + '.ann').write_text(to_ann(ents, p['text']), encoding='utf-8')

scores = w2ner.score(triples, TYPES)
print(f'split: train {len(train)}, validation {len(val)}, test {len(test)} posts; lexicon {len(lexicon)} phrases')
print(f"{'metric':<15}{'P':>7}{'R':>7}{'F1':>7}{'gold':>7}{'pred':>7}")
for k, v in scores.items():
    print(f"{k:<15}{100*v['p']:>7.1f}{100*v['r']:>7.1f}{100*v['f1']:>7.1f}{v['gold']:>7}{v['pred']:>7}")
json.dump({'split': [len(train), len(val), len(test)], 'test': scores}, open('baseline_scores.json', 'w'), indent=1)
