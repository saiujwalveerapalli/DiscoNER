"""Dictionary baseline NER model for CADEC (for demonstrating DiscoNER's batch evaluation).

Train: collect every continuous gold entity string (lower-cased) and its most frequent
type from the training posts. Predict: on each test post, mark the longest matching
dictionary phrase at word boundaries, left to right. The model can only produce
continuous entities, so its discontinuous recall is 0 by design.

Usage: python3 baseline_model.py /path/to/cadec  /path/to/output
Writes output/pred/*.ann (model predictions) and output/gold/*.ann (gold for the same posts).
"""
import collections, hashlib, os, re, shutil, sys

cadec, out = sys.argv[1], sys.argv[2]
text_dir, ann_dir = os.path.join(cadec, 'text'), os.path.join(cadec, 'original')
docs = sorted(f[:-4] for f in os.listdir(text_dir) if f.endswith('.txt'))
# deterministic 50/50 split by name hash
is_test = lambda d: int(hashlib.md5(d.encode()).hexdigest(), 16) % 2 == 0
train = [d for d in docs if not is_test(d)]; test = [d for d in docs if is_test(d)]

def read_ann(d):
    ents = []
    for line in open(os.path.join(ann_dir, d + '.ann'), encoding='utf-8'):
        cols = line.rstrip('\n').split('\t')
        if not re.fullmatch(r'T\d+', cols[0]) or len(cols) < 2: continue
        typ, rest = cols[1].split(' ', 1)
        spans = [tuple(map(int, p.split())) for p in rest.split(';')]
        ents.append((typ, spans))
    return ents

lex = collections.defaultdict(collections.Counter)
for d in train:
    text = open(os.path.join(text_dir, d + '.txt'), encoding='utf-8').read()
    for typ, spans in read_ann(d):
        if len(spans) == 1:
            s, e = spans[0]
            phrase = re.sub(r'\s+', ' ', text[s:e].lower()).strip()
            if len(phrase) >= 3: lex[phrase][typ] += 1
lexicon = {p: c.most_common(1)[0][0] for p, c in lex.items()}
maxw = max(len(p.split()) for p in lexicon)

os.makedirs(os.path.join(out, 'pred'), exist_ok=True); os.makedirs(os.path.join(out, 'gold'), exist_ok=True)
n_pred = 0
for d in test:
    text = open(os.path.join(text_dir, d + '.txt'), encoding='utf-8').read()
    words = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text)]
    lines, i, k = [], 0, 1
    while i < len(words):
        hit = None
        for n in range(min(maxw, len(words) - i), 0, -1):
            s, e = words[i][0], words[i + n - 1][1]
            phrase = re.sub(r'\s+', ' ', text[s:e].lower())
            if phrase in lexicon: hit = (n, s, e, lexicon[phrase]); break
        if hit:
            n, s, e, typ = hit
            lines.append(f'T{k}\t{typ} {s} {e}\t{text[s:e]}'); k += 1; i += n
        else: i += 1
    n_pred += len(lines)
    open(os.path.join(out, 'pred', d + '.ann'), 'w', encoding='utf-8').write('\n'.join(lines) + ('\n' if lines else ''))
    shutil.copy(os.path.join(ann_dir, d + '.ann'), os.path.join(out, 'gold', d + '.ann'))
print(f'train posts {len(train)}, test posts {len(test)}, lexicon {len(lexicon)} phrases, predicted {n_pred} entities')
