"""Builds train_cadec_model.ipynb (run: python3 training/make_notebook.py)."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip()})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()})


md("""
# COM S 5790 – Final project: training the DiscoNER model on CADEC
The model learns discontinuous NER on CADEC (word-pair relations, as in W2NER) and is then used by the DiscoNER app on any new text.
Upload in the Files panel: `w2ner.py` (from `DiscoNER/backend/`) and the CADEC zip (with the `text/` and `original/` folders). Use a GPU runtime.
""")

md("## Code for installing packages\nInstalls `transformers` only if it is missing.")
code("""
import importlib.util, subprocess, sys
for package in ['transformers', 'sentencepiece']:
    if importlib.util.find_spec(package) is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', package], check=True)
""")

md("## Code for settings\nModel, entity types and training parameters.")
code("""
import copy, glob, json, os, random, shutil, time, zipfile
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
import w2ner

BASE_MODEL = 'xlm-roberta-base'      # multilingual: the trained model also reads Italian, Hindi, Chinese
TYPES = ['ADR', 'Drug', 'Disease', 'Symptom', 'Finding']
EPOCHS = 10                          # the epoch with the best validation F1 is kept
BATCH_SIZE = 8
LR_ENCODER = 2e-5
LR_HEAD = 1e-3
HIDDEN = 256
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print('device:', DEVICE)
""")

md("## Code for loading CADEC\nUnzips the uploaded CADEC zip and reads the posts with their expert annotations.")
code("""
zip_path = next(z for z in glob.glob('*.zip') if any('/original/' in n or n.startswith('original/') for n in zipfile.ZipFile(z).namelist()))
zipfile.ZipFile(zip_path).extractall('cadec')
root = os.path.dirname(os.path.dirname(glob.glob('cadec/**/original/*.ann', recursive=True)[0]))
posts = w2ner.load_brat_folder(root)
print(f'{len(posts)} posts, {sum(len(p["entities"]) for p in posts)} entities from {zip_path}')
""")

md("## Code for the train / validation / test split\n70/15/15 of the posts, with a fixed seed.")
code("""
train_posts, val_posts, test_posts = w2ner.split_posts(posts, seed=SEED)
print(f'train {len(train_posts)}, validation {len(val_posts)}, test {len(test_posts)} posts')
""")

md("## Code for building the examples\nOne example per sentence: its words and the NNW / THW labels of the word pairs.")
code("""
def examples_of(ps):
    out, lost = [], 0
    for p in ps:
        ex, l = w2ner.make_examples(p['text'], p['entities'], TYPES, p['name'])
        out += ex; lost += l
    return out, lost
train_ex, lost = examples_of(train_posts)
print(f'{len(train_ex)} training sentences, {lost} entities lost across sentence boundaries')
""")

md("## Code for the model\nXLM-RoBERTa encoder, then a biaffine + MLP classifier for every pair of words.")
code("""
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
encoder = AutoModel.from_pretrained(BASE_MODEL).float()
model = w2ner.build_model(encoder, 2 + len(TYPES), hidden=HIDDEN).to(DEVICE)
enc_params = [p for n, p in model.named_parameters() if n.startswith('encoder.')]
head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder.')]
optimizer = torch.optim.AdamW([{'params': enc_params, 'lr': LR_ENCODER}, {'params': head_params, 'lr': LR_HEAD}], weight_decay=0.01)
steps = EPOCHS * ((len(train_ex) + BATCH_SIZE - 1) // BATCH_SIZE)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, {steps} training steps')
""")

md("## Code for training\nCross-entropy over all word pairs; after each epoch the strict F1 on the validation posts decides which epoch to keep.")
code("""
history, best_f1, best_state = [], -1.0, None
loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
for epoch in range(1, EPOCHS + 1):
    model.train(); random.shuffle(train_ex); total, t0 = 0.0, time.time()
    for k in range(0, len(train_ex), BATCH_SIZE):
        b = w2ner.collate(train_ex[k:k + BATCH_SIZE], tokenizer, DEVICE)
        with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            logits = model(b['input_ids'], b['attention_mask'], b['word_index'], b['word_mask'], b['dist'])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)).float(), b['labels'].reshape(-1))
        optimizer.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        total += loss.item() * len(b['input_ids'])
    val, _ = w2ner.predict_posts(model, tokenizer, val_posts, TYPES, DEVICE)
    history.append({'epoch': epoch, 'train loss': total / len(train_ex), 'val strict F1': val['strict']['f1'],
                    'val discontinuous F1': val['discontinuous']['f1'], 'minutes': (time.time() - t0) / 60})
    print(history[-1])
    if val['strict']['f1'] > best_f1:
        best_f1, best_state = val['strict']['f1'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
pd.DataFrame(history).round(4)
""")

md("## Code for the test results\nPrecision, recall and F1 on the test posts (never seen in training).")
code("""
test_scores, test_preds = w2ner.predict_posts(model, tokenizer, test_posts, TYPES, DEVICE)
pd.DataFrame([{'metric': k, 'precision': v['p'], 'recall': v['r'], 'F1': v['f1'], 'gold': v['gold'], 'predicted': v['pred']}
              for k, v in test_scores.items()]).round(4)
""")

md("## Code for saving the model\nSaves the folder the DiscoNER server reads (`data/ner_model`), zipped, plus the test results.")
code("""
w2ner.save_model(model, tokenizer, 'ner_model', TYPES, BASE_MODEL, hidden=HIDDEN,
                 scores={'test': test_scores, 'history': history, 'split': [len(train_posts), len(val_posts), len(test_posts)]})
shutil.make_archive('ner_model', 'zip', '.', 'ner_model')
print(f"ner_model.zip: {os.path.getsize('ner_model.zip') / 1e6:.0f} MB")
try:
    from google.colab import files
    files.download('ner_model.zip')
except ImportError:
    pass
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parent / "train_cadec_model.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
