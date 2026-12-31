"""Plant-held-out split (frozen). Plants are taken in a fixed random order (seed 0) until the questions about them reach 20% of all questions.
test     = the question is about a held-out plant (its main plant, and the photographed plant of a one-photo question); other plants may appear as options
train    = no held-out plant appears anywhere in the question (photos, options, facts)
excluded = everything else, so held-out plants never appear in training.
A question keeps all its languages together. Output: split/split_v1.json, split/items_split_v1.tsv, split/SHA256SUMS"""
import json, re, random, hashlib, os, collections as C
from kbv2 import IMGS
owner = {i: p for p, v in IMGS.items() for i in v}; PR = re.compile(r'P\d+')
ph = lambda i: owner.get(i, i.rsplit('-', 1)[0])
X = [json.loads(l) for l in open('items_v2.jsonl')]
def plants(x):
    s = {ph(i) for i in x['images']} | {v for v in x['option_keys'].values() if re.fullmatch(r'P\d+', v)}
    s |= {m for f in x['facts'] for m in PR.findall(f.split('.')[0].split(':')[0])}; return s | set(PR.findall(x['id']))
def anchor(x):                                  # the question's main plant (first plant in its id), plus the photographed plant of a one-photo question
    a = set(PR.findall(x['id'])[:1])
    if len(x['images']) == 1: a.add(ph(x['images'][0]))
    return a
G = {}
for x in X: G.setdefault(x['group'], []).append(x)
A = {g: anchor(v[0]) for g, v in G.items()}; P = {g: set().union(*(plants(x) for x in v)) for g, v in G.items()}
assert all(A[g] for g in G) and all(A[g] <= P[g] for g in G)
assert all(anchor(x) == A[g] for g, v in G.items() for x in v), 'languages of one question disagree on plants'
order = sorted({p for a in A.values() for p in a}); random.Random(0).shuffle(order)
T = set(); left = {g: len(a) for g, a in A.items()}; by = C.defaultdict(list); [by[p].append(g) for g, a in A.items() for p in a]; nt = 0
for p in order:
    if nt >= 0.2 * len(G): break
    T.add(p)
    for g in by[p]:
        left[g] -= 1; nt += left[g] == 0
S = {g: 'test' if A[g] <= T else 'train' if not (P[g] & T) else 'excluded' for g in G}
os.makedirs('split', exist_ok=True)
cnt = C.Counter(S.values()); icnt = C.Counter(S[x['group']] for x in X)
json.dump(dict(version='split_v1', seed=0, rule=__doc__, n_plants=len(order), test_plants=sorted(T), questions=cnt, items=icnt, split=S), open('split/split_v1.json', 'w'), indent=0)
with open('split/items_split_v1.tsv', 'w') as f:
    f.write('id\tgroup\tsplit\n'); [f.write(f"{x['id']}\t{x['group']}\t{S[x['group']]}\n") for x in X]
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
open('split/SHA256SUMS', 'w').write(''.join(f'{h(p)}  {p}\n' for p in ['split/split_v1.json', 'split/items_split_v1.tsv', 'items_v2.jsonl', 'make_split.py']))
print('plants', len(order), 'held out', len(T), f'({len(T)/len(order):.1%})'); print('questions', dict(cnt), {k: f'{v/len(G):.1%}' for k, v in cnt.items()}); print('items', dict(icnt))
for key in ('area', 'cat', 'lang', 'status'):
    c = {s: C.Counter(x[key] for x in X if S[x['group']] == s) for s in ('test', 'train')}; tot = C.Counter(x[key] for x in X)
    print(key, {k: f"{c['test'][k]} ({c['test'][k]/tot[k]:.0%})" for k in sorted(tot)})
print(open('split/SHA256SUMS').read())
