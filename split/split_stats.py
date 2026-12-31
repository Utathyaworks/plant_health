import json, re, random, hashlib, collections as C, sys
sys.path.insert(0, 'eval'); from kbv2 import IMGS
owner = {i: p for p, v in IMGS.items() for i in v}; PR = re.compile(r'P\d+')
X = [json.loads(l) for l in open('items_v2.jsonl')]
def plants(x):
    s = {owner.get(i, i.rsplit('-', 1)[0]) for i in x['images']}
    s |= {v for v in x['option_keys'].values() if re.fullmatch(r'P\d+', v)}
    s |= {m for f in x['facts'] for m in PR.findall(f.split('.')[0].split(':')[0])}
    s |= set(PR.findall(x['id'])); return s
def anchor(x):                                  # the plant(s) the question is about
    a = set(PR.findall(x['id'])) | {m for f in x['facts'] for m in PR.findall(f.split('.')[0])}
    if len(x['images']) == 1: a.add(owner.get(x['images'][0], x['images'][0].rsplit('-', 1)[0]))
    return a
G = {}
for x in X: G.setdefault(x['group'], x)
allp = sorted({p for x in G.values() for p in anchor(x)})
print('groups', len(G), 'anchor plants', len(allp), 'plants anywhere', len({p for x in G.values() for p in plants(x)}))
nogood = [g for g, x in G.items() if not anchor(x)]; print('groups with no anchor', len(nogood), nogood[:3])
for seed in (0,):
    rng = random.Random(seed); T = set(rng.sample(allp, round(.2 * len(allp))))
    st = C.Counter()
    for g, x in G.items():
        a, p = anchor(x), plants(x)
        if a and a <= T: st['test: anchor in test'] += 1; st['test strict (all plants test)'] += p <= T
        elif not (a & T):
            st['train: anchor not test'] += 1; st['train clean (no test plant anywhere)'] += not (p & T)
        else: st['mixed anchor'] += 1
    print(seed, len(T), dict(st))
