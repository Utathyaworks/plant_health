"""Score one or more runs. Usage: python score.py TAG [TAG ...]  -> results/TAG.json and results/table.tsv
Main numbers on the evaluation set, photo condition. No letter: option letter with the highest first-token probability; wrong if none."""
import json, sys, os, math, random, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from prompts import parse_answer, rotate
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = {x['id']: x for x in map(json.loads, open(D + '/items_v2.jsonl'))}
def mean(v): v = list(v); return sum(v) / len(v) if v else float('nan')
def rec(tag):
    R = []
    for l in open(f'{D}/eval/out/{tag}.jsonl'):
        o = json.loads(l); iid, cond, rot = o['key'].rsplit('|', 2); x = rotate(X[iid], int(rot))
        src = x['named'] if cond == 'named' else x; L = list(src['options']); k = x['option_keys']
        p = parse_answer(o['out'], L)
        if p is None:                          # reply is exactly one option's text, without its letter
            m = [l for l in L if src['options'][l].strip().lower() == o['out'].strip().strip('.').lower()]
            p = m[0] if len(m) == 1 else None
        pr = C.Counter()                       # several tokens can spell one letter ('A', '▁A'): add their probabilities
        for t, v in (o['lp1'] or {}).items():
            if t.strip() in L: pr[t.strip()] += math.exp(v)
        z = sum(pr.values()); conf = max(pr.values()) / z if z else None
        top = max(pr, key=pr.get) if pr else None; parsed = p is not None
        if p is None: p = top                  # no letter in the reply: option letter with the highest first-token probability (same rule for every model)
        R.append(dict(id=iid, cond=cond, rot=int(rot), x=x, pred=p, ok=float(p == x['answer']), ch=x['chance'], parsed=parsed,
                      ns=p is not None and k.get(p) == 'NOT_SURE', none_gold=k[x['answer']] == 'NONE', none_pred=p is not None and k.get(p) == 'NONE',
                      conf=conf, top=top))
    return R
def above(rs): return mean((r['ok'] - r['ch']) / (1 - r['ch']) for r in rs)
def byab(rs, f): g = C.defaultdict(list); [g[f(r)].append(r) for r in rs]; return {k: round(above(v), 4) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
def by(rs, f): g = C.defaultdict(list); [g[f(r)].append(r) for r in rs]; return {k: round(mean(r['ok'] for r in v), 4) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
def circ(rs):
    c = C.defaultdict(list); [c[r['id']].append(r['ok']) for r in rs if r['x']['status'] == 'gold']; return c
def share(it):
    c = C.Counter(it); n = sum(c.values()); return {str(k): round(v / n, 3) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}
def ece(rs, b=10):
    rs = [r for r in rs if r['conf'] is not None]; e = 0
    for i in range(b):
        s = [r for r in rs if i / b < r['conf'] <= (i + 1) / b]
        if s: e += len(s) / len(rs) * abs(mean(r['conf'] for r in s) - mean(float(r['top'] == r['x']['answer']) for r in s))
    return round(e, 4) if rs else None
def boot(rs, n=1000):
    g = C.defaultdict(list); [g[r['x']['group']].append(r['ok']) for r in rs]; G = list(g.values()); rng = random.Random(0); v = []
    for _ in range(n):
        s = [G[rng.randrange(len(G))] for _ in G]; v.append(sum(map(sum, s)) / sum(map(len, s)))
    v.sort(); return [round(v[int(.025 * n)], 4), round(v[int(.975 * n)], 4)]
os.makedirs(D + '/eval/results', exist_ok=True); rows = []
SPLIT = os.environ.get('SPLIT')               # SPLIT=test -> score only that split (split/split_v1.json), outputs TAG.test.json
SPLITFILE = os.environ.get('SPLITFILE', 'split_v1')   # e.g. SPLITFILE=split_v2_hard SPLIT=hard
if SPLIT: SG = json.load(open(D + f'/split/{SPLITFILE}.json'))['split']
for tag in sys.argv[1:]:
    R = rec(tag)
    if SPLIT: R = [r for r in R if SG[r['x']['group']] == SPLIT]
    allph = [r for r in R if r['cond'] == 'photo']; ph = [r for r in allph if r['rot'] == 0]; g = [r for r in ph if r['x']['status'] == 'gold']
    areas = by(g, lambda r: r['x']['area'])
    nm = {r['id']: r['ok'] for r in R if r['cond'] == 'named' and r['x']['status'] == 'gold'}
    grp = C.defaultdict(list); [grp[r['x']['group']].append(r['ok']) for r in g]
    res = dict(model=tag, n_gold=len(g), accuracy=round(mean(r['ok'] for r in g), 4), ci95=boot(g),
        above_chance_macro_area=round(mean(above([r for r in g if r['x']['area'] == a]) for a in areas), 4),
        per_area=areas, per_area_above=byab(g, lambda r: r['x']['area']), per_ability=by(g, lambda r: r['x']['cat']), per_ability_above=byab(g, lambda r: r['x']['cat']),
        per_area_ability=by(g, lambda r: r['x']['area'] + '-' + r['x']['cat']), per_language_ability=by(g, lambda r: r['x']['lang'] + '-' + r['x']['cat']), per_language=by(g, lambda r: r['x']['lang']),
        per_modality=by(g, lambda r: r['x']['modality']), per_type=by(g, lambda r: r['x']['tpl']),
        pending_accuracy=round(mean(r['ok'] for r in ph if r['x']['status'] != 'gold'), 4),
        named_accuracy=round(mean(nm.values()), 4) if nm else None,
        recognition_gap=round(mean(nm[r['id']] - r['ok'] for r in g if r['id'] in nm), 4) if nm else None,
        cross_lingual_all_correct=round(mean(float(all(v)) for v in grp.values() if len(v) >= 2), 4),
        none_acc_when_gold=round(mean(r['ok'] for r in g if r['none_gold']), 4),
        none_false_rate=round(mean(float(r['none_pred']) for r in g if not r['none_gold'] and any(v == 'NONE' for v in r['x']['option_keys'].values())), 4),
        not_sure_rate=round(mean(float(r['ns']) for r in g), 4),
        selective_accuracy=round(mean(r['ok'] for r in g if r['parsed'] and not r['ns']), 4),
        circular_accuracy=round(mean(float(all(v)) for v in circ(allph).values()), 4),
        letter_chosen=share(r['pred'] for r in allph if r['x']['status'] == 'gold'), letter_gold=share(r['x']['answer'] for r in allph if r['x']['status'] == 'gold'),
        ece=ece(g), parse_fail=round(mean(float(not r['parsed']) for r in R), 4))
    json.dump(res, open(f'{D}/eval/results/{tag}{"." + SPLIT if SPLIT else ""}.json', 'w'), indent=1); rows.append(res)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('per_')}))
cols = ['model', 'accuracy', 'circular_accuracy', 'above_chance_macro_area', 'named_accuracy', 'recognition_gap', 'cross_lingual_all_correct', 'none_acc_when_gold', 'none_false_rate', 'not_sure_rate', 'ece', 'parse_fail']
with open(f'{D}/eval/results/table{"_" + SPLIT if SPLIT else ""}.tsv', 'w') as f:
    f.write('\t'.join(cols) + '\n'); [f.write('\t'.join(str(r[c]) for c in cols) + '\n') for r in rows]
