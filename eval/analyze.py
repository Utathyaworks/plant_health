"""Analysis of finished runs. Usage: python analyze.py TAG [TAG ...] -> results/analysis.json + printed summary.
Gold items, photo condition, rotation 0 (same set as the main table) unless stated."""
import sys, os, json, random, collections as C
TAGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as S                                   # argv emptied, so score's main loop does nothing
mean, above = S.mean, S.above
R = {}; NM = {}
for t in TAGS:
    rs = S.rec(t)
    if os.environ.get('SPLIT'): SG = json.load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/split/split_v1.json'))['split']; rs = [r for r in rs if SG[r['x']['group']] == os.environ['SPLIT']]
    R[t] = {r['id']: r for r in rs if r['cond'] == 'photo' and r['rot'] == 0 and r['x']['status'] == 'gold'}
    NM[t] = {r['id']: r for r in rs if r['cond'] == 'named' and r['x']['status'] == 'gold'}
ids = sorted(set.intersection(*[set(R[t]) for t in TAGS])); X = {i: R[TAGS[0]][i]['x'] for i in ids}
for t in TAGS: assert len(R[t]) == len(ids), (t, len(R[t]), len(ids))
out = {}; P = print
def grp(f, tag, idl=ids):
    g = C.defaultdict(list); [g[f(X[i])].append(R[tag][i]) for i in idl]; return g
def table(name, f, minn=1):
    P(f'\n## {name}  (n, chance, then acc / above per model)'); o = {}
    keys = sorted(grp(f, TAGS[0]).items(), key=lambda kv: str(kv[0]))
    for k, v in keys:
        if len(v) < minn: continue
        row = {'n': len(v), 'chance': round(mean(r['ch'] for r in v), 3)}
        for t in TAGS:
            rr = grp(f, t)[k]; row[t] = [round(mean(r['ok'] for r in rr), 3), round(above(rr), 3)]
        o[str(k)] = row; P(f"{str(k):28s} {row['n']:6d} {row['chance']:.2f} " + '  '.join(f'{row[t][0]:.3f}/{row[t][1]:+.3f}' for t in TAGS))
    out[name] = o
P('models', TAGS, 'gold photo items', len(ids))
table('by template', lambda x: x['tpl'], 50)
table('by number of options', lambda x: len(x['options']))
table('by number of photos', lambda x: min(len(x['images']), 3))
table('by area x modality', lambda x: x['area'] + ' ' + x['modality'], 50)
table('by area x language', lambda x: x['area'] + ' ' + x['lang'])
# letter preference: share of each letter predicted vs gold share
P('\n## letter chosen vs gold letter (share), items with 4 options'); o = {}
four = [i for i in ids if len(X[i]['options']) == 4]
gold = C.Counter(X[i]['answer'] for i in four); o['gold'] = {k: round(v / len(four), 3) for k, v in sorted(gold.items())}; P('gold   ', o['gold'])
for t in TAGS:
    c = C.Counter(R[t][i]['pred'] for i in four); o[t] = {str(k): round(v / len(four), 3) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}; P(f'{t:13s}', o[t])
out['letter share 4-option'] = o
# moveable-option choice, excluding fixed-last options (None / Not sure)
P('\n## position bias among movable options (pred share by position, excl. fixed-last)'); o = {}
for t in TAGS:
    c = C.Counter(); n = 0
    for i in ids:
        x = X[i]; fx = set(x.get('fixed_last') or []); mov = [k for k in x['options'] if k not in fx]; p = R[t][i]['pred']
        if len(mov) == 4 and p in mov: c[mov.index(p)] += 1; n += 1
    o[t] = {k: round(v / n, 3) for k, v in sorted(c.items())}; P(f'{t:13s}', o[t], 'n', n)
out['position bias'] = o
# model agreement
P('\n## agreement'); o = {}
allok = mean(float(all(R[t][i]['ok'] for t in TAGS)) for i in ids); noneok = mean(float(not any(R[t][i]['ok'] for t in TAGS)) for i in ids)
o['all models right'] = round(allok, 3); o['no model right'] = round(noneok, 3)
for a in range(len(TAGS)):
    for b in range(a + 1, len(TAGS)):
        ta, tb = TAGS[a], TAGS[b]; o[f'same answer {ta}~{tb}'] = round(mean(float(R[ta][i]['pred'] == R[tb][i]['pred']) for i in ids), 3)
P(o); out['agreement'] = o
nr = grp(lambda x: x['area'], TAGS[0]); o = {}
for k in sorted(nr):
    il = [i for i in ids if X[i]['area'] == k]; o[k] = round(mean(float(not any(R[t][i]['ok'] for t in TAGS)) for i in il), 3)
P('no model right, by area', o); out['no model right by area'] = o
# cross-lingual consistency: same group, same option key chosen in all languages
P('\n## cross-lingual consistency (same answer meaning in all languages of a question)'); o = {}
G = C.defaultdict(list); [G[X[i]['group']].append(i) for i in ids]; G = {g: v for g, v in G.items() if len(v) >= 2}
for t in TAGS:
    same = mean(float(len({X[i]['option_keys'].get(R[t][i]['pred']) for i in v}) == 1) for v in G.values())
    o[t] = round(same, 3)
P(o, 'questions', len(G)); out['cross-lingual same choice'] = o
# English minus mean(other languages), paired on groups that have en
P('\n## English advantage (en minus hi/bn/as, same questions), by area'); o = {}
for t in TAGS:
    d = C.defaultdict(list)
    for v in G.values():
        en = [i for i in v if X[i]['lang'] == 'en']; ot = [i for i in v if X[i]['lang'] != 'en']
        if en and ot: d[X[en[0]]['area']].append(R[t][en[0]]['ok'] - mean(R[t][i]['ok'] for i in ot))
    o[t] = {k: round(mean(v), 3) for k, v in sorted(d.items())}; o[t]['all'] = round(mean(sum(d.values(), [])), 3)
    P(f'{t:13s}', o[t])
out['english advantage'] = o
# recognition gap by area (named minus photo, same items)
P('\n## recognition gap by area (named minus photo)'); o = {}
for t in TAGS:
    d = C.defaultdict(list); [d[X[i]['area']].append(NM[t][i]['ok'] - R[t][i]['ok']) for i in ids if i in NM[t]]
    o[t] = {k: [round(mean(v), 3), len(v)] for k, v in sorted(d.items())}; P(f'{t:13s}', o[t])
out['recognition gap by area'] = o
# selective accuracy by confidence
P('\n## accuracy of the most confident 10/25/50% of answers'); o = {}
for t in TAGS:
    rs = sorted((r for r in R[t].values() if r['conf'] is not None), key=lambda r: -r['conf']); o[t] = {}
    for q in (.1, .25, .5, 1):
        s = rs[:int(len(rs) * q)]; o[t][str(q)] = round(mean(r['ok'] for r in s), 3)
    P(f'{t:13s}', o[t])
out['selective accuracy'] = o
# None-of-these choice rate by template, when offered
P('\n## how often "None of these" is chosen when offered (and when it is the answer)'); o = {}
for t in TAGS:
    offered = [i for i in ids if 'NONE' in X[i]['option_keys'].values()]
    o[t] = dict(chosen=round(mean(float(R[t][i]['none_pred']) for i in offered), 3), gold_share=round(mean(float(R[t][i]['none_gold']) for i in offered), 3), n=len(offered))
    P(f'{t:13s}', o[t])
out['none usage'] = o
# paired model differences, bootstrap over question groups
P('\n## paired accuracy difference, 95% interval (resampled by question)'); o = {}
rng = random.Random(0); GL = list(C.defaultdict(list, {g: v for g, v in G.items()}).values())
allg = C.defaultdict(list); [allg[X[i]['group']].append(i) for i in ids]; GL = list(allg.values())
for a in range(len(TAGS)):
    for b in range(a + 1, len(TAGS)):
        ta, tb = TAGS[a], TAGS[b]; D = [[R[ta][i]['ok'] - R[tb][i]['ok'] for i in v] for v in GL]; v = []
        for _ in range(1000):
            s = [D[rng.randrange(len(D))] for _ in D]; v.append(sum(map(sum, s)) / sum(map(len, s)))
        v.sort(); est = sum(map(sum, D)) / sum(map(len, D)); o[f'{ta} - {tb}'] = [round(est, 4), round(v[25], 4), round(v[974], 4)]
P(o); out['paired differences'] = o
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/results/analysis' + ('.' + os.environ['SPLIT'] if os.environ.get('SPLIT') else '') + '.json', 'w'), indent=1, ensure_ascii=False)
