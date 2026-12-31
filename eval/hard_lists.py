"""Diagnostic lists (not used to select any split): plants, plant-dosha facts and plant-disease facts the 3 models get wrong.
Gold items, photo condition. A unit's score = mean accuracy over its items (all languages) and the 3 models."""
import sys, os, json, re, collections as C
sys.argv = sys.argv[:1]; sys.path.insert(0, '.'); import score as S
KG = './kb/tables/'
PL = {p['id']: p for p in map(json.loads, open(KG + 'plants.jsonl'))}
CO = {c['id']: c for c in map(json.loads, open(KG + 'conditions.jsonl'))}
cn = lambda c: next((CO[c].get(k) for k in ('name_en', 'name', 'en', 'name_sa') if CO.get(c, {}).get(k)), c)
T = ['qwen25vl-3b', 'medgemma-4b', 'internvl3-1b']; PR = re.compile(r'P\d+')
ok = C.defaultdict(dict); X = {}
for t in T:
    for r in S.rec(t):
        if r['cond'] == 'photo' and r['rot'] == 0 and r['x']['status'] == 'gold': ok[r['id']][t] = r['ok']; X[r['id']] = r['x']
def unit_table(key, minn):
    U = C.defaultdict(list)
    for i, x in X.items():
        for k in key(x): U[k].append(i)
    rows = []
    for k, ids in U.items():
        if len(ids) < minn: continue
        per = {t: sum(ok[i][t] for i in ids) / len(ids) for t in T}
        allw = sum(all(ok[i][t] == 0 for t in T) for i in ids) / len(ids)
        rows.append((sum(per.values()) / 3, allw, k, len(ids), per, round(sum(X[i]['chance'] for i in ids) / len(ids), 2)))
    return sorted(rows)
def pname(p): q = PL.get(p, {}); return f"{q.get('latin', p)} ({q.get('name_en') or '-'}; {q.get('family', '-')})"
out = {}
# 1. identification: area A questions, keyed by their main plant
A = unit_table(lambda x: PR.findall(x['id'])[:1] if x['area'] == 'A' else [], 12)
# 2. plant-dosha facts
def dk(x):
    if x['tpl'] in ('dosha2img', 'vclaim') or 'dosha' in x['id']:
        return {f.split('@')[0] for f in x['facts'] if '.dosha.' in f}
    return []
Dz = unit_table(dk, 4)
# 3. plant-disease facts (photo -> condition)
Cz = unit_table(lambda x: {f.split('@')[0] for f in x['facts'] if '.treats.' in f} if x['tpl'] in ('p2c', 'p2c_part') else [], 4)
def show(title, rows, fmt, n=25):
    print(f'\n## {title}: {len(rows)} units; chance shown; lowest mean accuracy first')
    for m, a, k, nn, per, ch in rows[:n]: print(f'{m:.2f} all-wrong {a:.2f} chance {ch} n {nn:3d} | ' + fmt(k) + ' | ' + ' '.join(f'{per[t]:.2f}' for t in T))
show('Plants hardest to identify (area A)', A, pname)
show('Plant-dosha facts', Dz, lambda f: f"{pname(f.split('.')[0])} -> {'.'.join(f.split('.')[2:])}")
show('Plant-disease facts', Cz, lambda f: f"{pname(f.split('.')[0])} -> {cn(f.split('.')[2])} [{f.split('.')[2]}]")
os.makedirs('results/hard_lists', exist_ok=True)
for name, rows, fmt in (('plants_identification', A, pname), ('plant_dosha', Dz, lambda f: f), ('plant_disease', Cz, lambda f: f)):
    with open(f'results/hard_lists/{name}.tsv', 'w') as f:
        f.write('mean_acc\tall_wrong\tunit\tlabel\tn_items\tchance\t' + '\t'.join(T) + '\n')
        for m, a, k, nn, per, ch in rows:
            lab = pname(k) if name == 'plants_identification' else pname(k.split('.')[0]) + ' -> ' + ('.'.join(k.split('.')[2:]) if name == 'plant_dosha' else cn(k.split('.')[2]))
            f.write(f'{m:.3f}\t{a:.3f}\t{k}\t{lab}\t{nn}\t{ch}\t' + '\t'.join(f'{per[t]:.3f}' for t in T) + '\n')
print('\nwritten results/hard_lists/*.tsv')
