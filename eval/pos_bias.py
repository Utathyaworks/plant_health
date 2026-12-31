import json, collections as C
by = C.defaultdict(C.Counter); perm = C.Counter(); worst = []
for l in open('items_v2.jsonl'):
    x = json.loads(l)
    if x['lang'] != 'en': continue
    fx = set(x.get('fixed_last') or []); mov = [k for k in x['options'] if k not in fx]
    g = x['answer']; by[(x['tpl'], len(mov))][g if g in mov else 'fixed'] += 1; perm[x.get('permutable')] += 1
for (t, n), c in sorted(by.items()):
    tot = sum(c.values()); sh = {k: round(v / tot, 2) for k, v in sorted(c.items())}
    mx = max(v for k, v in c.items() if k != 'fixed') / max(1, sum(v for k, v in c.items() if k != 'fixed'))
    worst.append((round(mx - 1 / n, 3), t, n, tot, sh))
for w in sorted(worst, reverse=True)[:12]: print(w)
print('permutable flag', dict(perm))
