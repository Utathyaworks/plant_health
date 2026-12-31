"""Methods computed from the layer probe (no generation). Choices are fit on the training-plant probe only.
Usage: python layer_methods.py TAG     reads out/TAG.layers.test.jsonl and out/TAG.layers.train.jsonl
Writes out/TAG.<method>.jsonl ('Answer: X', score.py format) for:
  final    argmax of the final-layer letter distribution (the zero-shot first-token rule; reference for the rows below)
  dola     DoLa (Chuang et al. 2024): log p_final - log p_m over letters, m = layer with the largest JSD to the final layer
           within a bucket (lower or upper half), bucket chosen on training plants; plausibility p >= 0.1 max p_final
  vcd      VCD (Leng et al. 2024): (1 + a) log p - a log p_noised, a = 1, plausibility 0.1 (paper defaults)
  clc4     N1 upper bound: per question, sum over its four language versions of w_lang * log p_final (benchmark translations);
           w fit on training plants; every language version gets the consensus answer
  traj     N2 layer trajectory: if a layer in [lo, final) is confident (max p >= tau) in a letter that the final layer does not
           pick, answer that letter; (lo, tau) chosen on training plants
  lens     N2b learned layer ensemble: score(k) = sum_l w_l log p_l(k), w fit by conditional logit on training plants
Also prints the layer at which the eventual answer first becomes the top letter, for right and wrong items ('flip' analysis)."""
import json, sys, os, math, collections as C
import numpy as np
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
X = {x['id']: x for x in map(json.loads, open(D + '/items_v2.jsonl'))}
def load(split):
    R = []
    for l in open(f'{D}/eval/out/{tag}.layers.{split}.jsonl'):
        r = json.loads(l); x = X[r['id']]; L = list(x['options'])
        M = np.array([[d.get(k) if d.get(k) is not None else -30.0 for k in L] for d in r['L']], dtype=np.float64)   # layers x letters
        M = M - np.logaddexp.reduce(M, axis=1, keepdims=True)                                                         # renormalise over options
        V = None
        if r['V']:
            V = np.array([r['V'].get(k) if r['V'].get(k) is not None else -30.0 for k in L]); V = V - np.logaddexp.reduce(V)
        R.append(dict(id=r['id'], q=r['id'].rsplit('-', 1)[0], lang=x['lang'], L=L, y=L.index(x['answer']), M=M, J=np.array(r['J']), V=V,
                      gold=x['status'] == 'gold'))
    return R
TR, TE = load('train'), load('test')
nl = TE[0]['M'].shape[0] - 1
acc = lambda R, f: np.mean([f(r) == r['y'] for r in R if r['gold']])
# ---- DoLa
def dola(r, bucket):
    lo, hi = (0, nl // 2) if bucket == 0 else (nl // 2, nl)
    m = lo + int(np.argmax(r['J'][lo:hi])); f = r['M'][-1]; s = f - r['M'][m]
    s[f < np.log(0.1) + f.max()] = -np.inf; return int(np.argmax(s))
bk = max((0, 1), key=lambda b: acc(TR, lambda r: dola(r, b)))
# ---- VCD
def vcd(r, a=1.0):
    f = r['M'][-1]
    if r['V'] is None: return int(np.argmax(f))
    s = (1 + a) * f - a * r['V']; s[f < np.log(0.1) + f.max()] = -np.inf; return int(np.argmax(s))
# ---- N1: cross-lingual consensus (benchmark translations: upper bound)
def by_q(R):
    g = C.defaultdict(list); [g[r['q']].append(r) for r in R]; return g
def clc_pred(R, w):
    P = {}
    for q, rs in by_q(R).items():
        if len({tuple(r['L']) for r in rs}) > 1: [P.__setitem__(r['id'], int(np.argmax(r['M'][-1]))) for r in rs]; continue
        s = sum(w[r['lang']] * r['M'][-1] for r in rs); [P.__setitem__(r['id'], int(np.argmax(s))) for r in rs]
    return P
grid = [0.0, 0.5, 1.0, 1.5, 2.0]; best = None
for we in grid[1:]:
    for wh in grid:
        for wb in grid:
            for wa in grid:
                w = dict(en=we, hi=wh, bn=wb, as_=wa); w['as'] = w.pop('as_'); P = clc_pred(TR, w)
                a = np.mean([P[r['id']] == r['y'] for r in TR if r['gold']])
                if best is None or a > best[0]: best = (a, w)
W = best[1]
# ---- N2: trajectory rule and learned layer ensemble
def traj(r, lo, tau):
    f = int(np.argmax(r['M'][-1]))
    for l in range(nl - 1, lo - 1, -1):
        p = np.exp(r['M'][l]); k = int(np.argmax(p))
        if k != f and p[k] >= tau: return k
    return f
cands = [(lo, t) for lo in range(nl // 2, nl, 2) for t in (0.5, 0.6, 0.7, 0.8, 0.9)]
lo_t = max(cands, key=lambda c: acc(TR, lambda r: traj(r, *c)))
def fit_lens(R, iters=300, lr=0.5):
    w = np.zeros(nl + 1); w[-1] = 1.0; G = [r for r in R if r['gold']]
    for _ in range(iters):
        g = np.zeros_like(w)
        for r in G:
            s = w @ r['M']; p = np.exp(s - np.logaddexp.reduce(s)); g += r['M'][:, r['y']] - r['M'] @ p
        w += lr * g / len(G)
    return w
WL = fit_lens(TR)
lens = lambda r: int(np.argmax(WL @ r['M']))
# ---- write outputs and report
M = {'final': lambda r: int(np.argmax(r['M'][-1])), 'dola': lambda r: dola(r, bk), 'vcd': vcd, 'traj': lambda r: traj(r, *lo_t), 'lens': lens}
PC = {**clc_pred(TR, W), **clc_pred(TE, W)}; M['clc4'] = lambda r: PC[r['id']]
for name, f in M.items():
    with open(f'{D}/eval/out/{tag}.{name}.jsonl', 'w') as fo:
        for r in TE: fo.write(json.dumps({'key': f"{r['id']}|photo|0", 'out': f"Answer: {r['L'][f(r)]}", 'lp1': None}) + '\n')
    print(f'{name:6s} test acc (gold) {100 * acc(TE, f):.1f}   train {100 * acc(TR, f):.1f}')
print('DoLa bucket', ['lower', 'upper'][bk], '| CLC weights', W, '| traj (lo, tau)', lo_t, '| lens weights (last 6)', np.round(WL[-6:], 2))
# flip analysis: first layer from which the final answer stays the top letter
def settle(r):
    f = int(np.argmax(r['M'][-1])); l = nl
    while l > 0 and int(np.argmax(r['M'][l - 1])) == f: l -= 1
    return l
for ok in (True, False):
    s = [settle(r) for r in TE if r['gold'] and (int(np.argmax(r['M'][-1])) == r['y']) == ok]
    print('settle layer,', 'right' if ok else 'wrong', 'answers: median', int(np.median(s)), 'of', nl)
was = np.mean([any(int(np.argmax(r['M'][l])) == r['y'] and np.exp(r['M'][l]).max() >= 0.5 for l in range(nl // 2, nl)) for r in TE
               if r['gold'] and int(np.argmax(r['M'][-1])) != r['y']])
print(f'wrong final answers where a later-half layer was confidently right (p>=0.5): {100 * was:.1f}%')
