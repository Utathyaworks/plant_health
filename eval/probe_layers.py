"""Internal-layer probe for one model (Hugging Face forward, no generation).
Usage: python probe_layers.py TAG SPLIT [N_SMOKE]     e.g. qwen25vl-3b test 20
Per item (photo condition, released option order), at the answer position:
  L[l][k]  log-probability of option letter k after layer l (logit lens: final norm + lm_head on layer l; l = 0 embeddings ... n final)
  J[l]     Jensen-Shannon divergence between layer l and the final layer over the full vocabulary (DoLa layer choice)
  V[k]     final-layer letter log-probabilities with every photo noised (VCD contrast input; DDPM forward noise, t=500 of 1000)
Letter probability = sum over the tokens that spell it ('A', ' A'), as in score.py. Output: out/TAG.layers.SPLIT.jsonl"""
import json, sys, os, math, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, numpy as np
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForImageTextToText
from render import Renderer
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = os.environ.get('AYUR_KG', './kb/')
tag, split = sys.argv[1], sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SG = json.load(open(D + '/split/split_v1.json'))['split']
R = Renderer(tag)
rows = [l.rstrip('\n').split('\t') for l in open(K + 'photo_credits.tsv')]; h = rows[0]
path = {r[h.index('image_id')]: K + r[h.index('file')] for r in rows[1:]}
X = [x for x in map(json.loads, open(D + '/items_v2.jsonl')) if SG[x['group']] == split]
X.sort(key=lambda x: hashlib.md5(x['id'].encode()).hexdigest())
if limit: X = X[:limit]
if split == 'train': X = [x for x in X if x['status'] == 'gold']
if os.environ.get('MAXN'): X = X[:int(os.environ['MAXN'])]   # fixed hash-ordered sample (train probe for fitting weights)
fn = f"{D}/eval/out/{tag}.layers.{split}{'.smoke' if limit else ''}.jsonl"
if limit and os.path.exists(fn): os.remove(fn)
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
X = [x for x in X if x['id'] not in done]; print(len(X), 'to run,', len(done), 'done', flush=True)
proc = AutoProcessor.from_pretrained(R.hf, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(R.hf, torch_dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True).eval()
lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
norm, head = lm.norm, model.lm_head
tok = R.tok
def letter_ids(L):
    ids = {}
    for k in L:
        s = set()
        for v in (k, ' ' + k):
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1: s.add(t[0])
        ids[k] = sorted(s)
    return ids
# DDPM linear schedule, t = 500 (VCD default noise step)
betas = np.linspace(1e-4, 0.02, 1000); abar = np.cumprod(1 - betas)[499]
rng = np.random.default_rng(0)
def noised(im):
    a = np.asarray(im, dtype=np.float32) / 127.5 - 1
    a = math.sqrt(abar) * a + math.sqrt(1 - abar) * rng.standard_normal(a.shape).astype(np.float32)
    return Image.fromarray(((np.clip(a, -1, 1) + 1) * 127.5).astype(np.uint8))
def load(i, side):
    im = ImageOps.exif_transpose(Image.open(path[i])).convert('RGB'); im.thumbnail((side, side)); return im
@torch.no_grad()
def forward(text, imgs, hidden):
    enc = proc(text=[text], images=imgs or None, return_tensors='pt').to('cuda')
    o = model(**enc, output_hidden_states=hidden, use_cache=False)
    return o
def letters(logp, ids):
    return {k: float(torch.logsumexp(logp[v], 0)) if v else None for k, v in ids.items()}
t0 = time.time(); n = 0
with open(fn, 'a') as f:
    for x in X:
        text, im_ids = R(x, 'photo'); side = 1024 if len(im_ids) == 1 else 640
        imgs = [load(i, side) for i in im_ids]; ids = letter_ids(list(x['options']))
        o = forward(text, imgs, True); hs = o.hidden_states; nl = len(hs) - 1
        lp_layers = []
        for l, hst in enumerate(hs):
            v = hst[0, -1]
            if l < nl: v = norm(v)
            lp_layers.append(torch.log_softmax(head(v).float(), -1))
        fin = lp_layers[-1]; pf = fin.exp()
        J = []
        for lp in lp_layers:
            m = 0.5 * (pf + lp.exp()); lm_ = m.clamp_min(1e-30).log()
            J.append(float(0.5 * (pf * (fin - lm_)).sum() + 0.5 * (lp.exp() * (lp - lm_)).sum()))
        L = [letters(lp, ids) for lp in lp_layers]
        V = None
        if imgs:
            ov = forward(text, [noised(im) for im in imgs], False)
            V = letters(torch.log_softmax(ov.logits[0, -1].float(), -1), ids)
        f.write(json.dumps({'id': x['id'], 'n_layers': nl, 'L': [{k: (round(v, 4) if v is not None else None) for k, v in d.items()} for d in L],
                            'J': [round(j, 5) for j in J], 'V': V and {k: (round(v, 4) if v is not None else None) for k, v in V.items()}}, ensure_ascii=False) + '\n')
        n += 1
        if n % 200 == 0: f.flush(); print(n, '/', len(X), round(time.time() - t0), 's', flush=True)
print('COMPLETE', n, round(time.time() - t0), 's', flush=True)
if limit:
    for l in list(open(fn))[:2]:
        r = json.loads(l); fin = r['L'][-1]; print('SAMPLE', r['id'], 'layers', r['n_layers'], 'final', fin, 'J[0],J[mid]', r['J'][0], r['J'][r['n_layers'] // 2], 'V', r['V'], flush=True)
