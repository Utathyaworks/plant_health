"""AyurVQA v2 zero-shot run. Usage: python run.py TAG [N_SMOKE]
Conditions: photo (every item) and named (items with a named version). Raw reply + first-token top-20 log-probs kept.
Smoke mode: N prompts incl. the longest multi-photo ones and every language; prints rendered prompts; exits 1 if <80% parse."""
import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageOps
from vllm import LLM, SamplingParams
from render import Renderer; from prompts import parse_answer, rotate, movable
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = os.environ.get('AYUR_KG', './kb/')
tag = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
R = Renderer(tag)
rows = [l.rstrip('\n').split('\t') for l in open(K + 'photo_credits.tsv')]; h = rows[0]
path = {r[h.index('image_id')]: K + r[h.index('file')] for r in rows[1:]}
P = []
for l in open(D + '/items_v2.jsonl'):
    x = json.loads(l)
    # main run: the question as released (r=0). ROT=1: every answer position, a separate ablation (out/TAG.rot.jsonl)
    for r in (range(len(movable(x))) if os.environ.get('ROT') else (0,)):
        P.append(dict(key=f"{x['id']}|photo|{r}", x=rotate(x, r), cond='photo'))
    if x.get('named'): P.append(dict(key=f"{x['id']}|named|0", x=x, cond='named'))
if limit:
    worst = sorted(P, key=lambda p: -len(p['x']['images']))[:6]
    ids = {next(q['x']['id'] for q in P if q['x']['lang'] == lg and len(q['x']['images']) > 1) for lg in ('en', 'hi', 'bn', 'as')}
    lang = [p for p in P if p['x']['id'] in ids][:12]      # every rotation of one multi-photo question per language
    seen = set(); S = []
    for p in worst + lang + P[::max(1, len(P) // max(1, limit - 14))]:
        if p['key'] not in seen: seen.add(p['key']); S.append(p)
    P = S[:limit]
os.makedirs(D + '/eval/out', exist_ok=True)
if os.environ.get('KEYS'): want = set(open(os.environ['KEYS']).read().split()); P = [p for p in P if p['key'] in want]   # rerun a listed subset
fn = f"{D}/eval/out/{tag}{'.rot' if os.environ.get('ROT') else ''}{'.smoke' if limit else ''}{os.environ.get('OUTSUF', '')}.jsonl"
if limit and os.path.exists(fn): os.remove(fn)
done = {json.loads(l)['key'] for l in open(fn)} if os.path.exists(fn) else set()
P = [p for p in P if p['key'] not in done]; import hashlib; P.sort(key=lambda p: hashlib.md5(p['key'].encode()).hexdigest())   # fixed random order: a partial run is a fair sample
print(len(P), 'to run,', len(done), 'done', flush=True)
if os.environ.get('DRY'):
    for p in P: print('DRY', p['key'], len(R(p['x'], p['cond'])[1]), 'photos', flush=True)
    sys.exit(0)
llm = LLM(model=R.hf, dtype='bfloat16', gpu_memory_utilization=0.85, max_num_seqs=64, **R.cfg,
          limit_mm_per_prompt={'image': 5, 'video': 0}, mm_processor_cache_gb=0, seed=0, trust_remote_code=True)   # cache off: vLLM 0.11 cache assertion bug
cache = {}
def load(i, side):
    if (i, side) not in cache:
        if len(cache) > 400: cache.clear()
        im = ImageOps.exif_transpose(Image.open(path[i])).convert('RGB'); im.thumbnail((side, side)); cache[(i, side)] = im
    return cache[(i, side)]
def lp(o):
    try: return {d.decoded_token: round(d.logprob, 4) for d in o.logprobs[0].values()} if o.logprobs else None
    except Exception: return None
sp = SamplingParams(temperature=0, max_tokens=int(os.environ.get('MAXTOK', 48)), logprobs=20)   # MAXTOK: longer limit for cut-off replies
t = time.time(); ok = n = 0
with open(fn, 'a') as f:
    for s in range(0, len(P), 1024):
        B = P[s:s + 1024]; inp = []
        for p in B:
            text, imgs = R(p['x'], p['cond']); side = 1024 if len(imgs) == 1 else 640
            inp.append({'prompt': text, **({'multi_modal_data': {'image': [load(i, side) for i in imgs]}} if imgs else {})})
            if limit and s == 0 and len(inp) <= 2 and imgs: print('RENDERED', p['key'], '\n' + text, flush=True)
        O = llm.generate(inp, sp, use_tqdm=False)
        for p, o in zip(B, O):
            y = o.outputs[0]; L = list((p['x']['named'] if p['cond'] == 'named' else p['x'])['options'])
            f.write(json.dumps({'key': p['key'], 'out': y.text, 'n_tok': len(y.token_ids), 'finish': y.finish_reason, 'lp1': lp(y)}, ensure_ascii=False) + '\n')
            n += 1; ok += parse_answer(y.text, L) is not None
        f.flush(); print(s + len(B), '/', len(P), round(time.time() - t), 's', flush=True)
print(f'parse rate {ok}/{n}', flush=True)
if limit:
    for l in list(open(fn))[:8]: print('SAMPLE', l.strip()[:200], flush=True)
    if n and ok / n < 0.8: print('SMOKE FAILED', flush=True); sys.exit(1)
print('COMPLETE', flush=True)
