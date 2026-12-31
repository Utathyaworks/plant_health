"""Test-time baselines (vLLM), photo condition, released option order, one split.
Usage: python tt_baselines.py TAG METHOD SPLIT [N_SMOKE]
METHOD
  zs        zero-shot prompt and decoding as run.py (for trained checkpoints)
  cot       chain-of-thought, greedy, 768 tokens
  sc        self-consistency (Wang et al. 2023): 8 chain-of-thought samples, T=0.7, top-p 0.95, majority vote (ties: first sample)
            raw samples kept for best-of-N by self-certainty (selfcert.py)
  budget    budget forcing (Muennighoff et al. 2025): chain-of-thought; final answer removed, "Wait," appended once, 768 more tokens
  selftrans self-translate (Etxaniz et al. 2024): the model translates question and options into English, then answers the
            zero-shot prompt in English with the same photos (English items: zero-shot prompt unchanged)
  clp       cross-lingual prompting (Qin et al. 2023): understand the task in English step by step, then solve it in English
  fewshot   2 training questions of the same type and language (gold, plant-disjoint by split), with their photos, answer letter
            shown; at most 5 photos in the prompt (fewer examples if needed)
Output out/TAG.METHOD[.smoke].jsonl in the format score.py reads: 'out' holds 'Answer: X' for reasoning methods, raw text in 'raw'."""
import json, sys, os, time, re, hashlib, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageOps
from vllm import LLM, SamplingParams
from render import Renderer
from prompts import build_text, parse_answer, INSTR, ANS, MARK, img_label
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = os.environ.get('AYUR_KG', './kb/')
tag, meth, split = sys.argv[1:4]; limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SG = json.load(open(D + '/split/split_v1.json'))['split']
ALL = [json.loads(l) for l in open(D + '/items_v2.jsonl')]
X = [x for x in ALL if SG[x['group']] == split]
X.sort(key=lambda x: hashlib.md5(x['id'].encode()).hexdigest())
DIR = bool(os.environ.get('DIR'))   # direction subset: a fixed quarter of the test questions, all four languages of each
qid = lambda x: x['id'].rsplit('-', 1)[0]
if DIR: X = [x for x in X if int(hashlib.md5(qid(x).encode()).hexdigest()[:8], 16) % 4 == 0]
if limit:   # every language, single- and multi-photo items
    S, seen = [], C.Counter()
    for x in X:
        k = (x['lang'], len(x['images']) > 1)
        if seen[k] < max(1, limit // 8): S.append(x); seen[k] += 1
    X = S[:limit]
R = Renderer(tag)
rows = [l.rstrip('\n').split('\t') for l in open(K + 'photo_credits.tsv')]; h = rows[0]
path = {r[h.index('image_id')]: K + r[h.index('file')] for r in rows[1:]}
fn = f"{D}/eval/out/{tag}.{meth}{'.dir' if DIR else ''}{'.smoke' if limit else ''}.jsonl"
if limit and os.path.exists(fn): os.remove(fn)
done = {json.loads(l)['key'] for l in open(fn)} if os.path.exists(fn) else set()
X = [x for x in X if f"{x['id']}|photo|0" not in done]; print(meth, len(X), 'to run,', len(done), 'done', flush=True)
LANG = {'en': 'English', 'hi': 'Hindi', 'bn': 'Bengali', 'as': 'Assamese'}
COT = 'Think step by step about the question, then give your final answer on the last line as "Answer: <letter>".'
def ev_line(e, g):   # relatives' evidence shown in the prompt (KUGPO): same text at training and test time
    src = 'same genus' if g else 'same family or all plants'
    return f"\n\nEvidence from related plants in the training data ({src}): " + ', '.join(f'{k} {v:.2f}' for k, v in sorted(e.items())) + '.'
EVIN = {m['id']: m for m in map(json.loads, open(D + '/train/' + os.environ['EVIN'] + '.jsonl'))} if os.environ.get('EVIN') else {}
def body(x):   # photos with labels, question, options (no instruction, no answer cue)
    t, imgs = build_text(x, 'photo'); t = t[len(INSTR[x['lang']]) + 1:]; t = t[: t.rfind(ANS[x['lang']])].rstrip()
    if x['id'] in EVIN: t += ev_line(EVIN[x['id']]['e'], EVIN[x['id']]['genus_rel'])
    return t, imgs
def chat(msgs):   # multi-turn chat with the model's template; MARK -> image placeholder
    s = R.tok.apply_chat_template(msgs, chat_template=R.tpl, tokenize=False, add_generation_prompt=True)
    if R.strip_bos and s.startswith(R.tok.bos_token): s = s[len(R.tok.bos_token):]
    return s.replace(MARK, R.ph)
AR = re.compile(r'(?:answer|उत्तर|উত্তর|উত্তৰ)\s*(?:is|:)\s*\**\(?([A-H])\)?(?![A-Za-z])', re.I)
def final(text, L):   # last explicit "Answer: X"; else the parser on the last non-empty line
    m = [g for g in AR.findall(text or '') if g.upper() in L]
    if m: return m[-1].upper()
    lines = [l for l in (text or '').strip().split('\n') if l.strip()]
    return parse_answer(lines[-1], L) if lines else None
# few-shot pool: gold training items by (type, language)
POOL = C.defaultdict(list)
if meth == 'fewshot':
    for x in ALL:
        if SG[x['group']] == 'train' and x['status'] == 'gold': POOL[(x['tpl'], x['lang'])].append(x)
cache = {}
def load(i, side):
    if (i, side) not in cache:
        if len(cache) > 400: cache.clear()
        im = ImageOps.exif_transpose(Image.open(path[i])).convert('RGB'); im.thumbnail((side, side)); cache[(i, side)] = im
    return cache[(i, side)]
def mm(text, imgs):
    side = 1024 if len(imgs) == 1 else 640
    return {'prompt': text, **({'multi_modal_data': {'image': [load(i, side) for i in imgs]}} if imgs else {})}
llm = LLM(model=R.hf, dtype='bfloat16', gpu_memory_utilization=0.85, max_num_seqs=64, **R.cfg,
          limit_mm_per_prompt={'image': 5, 'video': 0}, mm_processor_cache_gb=0, seed=0, trust_remote_code=True)
def lp(o):
    try: return {d.decoded_token: round(d.logprob, 4) for d in o.logprobs[0].values()} if o.logprobs else None
    except Exception: return None
G = SamplingParams(temperature=0, max_tokens=768)
G48 = SamplingParams(temperature=0, max_tokens=48, logprobs=20)          # zero-shot decoding, as run.py
SC = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=768, seed=0)
def run_batch(B):
    out = []
    if meth in ('cot', 'sc', 'budget'):
        P = []
        for x in B:
            t, imgs = body(x); P.append(mm(chat([{'role': 'user', 'content': COT + '\n\n' + t}]), imgs))
        O = llm.generate(P, SC if meth == 'sc' else G, use_tqdm=False)
        if meth == 'budget':
            P2 = []
            for p, o in zip(P, O):
                y = o.outputs[0].text; i = max(y.rfind('Answer:'), y.rfind('answer:'))
                y = (y[:i] if i > 0 else y).rstrip() + '\nWait,'
                P2.append({**p, 'prompt': p['prompt'] + y})
            O2 = llm.generate(P2, G, use_tqdm=False)
        for k, (x, o) in enumerate(zip(B, O)):
            L = list(x['options'])
            if meth == 'sc':
                a = [final(s.text, L) for s in o.outputs]; c = C.Counter(v for v in a if v)
                best = max(c.values()) if c else 0; pick = next((v for v in a if v and c[v] == best), None)
                out.append(dict(out=f'Answer: {pick}' if pick else '', raw=[s.text for s in o.outputs], votes=a))
            elif meth == 'budget':
                pre = P2[k]['prompt'][len(P[k]['prompt']):]; y = pre + O2[k].outputs[0].text
                pick = final(O2[k].outputs[0].text, L) or final(y, L)
                out.append(dict(out=f'Answer: {pick}' if pick else '', raw=y, n_tok=len(o.outputs[0].token_ids) + len(O2[k].outputs[0].token_ids)))
            else:
                y = o.outputs[0].text; pick = final(y, L)
                out.append(dict(out=f'Answer: {pick}' if pick else '', raw=y, n_tok=len(o.outputs[0].token_ids)))
    elif meth == 'zs':   # zero-shot prompt and decoding exactly as run.py (used for trained checkpoints)
        P = [mm(R(x, 'photo')[0], x['images']) for x in B]
        for o in llm.generate(P, G48, use_tqdm=False):
            y = o.outputs[0]; out.append(dict(out=y.text, lp1=lp(y)))
    elif meth == 'selftrans':
        T = []; idx = []
        for k, x in enumerate(B):
            if x['lang'] != 'en':
                t, _ = body(x); t = re.sub(re.escape(MARK) + r'\n?', '', t)
                T.append({'prompt': chat([{'role': 'user', 'content': 'Translate the following text into English. Keep the image labels and the option letters.\n\n' + t}])}); idx.append(k)
        TO = llm.generate(T, SamplingParams(temperature=0, max_tokens=768), use_tqdm=False) if T else []
        tr = {k: o.outputs[0].text.strip() for k, o in zip(idx, TO)}
        P = []
        for k, x in enumerate(B):
            if x['lang'] == 'en': t, imgs = build_text(x, 'photo'); P.append(mm(R(x, 'photo')[0], imgs)); continue
            imgs = x['images']; head = ''.join(f'{img_label(n, "en")}:\n{MARK}\n' for n in range(1, len(imgs) + 1))
            txt = re.sub(r'^(?:Image|Photo) \d+:?\s*$', '', tr[k], flags=re.M).strip()
            P.append(mm(chat([{'role': 'user', 'content': f"{INSTR['en']}\n{head}{txt}\n\n{ANS['en']}"}]), imgs))
        O = llm.generate(P, G48, use_tqdm=False)
        for k, (x, o) in enumerate(zip(B, O)):
            y = o.outputs[0]; out.append(dict(out=y.text, lp1=lp(y), translation=tr.get(k)))
    elif meth == 'clp':
        P = []; M1 = []
        for x in B:
            t, imgs = body(x)
            m = [{'role': 'user', 'content': f"Please act as an expert in multi-lingual understanding in {LANG[x['lang']]}.\n\nRequest:\n{t}\n\nLet's understand the task in English step-by-step!"}]
            M1.append(m); P.append(mm(chat(m), imgs))
        O = llm.generate(P, G, use_tqdm=False); P2 = []
        for x, m, p, o in zip(B, M1, P, O):
            m2 = m + [{'role': 'assistant', 'content': o.outputs[0].text},
                      {'role': 'user', 'content': "After understanding, you should act as an expert in Ayurveda in English.\nLet's resolve the task you understand above step-by-step!\nFinally, you should format your answer as 'Answer: <letter>'."}]
            P2.append({**p, 'prompt': chat(m2)})
        O2 = llm.generate(P2, G, use_tqdm=False)
        for x, o, o2 in zip(B, O, O2):
            pick = final(o2.outputs[0].text, list(x['options']))
            out.append(dict(out=f'Answer: {pick}' if pick else '', raw=[o.outputs[0].text, o2.outputs[0].text]))
    elif meth == 'fewshot':
        P = []
        for x in B:
            pool = sorted(POOL[(x['tpl'], x['lang'])], key=lambda e: hashlib.md5((x['id'] + e['id']).encode()).hexdigest())
            ex = []; nimg = len(x['images'])
            for e in pool:
                if len(ex) == 2: break
                if nimg + len(e['images']) <= 5: ex.append(e); nimg += len(e['images'])
            msgs = []; imgs = []
            for e in ex:
                t, ei = build_text(e, 'photo'); msgs += [{'role': 'user', 'content': t}, {'role': 'assistant', 'content': e['answer']}]; imgs += ei
            t, xi = build_text(x, 'photo'); msgs.append({'role': 'user', 'content': t}); imgs += xi
            # one photo size for the whole prompt, as in run.py for multi-photo prompts
            P.append({'prompt': chat(msgs), 'multi_modal_data': {'image': [load(i, 1024 if len(imgs) == 1 else 640) for i in imgs]}, 'n_ex': len(ex)})
        O = llm.generate([{k: v for k, v in p.items() if k != 'n_ex'} for p in P], G48, use_tqdm=False)
        for p, o in zip(P, O):
            y = o.outputs[0]; out.append(dict(out=y.text, lp1=lp(y), n_ex=p['n_ex']))
    return out
t0 = time.time(); n = ok = 0
with open(fn, 'a') as f:
    for s in range(0, len(X), 512):
        B = X[s:s + 512]
        for x, r in zip(B, run_batch(B)):
            r.setdefault('lp1', None)
            f.write(json.dumps({'key': f"{x['id']}|photo|0", **r}, ensure_ascii=False) + '\n'); n += 1
            ok += parse_answer(r['out'], list(x['options'])) is not None
        f.flush(); print(meth, s + len(B), '/', len(X), round(time.time() - t0), 's', flush=True)
print(f'{meth} parse rate {ok}/{n}', flush=True)
if limit:
    for l in list(open(fn))[:3]:
        r = json.loads(l); print('SAMPLE', r['key'], 'OUT', repr(r['out'][:60]), 'RAW', repr(str(r.get('raw') or r.get('translation'))[:400]), flush=True)
    if n and ok / n < 0.8: print('SMOKE FAILED', flush=True); sys.exit(1)
print('COMPLETE', flush=True)
