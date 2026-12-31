"""RL post-training baselines with TRL GRPOTrainer (LoRA, vLLM colocated generation), Qwen2.5-VL-3B.
Usage: python grpo.py --algo grpo|dapo|drgrpo|gspo|r1|xlgrpo --name NAME [--init CKPT_NAME] [--n N_SMOKE]
  grpo    Shao et al. 2024: group-normalised advantages, token-level ratio, KL beta 0.04
  dapo    Yu et al. 2025: token-level loss, clip-higher (0.2 / 0.28), no KL, truncated completions masked
          (dynamic sampling is not in TRL and is not used)
  drgrpo  Liu et al. 2025: no std normalisation of rewards, no length normalisation (constant), no KL
  gspo    Zheng et al. 2025: sequence-level importance ratio, clip 3e-4 / 4e-4, no KL
  r1      R1-style VLM RL as in Visual-RFT / VLM-R1 / MedVLM-R1: <think>...</think><answer>X</answer> template,
          reward = accuracy + format, GRPO loss with KL beta 0.04
  xlgrpo  cross-lingual group-relative optimisation (this work): a group = one question in its four languages x 2 samples,
          so the baseline is the cross-lingual mean; reward = correct 1 / Not sure 0 / wrong -abst, + agree if the answer
          matches the majority of the other languages; --xlgroup 0 keeps per-prompt groups (ablation); KL beta 0.04 as grpo
Prompts: chain-of-thought instruction (as tt_baselines.py cot) for grpo/dapo/drgrpo/gspo; the think/answer instruction for r1.
Reward: 1 if the final answer letter equals the gold letter (+1 format reward for r1).
Data: one epoch over the gold training questions, one language per question drawn so each language is used equally.
Fixed settings (no development set): 8 samples per prompt, 64 prompts per step, 512 new tokens, T=1.0,
LoRA rank 16 / alpha 32 on language-model linear layers, lr 2e-5 constant after 3% warm-up, final checkpoint.
--init: start from ckpt/CKPT_NAME/merged (supervised fine-tuning, then RL).
  eapo    evidence-anchored policy optimisation (this work), run with --init kin: reward = (1-lam)*correct + lam*e(x)[answer]
          + knowledge-verified claim term (cw); KL beta 0.04 to the init (the relative-informed SFT model, LoRA disabled);
          Dr.GRPO normalisation (no std, constant length), DAPO clip-higher 0.2/0.28, truncated completions masked.
          The per-question adaptive KL weight is not in this version (fixed beta)."""
import json, os, sys, argparse, random, re, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from datasets import Dataset, Features, Sequence, Value, Image as DImage
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig
from render import Renderer
from prompts import MARK
ap = argparse.ArgumentParser()
ap.add_argument('--algo', required=True); ap.add_argument('--name', required=True); ap.add_argument('--init', default='')
ap.add_argument('--agree', type=float, default=0.5); ap.add_argument('--abst', type=float, default=0.25); ap.add_argument('--xlgroup', type=int, default=1)
ap.add_argument('--n', type=int, default=0); ap.add_argument('--steps', type=int, default=0)   # direction runs: fixed step budget
ap.add_argument('--data', default='gold'); ap.add_argument('--evin', default='')
ap.add_argument('--lam', type=float, default=0.3); ap.add_argument('--cw', type=float, default=0.2); ap.add_argument('--meta', default='eapo_meta')   # eapo evidence weight, claim weight
a = ap.parse_args()
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{D}/ckpt/{a.name}'
R = Renderer('qwen25vl-3b'); BASE = f'{D}/ckpt/{a.init}/merged' if a.init else R.hf
COT = 'Think step by step about the question, then give your final answer on the last line as "Answer: <letter>".'
R1 = ('First output the thinking process in <think> </think> tags and then output the final answer, the option letter only, '
      'in <answer> </answer> tags.')
rows = [json.loads(l) for l in open(D + f'/train/{a.data}.jsonl')]
def ev_line(e, g):   # relatives' evidence shown in the prompt (KUGPO): same text at training and test time
    src = 'same genus' if g else 'same family or all plants'
    return f"\n\nEvidence from related plants in the training data ({src}): " + ', '.join(f'{k} {v:.2f}' for k, v in sorted(e.items())) + '.'
EVIN = {m['id']: m for m in map(json.loads, open(D + f'/train/{a.evin}.jsonl'))} if a.evin else {}
print('evidence in prompt:', a.evin or 'none', len(EVIN), flush=True)
qid = lambda r: r['id'].rsplit('-', 1)[0]           # question id without the language suffix
byq = C.defaultdict(dict); [byq[qid(r)].__setitem__(r['lang'], r) for r in rows]
Q = sorted(byq); random.Random(0).shuffle(Q)
langs = ['en', 'hi', 'bn', 'as']; sel = []
if a.algo == 'xlgrpo':   # every question with all four languages verified; its four rows kept together (en, hi, bn, as)
    Q4 = [q for q in Q if all(lg in byq[q] for lg in langs)]
    if a.n: Q4 = Q4[:max(1, a.n // 4)]
    for q in Q4: sel += [byq[q][lg] for lg in langs]
else:
  for i, q in enumerate(Q):                          # round-robin language, falling back to any available one
    av = byq[q]; lg = langs[i % 4]; sel.append(av[lg] if lg in av else av[sorted(av)[0]])
  if a.n: sel = sel[:a.n]
OK = {}
for l in open(D + '/items_v2.jsonl'):
    x = json.loads(l); OK[x['id']] = next((k for k, v in x['option_keys'].items() if v == 'NOT_SURE'), '')
print('questions', len(sel), C.Counter(r['lang'] for r in sel), flush=True)
def content(r):
    body = r['cot_body']; ins = R1 if a.algo == 'r1' else COT
    if r['id'] in EVIN: body += ev_line(EVIN[r['id']]['e'], EVIN[r['id']]['genus_rel'])
    parts = (ins + '\n\n' + body).split(MARK); c = []
    for k, t in enumerate(parts):
        if t: c.append({'type': 'text', 'text': t})
        if k < len(parts) - 1: c.append({'type': 'image'})
    return [{'role': 'user', 'content': c}]
META = {}
if a.algo == 'eapo':
    for l in open(D + f'/train/{a.meta}.jsonl'):
        m = json.loads(l); META[m['id']] = m
ds = Dataset.from_list([{'prompt': content(r), 'images': r['images'], 'answer': r['answer'], 'letters': ''.join(r['letters']),
                         'qid': qid(r), 'lang': r['lang'], 'ns': OK[r['id']],
                         'ev': json.dumps(META.get(r['id'], {}).get('e') or {}),
                         'own': json.dumps(META.get(r['id'], {}).get('own') or {})} for r in sel])
ds = ds.cast_column('images', Sequence(DImage()))
AR = re.compile(r'(?:answer|उत्तर|উত্তর|উত্তৰ)\s*(?:is|:)\s*\**\(?([A-H])\)?(?![A-Za-z])', re.I)
TAG = re.compile(r'<answer>\s*\(?([A-H])\)?[^<]*</answer>', re.S)
FMT = re.compile(r'^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$', re.S)
def text_of(c): return c[0]['content'] if isinstance(c, list) else c
def pick(t, L):
    if a.algo == 'r1':
        m = TAG.findall(t); return m[-1] if m and m[-1] in L else None
    m = [g.upper() for g in AR.findall(t) if g.upper() in L]; return m[-1] if m else None
def r_acc(prompts, completions, answer, letters, **kw):
    return [1.0 if pick(text_of(c), L) == y else 0.0 for c, y, L in zip(completions, answer, letters)]
def r_xl(prompts, completions, answer, letters, qid, lang, ns, **kw):
    # XL-GRPO reward: +1 correct, 0 'Not sure', -abst wrong or no answer; + agree if the answer equals the majority answer
    # of the same question's completions in the other three languages (within the generation batch)
    P = [pick(text_of(c), L) for c, L in zip(completions, letters)]
    G = C.defaultdict(list); [G[q].append(i) for i, q in enumerate(qid)]
    out = []
    for i, (p, y, n_) in enumerate(zip(P, answer, ns)):
        r = 1.0 if p == y else (0.0 if (p is not None and p == n_) else -a.abst)
        oth = C.Counter(P[j] for j in G[qid[i]] if lang[j] != lang[i] and P[j] is not None)
        if p is not None and oth and oth.most_common(1)[0][0] == p and oth.most_common(1)[0][1] > sum(oth.values()) / 2: r += a.agree
        out.append(r)
    return out
TR = None
def ramp():   # smooth introduction: evidence and claim weights rise linearly from 0 over the first half of training
    if TR is None or not TR.state.max_steps: return 0.0
    return min(1.0, TR.state.global_step / max(1, 0.5 * TR.state.max_steps))
def r_ev(prompts, completions, answer, letters, ev, **kw):
    # EAPO evidence-smoothed accuracy: (1-lam)*[pred == gold] + lam*e(x)[pred]; the expected value of this reward is maximised by the
    # SFT target q = (1-lam)*gold + lam*e(x). Rows without evidence: plain accuracy.
    out = []
    for c, y, L, e in zip(completions, answer, letters, ev):
        p = pick(text_of(c), L); e = json.loads(e); l_ = a.lam * ramp()
        out.append(((1 - l_) * (p == y) + l_ * e.get(p, 0.0)) if e else float(p == y))
    return out
RW = {'madhura': ('rasa', 'madhura'), 'amla': ('rasa', 'amla'), 'lavana': ('rasa', 'lavana'), 'lavaṇa': ('rasa', 'lavana'),
      'katu': ('rasa', 'katu'), 'kaṭu': ('rasa', 'katu'), 'tikta': ('rasa', 'tikta'), 'kashaya': ('rasa', 'kashaya'),
      'kaṣāya': ('rasa', 'kashaya'), 'kasaya': ('rasa', 'kashaya'), 'ushna': ('virya', 'ushna'), 'uṣṇa': ('virya', 'ushna'),
      'usna': ('virya', 'ushna'), 'sheeta': ('virya', 'sheeta'), 'shita': ('virya', 'sheeta'), 'śīta': ('virya', 'sheeta'),
      'sita': ('virya', 'sheeta')}
CW = re.compile(r'(?<![\w])(' + '|'.join(sorted(map(re.escape, RW), key=len, reverse=True)) + r')(?![\w])', re.I)
NEG = re.compile(r'\b(not|no|non|neither|nor|without|lacks?)\b(\W+\w+){0,2}\W*$', re.I)
def r_claim(prompts, completions, own, **kw):
    # EAPO knowledge-verified claims: rasa / virya terms the trace asserts about the question plant are checked against that
    # plant's training facts (a rasa term is consistent if it is the plant's rasa or vipaka); negated mentions are skipped.
    # reward = cw * (consistent - contradicting) / mentions, 0 when the plant has no facts or the trace names none.
    out = []
    for c, o in zip(completions, own):
        o = json.loads(o); t = text_of(c)
        if not o: out.append(0.0); continue
        good = bad = 0
        for m in CW.finditer(t):
            if NEG.search(t[max(0, m.start() - 40):m.start()]): continue
            at, v = RW[m.group(1).lower()]
            known = set(o.get('rasa', [])) | set(o.get('vipaka', [])) if at == 'rasa' else set(o.get('virya', []))
            if not known: continue
            good += v in known; bad += v not in known
        out.append(a.cw * ramp() * (good - bad) / (good + bad) if good + bad else 0.0)
    return out
def r_fmt(prompts, completions, **kw):
    return [1.0 if FMT.match(text_of(c)) else 0.0 for c in completions]
common = dict(output_dir=OUT, per_device_train_batch_size=2, gradient_accumulation_steps=256, num_generations=8,   # 40 GB GPUs: 2 completions per forward, same 512 per step
              max_prompt_length=None, max_completion_length=512, temperature=1.0, learning_rate=2e-5,
              lr_scheduler_type='constant_with_warmup', warmup_ratio=0.03, num_train_epochs=1, bf16=True,
              gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
              use_vllm=True, vllm_mode='colocate', vllm_gpu_memory_utilization=0.35, logging_steps=1,
              save_strategy='steps', save_steps=25, save_total_limit=1, report_to=[], seed=0, log_completions=False,
              remove_unused_columns=False, max_steps=2 if a.n else (a.steps or -1))
if a.n: common.update(gradient_accumulation_steps=8)
algo = {'grpo': dict(beta=0.04, loss_type='grpo'),
        'r1': dict(beta=0.04, loss_type='grpo'),
        'dapo': dict(beta=0.0, loss_type='dapo', epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True),
        'drgrpo': dict(beta=0.0, loss_type='dr_grpo', scale_rewards='none'),
        'xlgrpo': dict(beta=0.04, loss_type='grpo', shuffle_dataset=False),
        'eapo': dict(beta=0.04, loss_type='dr_grpo', scale_rewards='none', epsilon=0.2, epsilon_high=0.28,
                     mask_truncated_completions=True),
        'gspo': dict(beta=0.0, loss_type='grpo', importance_sampling_level='sequence', epsilon=3e-4, epsilon_high=4e-4,
                     steps_per_generation=4 * 64)}[a.algo]
if a.algo == 'gspo': common['gradient_accumulation_steps'] = 64   # 4 optimizer steps per generation batch (off-policy, as GSPO)
else: common['steps_per_generation'] = 16   # generate 32 completions (4 questions) at a time: 512 at once (with up to 5 photos each) ran out of the 100 GB host RAM; still one optimizer step per 512 completions, on-policy
cfg = GRPOConfig(**common, **algo)
import vllm   # 40 GB A100s: TRL leaves max_model_len unset when max_prompt_length is None, so vLLM profiles the full 128k context
_init = vllm.LLM.__init__   # and runs out of memory; cap it (longest prompt: 5 photos + text, plus 512 completion tokens) and allow 5 photos
def _llm_init(self, *ar, **kw):
    kw["max_model_len"] = kw.get("max_model_len") or 6144; kw.setdefault("limit_mm_per_prompt", {"image": 5, "video": 0})
    return _init(self, *ar, **kw)
vllm.LLM.__init__ = _llm_init
peft = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
                  target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
class XLSampler(torch.utils.data.Sampler):
    # groups of 8 = one question x four languages x 2 samples; questions shuffled; same batching/repeats as TRL RepeatSampler
    def __init__(self, nq, qbatch, repeat, seed):
        self.nq, self.qb, self.rep = nq, qbatch, repeat; self.g = torch.Generator(); self.g.manual_seed(seed)
    def __iter__(self):
        idx = torch.randperm(self.nq, generator=self.g).tolist()
        for c in [idx[i:i + self.qb] for i in range(0, self.nq, self.qb)]:
            if len(c) < self.qb: continue
            for _ in range(self.rep):
                for q in c:
                    for k in range(4): yield 4 * q + k; yield 4 * q + k
    def __len__(self): return (self.nq // self.qb) * self.qb * 8 * self.rep
class XLTrainer(GRPOTrainer):
    def _get_train_sampler(self, dataset=None):
        if not a.xlgroup: return super()._get_train_sampler(dataset)
        return XLSampler(len(self.train_dataset) // 4, self.args.generation_batch_size // 8,
                         self.num_iterations * self.args.steps_per_generation, self.args.seed)
if a.algo == 'xlgrpo':
    assert cfg.num_generations == 8 and cfg.generation_batch_size % 8 == 0
    tr = XLTrainer(model=BASE, reward_funcs=[r_xl], args=cfg, train_dataset=ds, peft_config=peft)
else:
    rf = {'r1': [r_acc, r_fmt], 'eapo': [r_ev, r_claim]}.get(a.algo, [r_acc])
    tr = GRPOTrainer(model=BASE, reward_funcs=rf, args=cfg, train_dataset=ds, peft_config=peft)
TR = tr
ck = [d for d in os.listdir(OUT) if d.startswith('checkpoint-')] if os.path.isdir(OUT) and not a.n else []
tr.train(resume_from_checkpoint=bool(ck))
json.dump(tr.state.log_history, open(OUT + '/log_history.json', 'w'), indent=1)
m = tr.model.merge_and_unload()
m.save_pretrained(OUT + '/merged', safe_serialization=True); tr.processing_class.save_pretrained(OUT + '/merged')
print('SAVED', OUT + '/merged', 'algo', a.algo, flush=True)
