"""Supervised fine-tuning and DPO baselines on the zero-shot prompt (the evaluation prompt, rendered exactly as at test time).
The reply to that prompt is the option letter, so both losses act on the letter at the answer position:
  sft  cross-entropy of the gold letter                                       (completion-only fine-tuning)
  dpo  -log sigmoid(beta * [(log pi(c) - log pi(r)) - (log ref(c) - log ref(r))]), c = gold letter, r = 'rejected' letter,
       reference = the base model (adapter disabled); Rafailov et al. 2023
Usage: python sft_dpo.py --mode sft|dpo --peft lora|dora|full --name NAME [--n N_SMOKE]
Settings fixed in advance (no development set): 1 epoch, batch 32, cosine schedule, 3% warm-up, final checkpoint.
LoRA/DoRA: rank 16, alpha 32, dropout 0.05, language-model linear layers; vision encoder frozen in every setting.
Output: ckpt/NAME/merged (full model + processor), evaluated with run.py / tt_baselines.py as TAG qwen25vl-3b@NAME."""
import json, os, sys, argparse, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, Trainer, TrainingArguments
from render import Renderer
from prompts import MARK
ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True); ap.add_argument('--peft', default='lora'); ap.add_argument('--name', required=True)
ap.add_argument('--n', type=int, default=0); ap.add_argument('--lr', type=float, default=None); ap.add_argument('--beta', type=float, default=0.1)
ap.add_argument('--data', default='gold'); ap.add_argument('--init', default='')
ap.add_argument('--base', default='qwen25vl-3b'); ap.add_argument('--lam', type=float, default=0.3); ap.add_argument('--meta', default='eapo_meta')
a = ap.parse_args()
# kin (relative-informed SFT): target q = (1-lam) * onehot(gold) + lam * e(x), e(x) = relatives' leave-one-out evidence over
# the option letters (train/eapo_meta.jsonl); loss = cross-entropy H(q, p) (log score, proper); rows without e(x): q = gold.
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{D}/ckpt/{a.name}'
R = Renderer(a.base); proc = AutoProcessor.from_pretrained(R.hf); tok = R.tok
rows = [json.loads(l) for l in open(D + f'/train/{a.data}.jsonl')]
random.Random(0).shuffle(rows)
if a.n: rows = rows[:a.n]
EV = {}
if a.mode == 'kin':
    for l in open(D + f'/train/{a.meta}.jsonl'):
        m = json.loads(l)
        if m['e']: EV[m['id']] = m['e']
    if a.n: rows = [r for r in rows if r['id'] in EV][:a.n // 2] + [r for r in rows if r['id'] not in EV][:a.n - a.n // 2]
    print('kin: rows with evidence', sum(r['id'] in EV for r in rows), 'of', len(rows), 'lambda', a.lam, flush=True)
LID = {k: tok.convert_tokens_to_ids(k) for k in 'ABCDEFGH'}
LID_IDX = {v: i for i, v in enumerate(LID[k] for k in 'ABCDEFGH')}
def target(r):   # relatives' evidence over the 8 letters; all zeros when the row has none (target = gold)
    q = torch.zeros(8)
    for k, v in (EV.get(r['id']) or {}).items(): q['ABCDEFGH'.index(k)] = v
    return q / q.sum() if q.sum() > 0 else q
def lam_now(st):   # smooth introduction: lambda ramps linearly from 0 to --lam over the first half of training
    return a.lam * min(1.0, st.global_step / max(1, 0.5 * st.max_steps))
assert all(isinstance(v, int) and v != tok.unk_token_id for v in LID.values()), LID
def render(text):
    s = tok.apply_chat_template([{'role': 'user', 'content': text}], chat_template=R.tpl, tokenize=False, add_generation_prompt=True)
    if R.strip_bos and s.startswith(tok.bos_token): s = s[len(tok.bos_token):]
    return s.replace(MARK, R.ph)
class DS(torch.utils.data.Dataset):
    def __len__(self): return len(rows)
    def __getitem__(self, i): return rows[i]
def collate(b):
    r = b[0]
    enc = proc(text=[render(r['text'])], images=[Image.open(p).convert('RGB') for p in r['images']] or None, return_tensors='pt')
    enc['gold'] = torch.tensor([LID[r['answer']]]); enc['rej'] = torch.tensor([LID[r['rejected']]]); enc['q'] = target(r)[None]
    return dict(enc)
model = AutoModelForImageTextToText.from_pretrained(f'{D}/ckpt/{a.init}/merged' if a.init else R.hf, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
for n_, p in model.named_parameters():
    if 'visual' in n_: p.requires_grad = False
if a.peft in ('lora', 'dora'):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, use_dora=a.peft == 'dora', task_type='CAUSAL_LM',
                     target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
    model = get_peft_model(model, cfg); model.print_trainable_parameters()
else:
    assert a.mode == 'sft', 'DPO needs the frozen reference: use LoRA/DoRA'
model.enable_input_require_grads()
def last_logp(m, inp):
    x = {k: v for k, v in inp.items() if k not in ('gold', 'rej', 'q')}
    o = m(**x, logits_to_keep=1, use_cache=False)
    return F.log_softmax(o.logits[:, -1].float(), -1)
class T(Trainer):
    def compute_loss(self, model, inp, return_outputs=False, num_items_in_batch=None):
        lp = last_logp(model, inp); g, r = inp['gold'], inp['rej']
        if a.mode == 'sft':
            loss = -lp.gather(1, g[:, None]).mean()
        elif a.mode == 'kin':
            ids = torch.tensor([LID[k] for k in 'ABCDEFGH'], device=lp.device)
            e = inp['q'].to(lp.device); has = (e.sum(1, keepdim=True) > 0).float(); l_ = lam_now(self.state) * has
            onehot = torch.zeros_like(e)
            onehot[torch.arange(len(g)), torch.tensor([LID_IDX[int(t)] for t in g])] = 1.0
            q = (1 - l_) * onehot + l_ * e
            loss = -(q * lp[:, ids]).sum(1).mean()
        else:
            with torch.no_grad(), model.disable_adapter(): lr_ = last_logp(model, inp)
            d = (lp.gather(1, g[:, None]) - lp.gather(1, r[:, None])) - (lr_.gather(1, g[:, None]) - lr_.gather(1, r[:, None]))
            loss = -F.logsigmoid(a.beta * d).mean()
        return loss
lr = a.lr or {('sft', 'lora'): 1e-4, ('kin', 'lora'): 1e-4, ('sft', 'dora'): 1e-4, ('sft', 'full'): 1e-5, ('dpo', 'lora'): 5e-5, ('dpo', 'dora'): 5e-5}[(a.mode, a.peft)]
args = TrainingArguments(output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=32, num_train_epochs=1,
                         learning_rate=lr, lr_scheduler_type='cosine', warmup_ratio=0.03, bf16=True, logging_steps=5,
                         save_strategy='steps', save_steps=200, save_total_limit=1, report_to=[], remove_unused_columns=False,
                         gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                         dataloader_num_workers=4, seed=0, max_steps=4 if a.n else -1)
tr = T(model=model, args=args, train_dataset=DS(), data_collator=collate)
ck = [d for d in os.listdir(OUT) if d.startswith('checkpoint-')] if os.path.isdir(OUT) and not a.n else []
tr.train(resume_from_checkpoint=bool(ck))
json.dump(tr.state.log_history, open(OUT + '/log_history.json', 'w'), indent=1)
m = model.merge_and_unload() if a.peft in ('lora', 'dora') else model
m.save_pretrained(OUT + '/merged', safe_serialization=True); proc.save_pretrained(OUT + '/merged'); tok.save_pretrained(OUT + '/merged')
print('SAVED', OUT + '/merged', 'lr', lr, 'items', len(rows), flush=True)
