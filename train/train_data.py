"""Training data for the post-training baselines. Gold training items only (Vaidya-pending items excluded), photo condition,
released option order. Photos resized once as at evaluation (longest side 1024 for one photo, 640 for several) and saved as JPEG.
Writes ../train/gold.jsonl: id, lang, tpl, area, text (eval prompt text with MARK per photo), cot_text (chain-of-thought body),
images (resized files), letters, answer, rejected (DPO: the base model's zero-shot answer if wrong, else a fixed wrong content option)."""
import json, os, sys, hashlib, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageOps
from prompts import build_text, parse_answer, INSTR, ANS
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = './kb/'
O = D + '/train'; os.makedirs(O + '/img', exist_ok=True)
SG = json.load(open(D + '/split/split_v1.json'))['split']
rows = [l.rstrip('\n').split('\t') for l in open(K + 'photo_credits.tsv')]; h = rows[0]
path = {r[h.index('image_id')]: K + r[h.index('file')] for r in rows[1:]}
zs = {}
for l in open(D + '/eval/out/qwen25vl-3b.jsonl'):
    o = json.loads(l)
    if o['key'].endswith('|photo|0'): zs[o['key'].split('|')[0]] = o
def thumb(i, side):
    f = f'{O}/img/{i}_{side}.jpg'
    if not os.path.exists(f):
        im = ImageOps.exif_transpose(Image.open(path[i])).convert('RGB'); im.thumbnail((side, side)); im.save(f, quality=95)
    return f
n = 0; nrej = 0
with open(O + '/gold.jsonl', 'w') as f:
    for l in open(D + '/items_v2.jsonl'):
        x = json.loads(l)
        if SG[x['group']] != 'train' or x['status'] != 'gold': continue
        text, imgs = build_text(x, 'photo'); side = 1024 if len(imgs) == 1 else 640
        body = text[len(INSTR[x['lang']]) + 1:]; body = body[: body.rfind(ANS[x['lang']])].rstrip()
        L = list(x['options']); k = x['option_keys']
        o = zs.get(x['id']); p = parse_answer(o['out'], L) if o else None
        content = [c for c in L if k[c] not in ('NONE', 'NOT_SURE') and c != x['answer']]
        if p and p != x['answer']: rej = p; nrej += 1
        else: rej = random.Random(x['id']).choice(content or [c for c in L if c != x['answer']])
        f.write(json.dumps(dict(id=x['id'], lang=x['lang'], tpl=x['tpl'], area=x['area'], text=text, cot_body=body,
                                images=[thumb(i, side) for i in imgs], letters=L, answer=x['answer'], rejected=rej), ensure_ascii=False) + '\n')
        n += 1
print('items', n, 'rejected = zero-shot wrong answer:', nrej)
