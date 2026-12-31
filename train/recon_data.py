"""Knowledge-reconstruction training data (Method E, real model). Training plants only; tier-A (gold) and tier-B (recorded, not gold-verified) KB facts that no
training question uses. Each fact becomes a true claim in the benchmark's claim-verification format (True / False / Not sure, English);
each true claim is paired with one false claim about the same plant:
  vīrya, vipāka: another value (single-valued); doṣa: the opposite direction; rasa, guṇa: a value not recorded for the plant;
  conditions treated: a condition not recorded for the plant (capped at 2,000 true + 2,000 false).
False claims for rasa, guṇa and conditions assume the KB lists every value (the benchmark's own convention for "No" answers).
Writes ../train/recon.jsonl (gold.jsonl format) and three equal slices recon_1..3.jsonl for the alternating loop."""
import json, os, sys, re, random, hashlib, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageOps
from prompts import build_text, INSTR, ANS
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = './kb/'
O = D + '/train'; SG = json.load(open(D + '/split/split_v1.json'))['split']
rows = [l.rstrip('\n').split('\t') for l in open(K + 'photo_credits.tsv')]; h = rows[0]
path = {r[h.index('image_id')]: K + r[h.index('file')] for r in rows[1:]}
def thumb(i, side=1024):   # same resizing as train_data.py
    f = f'{O}/img/{i}_{side}.jpg'
    if not os.path.exists(f):
        im = ImageOps.exif_transpose(Image.open(path[i])).convert('RGB'); im.thumbnail((side, side)); im.save(f, quality=95)
    return f
PID = re.compile(r'(?<![A-Za-z])(P\d+)(?![0-9])')
used, Ptr, imgs = set(), set(), C.defaultdict(set)
for l in open(D + '/items_v2.jsonl'):
    x = json.loads(l)
    if SG.get(x['group']) != 'train': continue
    used.update(f.split('@')[0] for f in x.get('facts', []))
    ps = PID.findall(x['id']); Ptr.update(ps)
    if len(ps) == 1 and len(x['images']) == 1 and x['images'][0].startswith(ps[0] + '-'): imgs[ps[0]].add(x['images'][0])
NAME = dict(amla='Amla', kashaya='Kaṣāya', katu='Kaṭu', lavana='Lavaṇa', madhura='Madhura', tikta='Tikta', sheeta='Śīta', ushna='Uṣṇa',
            laghu='Laghu', ruksha='Rūkṣa', guru='Guru', snigdha='Snigdha', tikshna='Tīkṣṇa', sara='Sara', picchila='Picchila',
            vishada='Viśada', mridu='Mṛdu', sukshma='Sūkṣma', khara='Khara', shlakshna='Ślakṣṇa', sthira='Sthira', sthula='Sthūla')
COND = {c['id']: c['name_en'] for c in map(json.loads, open(K + 'tables/conditions.jsonl'))}
val = C.defaultdict(lambda: C.defaultdict(set)); facts = []
for r in map(json.loads, open(K + 'tables/plant_property.jsonl')):
    if r['plant'] in Ptr and (r['part_scope'] == 'plant_level' or r['part'] is None):
        val[r['plant']][r['property']].add(r['value'])
        if r['tier'] in ('A', 'B') and r['fact_id'] not in used: facts.append((r['plant'], r['property'], r['value']))
tre = C.defaultdict(set); tfacts = []
for r in map(json.loads, open(K + 'tables/plant_condition.jsonl')):
    if r['plant'] in Ptr:
        tre[r['plant']].add(r['condition'])
        if r['tier'] in ('A', 'B') and r['fact_id'] not in used: tfacts.append((r['plant'], 'treats', r['condition']))
VOC = C.defaultdict(set)
for p in val:
    for a in val[p]: VOC[a] |= val[p][a]
rng = random.Random(0); rng.shuffle(tfacts); tfacts = tfacts[:2000]
def claim(a, v):
    if a == 'rasa': return f'{NAME.get(v, v.title())} is one of the rasas of the plant shown in the image.'
    if a == 'guna': return f'{NAME.get(v, v.title())} is one of the guṇas of the plant shown in the image.'
    if a == 'virya': return f'The vīrya of the plant shown in the image is {NAME.get(v, v.title())}.'
    if a == 'vipaka': return f'The vipāka of the plant shown in the image is {NAME.get(v, v.title())}.'
    if a.startswith('dosha.'): return f'The plant shown in the image {v} {a.split(".")[1]} doṣa.'
    if a == 'treats': return f'The plant shown in the image is used to treat {COND[v].lower()}.'
def false_value(p, a, v):
    if a == 'treats':
        c = [k for k in COND if k not in tre[p] and k in {x for s in tre.values() for x in s}]
    elif a.startswith('dosha.'):
        c = [{'reduces': 'increases', 'increases': 'reduces'}.get(v)]; c = [x for x in c if x and x not in val[p][a]]
    else: c = sorted(VOC[a] - val[p][a])
    return rng.choice(sorted(c)) if c else None
out, cnt = [], C.Counter()
for p, a, v in facts + tfacts:
    if a not in ('rasa', 'guna', 'virya', 'vipaka', 'treats') and not a.startswith('dosha.'): continue
    if not imgs[p] or (a not in ('treats',) and not a.startswith('dosha.') and v not in NAME): continue
    fv = false_value(p, a, v)
    if fv is None: continue
    for lab, vv in (('true', v), ('false', fv)):
        im = sorted(imgs[p])[int(hashlib.md5(f'{p}{a}{vv}'.encode()).hexdigest(), 16) % len(imgs[p])]
        x = dict(id=f'R-{p}-{a}-{vv}-{lab}-en', lang='en', question=claim(a, vv), options={'A': 'True', 'B': 'False', 'C': 'Not sure'},
                 images=[im], answer='A' if lab == 'true' else 'B')
        text, ims = build_text(x, 'photo'); body = text[len(INSTR['en']) + 1:]; body = body[: body.rfind(ANS['en'])].rstrip()
        out.append(dict(id=x['id'], lang='en', tpl='recon', area='R', text=text, cot_body=body, images=[thumb(i) for i in ims],
                        letters=['A', 'B', 'C'], answer=x['answer'], rejected='B' if lab == 'true' else 'A'))
        cnt[(a.split('.')[0], lab)] += 1
rng.shuffle(out)
with open(O + '/recon.jsonl', 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
k = len(out) // 3
for i in range(3):
    with open(O + f'/recon_{i + 1}.jsonl', 'w') as f:
        for r in out[i * k:(i + 1) * k]: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('training plants', len(Ptr), 'with photos', sum(1 for p in Ptr if imgs[p]), '| rows', len(out), 'slices of', k)
print(sorted(cnt.items()))
for r in out[:6]: print(r['answer'], r['cot_body'].split('\n')[2] if r['cot_body'].count('\n') >= 2 else r['cot_body'][:160])
