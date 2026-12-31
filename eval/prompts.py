"""AyurVQA v2 zero-shot prompt. One fixed prompt for every model; images interleaved with their labels.
build_messages(item, cond) -> OpenAI-style chat messages (works with vLLM / HF chat templates).
cond: 'photo' (the item as released) or 'named' (the plant named in text, no image; only items that have item['named'])."""
import re
# same instruction as v1 (hi/bn/as already in the native-check list)
INSTR = {'en': 'Answer the multiple-choice question about Ayurveda. Reply with the letter of the single correct option only.',
         'hi': 'आयुर्वेद से जुड़े बहुविकल्पीय प्रश्न का उत्तर दीजिए। केवल सही विकल्प का अक्षर (letter) लिखिए।',
         'bn': 'আয়ুর্বেদ সম্পর্কিত বহুনির্বাচনী প্রশ্নের উত্তর দিন। শুধু সঠিক বিকল্পের অক্ষরটি (letter) লিখুন।',
         'as': 'আয়ুৰ্বেদ সম্পৰ্কীয় বহুবিকল্পীয় প্ৰশ্নৰ উত্তৰ দিয়ক। কেৱল শুদ্ধ বিকল্পটোৰ আখৰ (letter) লিখক।'}
IMG = {'en': 'Image {}', 'hi': 'चित्र {}', 'bn': 'ছবি {}', 'as': 'ছবি {}'}
BN = str.maketrans('0123456789', '০১২৩৪৫৬৭৮৯')
def img_label(i, lg): s = IMG[lg].format(i); return s.translate(BN) if lg in ('bn', 'as') else s
ANS = {'en': 'Answer:', 'hi': 'उत्तर:', 'bn': 'উত্তর:', 'as': 'উত্তৰ:'}

def build_messages(item, cond='photo', image_path=lambda i: i):
    lg = item['lang']
    src = item['named'] if cond == 'named' else item
    opts = '\n'.join(f'{k}. {v}' for k, v in src['options'].items())
    content = [{'type': 'text', 'text': INSTR[lg]}]
    if cond == 'photo':
        for n, im in enumerate(item['images'], 1):
            content += [{'type': 'text', 'text': img_label(n, lg) + ':'}, {'type': 'image', 'image': image_path(im)}]
    content.append({'type': 'text', 'text': f"{src['question']}\n\n{opts}\n\n{ANS[lg]}"})
    return [{'role': 'user', 'content': content}]

def parse_answer(text, letters):
    """Option letter in a reply; None if absent (counted wrong). In order:
    1 'Answer: B' / 'उत्तर: B' / 'the answer is B'; 2 the reply starts with the letter; 3 a letter followed by '.' or ')' or in '(B)';
    4 any standalone letter, except the English article 'A' before a lowercase word. Markdown * and _ are ignored."""
    if text is None: return None
    t = re.sub(r'[*_`]', '', str(text)).strip(); L = ''.join(letters)
    if not t: return None
    m = re.search(rf'(?:answer|option|उत्तर|উত্তর|উত্তৰ)\s*(?:is|:)?\s*\(?([{L}])\)?(?![A-Za-z])', t, re.I)
    if m: return m.group(1).upper()
    m = re.match(rf'\(?([{L}])(?![A-Za-z])', t)
    if m and not (m.group(1) == 'A' and re.match(r'A\s+(?!is\b|would\b|seems\b|looks\b)[a-z]', t)): return m.group(1)
    m = re.search(rf'(?<![A-Za-z])\(([{L}])\)|(?<![A-Za-z])([{L}])[.)](?![A-Za-z])', t)
    if m: return m.group(1) or m.group(2)
    for m in re.finditer(rf'(?<![A-Za-z])([{L}])(?![A-Za-z])', t):
        if m.group(1) == 'A' and re.match(r'\s+(?!is\b|would\b|seems\b|looks\b)[a-z]', t[m.end():]): continue
        return m.group(1)
    return None

MARK = '<<IMG>>'
def build_text(item, cond='photo'):
    """The prompt as one text, with MARK where each photo goes (right after its label). Returns (text, image_ids).
    Identical for every model; run.py swaps MARK for the model's own image placeholder."""
    lg = item['lang']; src = item['named'] if cond == 'named' else item
    opts = '\n'.join(f'{k}. {v}' for k, v in src['options'].items())
    imgs = item['images'] if cond == 'photo' else []
    head = ''.join(f'{img_label(n, lg)}:\n{MARK}\n' for n in range(1, len(imgs) + 1))
    return f"{INSTR[lg]}\n{head}{src['question']}\n\n{opts}\n\n{ANS[lg]}", imgs

IMGRE = re.compile(r'^(Image|चित्र|ছবি) [0-9০-৯]+$')
def movable(item):
    fx = set(item.get('fixed_last') or []); return [l for l in item['options'] if l not in fx]
def rotate(item, r):
    """Cyclic shift r of the movable options (None of these / Not sure stay last). Photo options: the option labels stay and the
    photos move (a reference photo before the option photos stays first). The answer follows its option key."""
    mov = movable(item); n = len(mov); r %= max(n, 1)
    if r == 0: return item
    ok0 = item['option_keys']; K = [ok0[l] for l in mov]; Kr = K[r:] + K[:r]; inv = {ok0[l]: l for l in item['options']}
    y = dict(item); ok = dict(ok0); op = dict(item['options'])
    photo = all(IMGRE.match(item['options'][l]) for l in mov)
    for l, k in zip(mov, Kr): ok[l] = k
    if photo:
        off = len(item['images']) - n; img = {K[i]: item['images'][off + i] for i in range(n)}
        y['images'] = item['images'][:off] + [img[k] for k in Kr]
    else:
        for l in mov: op[l] = item['options'][inv[ok[l]]]
    if item.get('named'):
        no = dict(item['named']['options'])
        for l in mov: no[l] = item['named']['options'][inv[ok[l]]]
        y['named'] = {**item['named'], 'options': no}
    y['options'] = op; y['option_keys'] = ok
    y['answer'] = next(l for l in item['options'] if ok[l] == ok0[item['answer']])
    return y
