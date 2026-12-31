"""Relational evidence per question, from TRAINING plants only, leave-one-out (a plant's own facts never used for itself).
P(plant p has value v of attribute a) = hierarchical shrinkage over p's training relatives: genus <- family <- global (a_g, a_f
as fit by lpi_prior.py). Each benchmark question type maps these per-plant probabilities to a distribution over its options.
Outputs:
  train/evidence.jsonl   e(x) over option letters for gold training items (SFT soft targets / RL reward)
  printed: test-set accuracy of answering from relatives' evidence alone, per type, vs chance and the zero-shot model."""
import json, re, math, collections as C
K = "./kb/tables/"; D = "./"
SP = json.load(open(D + "split/split_v2.json")); TEST = set(SP["test_plants"])
SG = json.load(open(D + "split/split_v1.json"))["split"]
PL = {p["id"]: p for p in map(json.loads, open(K + "plants.jsonl"))}
import os, random
SUF = "_shuf" if os.environ.get("SHUF") else ""
if SUF:   # control: (genus, family) labels permuted across plants (seed 0), so "relatives" are random plants
    ids = sorted(PL); tax = [(PL[i].get("genus"), PL[i].get("family")) for i in ids]; random.Random(0).shuffle(tax)
    for i, (g, f) in zip(ids, tax): PL[i] = dict(PL[i], genus=g, family=f)
F = C.defaultdict(lambda: C.defaultdict(set))                   # plant -> attribute -> values
for r in map(json.loads, open(K + "plant_property.jsonl")):
    if r["part_scope"] == "plant_level" or r["part"] is None: F[r["plant"]][r["property"]].add(r["value"])
for r in map(json.loads, open(K + "plant_condition.jsonl")): F[r["plant"]]["treats"].add(r["condition"])
TRAIN = [p for p in PL if p not in TEST]
A_F, A_G = 8.0, 1.0
# counts of (attribute, value) among training plants that have the attribute, by genus / family / global
cnt = {lvl: C.defaultdict(C.Counter) for lvl in ("genus", "family")}; tot = {lvl: C.defaultdict(C.Counter) for lvl in ("genus", "family")}
gcnt = C.Counter(); gtot = C.Counter()
for p in TRAIN:
    for a, vs in F[p].items():
        gtot[a] += 1
        for v in vs: gcnt[(a, v)] += 1
        for lvl in ("genus", "family"):
            k = PL[p].get(lvl)
            if not k: continue
            tot[lvl][k][a] += 1
            for v in vs: cnt[lvl][k][(a, v)] += 1
def prob(p, a, v):
    """P(p has value v of attribute a) from relatives, p's own facts removed (if p is a training plant)."""
    own = p in F and a in F[p] and p not in TEST
    hv = v in F[p][a] if own else False
    base = (gcnt[(a, v)] - hv + 0.5) / (gtot[a] - own + 1)
    def lvl(L, prior):
        k = PL.get(p, {}).get(L)
        if not k: return prior, 0
        n = tot[L][k][a] - own; c = cnt[L][k][(a, v)] - hv
        return (c + (A_F if L == "family" else A_G) * prior) / (n + (A_F if L == "family" else A_G)), n
    pf, _ = lvl("family", base); pg, ng = lvl("genus", pf)
    return pg, ng
RASA = {"madhura": "madhura", "amla": "amla", "lavaṇa": "lavana", "lavana": "lavana", "kaṭu": "katu", "katu": "katu", "tikta": "tikta",
        "kaṣāya": "kashaya", "kashaya": "kashaya"}
VIR = {"uṣṇa": "ushna", "ushna": "ushna", "śīta": "sheeta", "sheeta": "sheeta", "shita": "sheeta"}
DOS = {"vāta": "dosha.vata", "pitta": "dosha.pitta", "kapha": "dosha.kapha"}
def find(q, M):
    ql = q.lower()
    for k, v in M.items():
        if re.search(r"(?<![a-zāīūṛṭḍṇśṣ])" + re.escape(k) + r"(?![a-zāīūṛṭḍṇśṣ])", ql): return v
    return None
X = [json.loads(l) for l in open(D + "items_v2.jsonl")]
EN = {x["id"].rsplit("-", 1)[0]: x for x in X if x["lang"] == "en"}
PID = re.compile(r"(?<![A-Za-z])(P\d+)(?![0-9])")
def main_plant(x):
    m = PID.findall(x["id"]); return m[0] if m else None
def evidence(x):
    t = x["tpl"]; ok = x["option_keys"]; en = EN.get(x["id"].rsplit("-", 1)[0], x); q = en["question"]; L = list(x["options"])
    e = {}; cov = 0
    plants_opt = {k: v for k, v in ok.items() if v in PL}
    if t == "rasa":
        p = main_plant(x); v = find(q, RASA)
        if not p or not v: return None
        pr, cov = prob(p, "rasa", v); e = {k: (pr if ok[k] == "yes" else 1 - pr if ok[k] == "no" else 0) for k in L}
    elif t == "guna":
        p = main_plant(x)
        if not p: return None
        for k in L:
            if ok[k] in ("NOT_SURE", "NONE"): e[k] = 0.0
            else: e[k], c = prob(p, "guna", ok[k]); cov = max(cov, c)
    elif t == "discrim":
        p = main_plant(x); v = find(q, RASA)
        if not p or not v: return None
        r, cov = prob(p, "rasa", v); vp, _ = prob(p, "vipaka", v)
        m = {"both": r * vp, "rasa": r * (1 - vp), "vipaka": (1 - r) * vp}; e = {k: m.get(ok[k], 0.0) for k in L}
    elif t in ("rasa2img", "virya2img", "vipaka2img", "dosha2img"):
        if t == "dosha2img":
            a = find(q, DOS); v = "increases" if re.search(r"increase|aggravat", q, re.I) else "reduces"
        else:
            a = {"rasa2img": "rasa", "virya2img": "virya", "vipaka2img": "vipaka"}[t]; v = find(q, RASA if a != "virya" else VIR)
        if not a or not v: return None
        none = 1.0
        for k in L:
            if k in plants_opt: pr, c = prob(plants_opt[k], a, v); e[k] = pr; none *= 1 - pr; cov = max(cov, c)
            else: e[k] = 0.0
        for k in L:
            if ok[k] == "NONE": e[k] = none
    elif t == "contrast":
        ps = {k: prob(p, "virya", "ushna")[0] for k, p in plants_opt.items()}
        for k in L:
            if k not in ps: e[k] = 0.0; continue
            o = [ps[j] for j in ps if j != k]
            e[k] = ps[k] * math.prod(1 - z for z in o) + (1 - ps[k]) * math.prod(o)
        cov = max(prob(p, "virya", "ushna")[1] for p in plants_opt.values())
    elif t == "same_virya":
        ref = main_plant(x)
        if not ref: return None
        ru = prob(ref, "virya", "ushna")[0]; none = 1.0
        for k in L:
            if k in plants_opt:
                pu, c = prob(plants_opt[k], "virya", "ushna"); e[k] = ru * pu + (1 - ru) * (1 - pu); none *= 1 - e[k]; cov = max(cov, c)
            else: e[k] = 0.0
        for k in L:
            if ok[k] == "NONE": e[k] = none
    elif t in ("p2c", "same_disease"):
        ps = sorted({f.split(".")[0] for f in x["facts"] if f.split(".")[0] in PL}) or [main_plant(x)]
        if not ps or ps[0] is None: return None
        for k in L:
            if ok[k] in ("NOT_SURE", "NONE"): e[k] = 0.0; continue
            pr = 1.0
            for p in ps: z, c = prob(p, "treats", ok[k]); pr *= z; cov = max(cov, c)
            e[k] = pr
    else:
        return None
    s = sum(e.values())
    if s <= 0: return None
    return {k: v / s for k, v in e.items()}, cov
zs = {}
for l in open(D + "eval/out/qwen25vl-3b.jsonl"):
    o = json.loads(l)
    if o["key"].endswith("|photo|0"): zs[o["key"].split("|")[0]] = o["out"]
import sys; sys.path.insert(0, D + "eval"); from prompts import parse_answer
R = C.defaultdict(lambda: C.Counter()); n_tr = 0
ft = open(D + f"train/evidence_test{SUF}.jsonl", "w")
with open(D + f"train/evidence{SUF}.jsonl", "w") as f:
    for x in X:
        s = SG[x["group"]]
        if x["status"] != "gold" or s not in ("train", "test"): continue
        r = evidence(x)
        if r is None: continue
        e, cov = r
        if s == "train": f.write(json.dumps({"id": x["id"], "e": {k: round(v, 5) for k, v in e.items()}, "genus_rel": cov}) + "\n"); n_tr += 1; continue
        ft.write(json.dumps({"id": x["id"], "e": {k: round(v, 5) for k, v in e.items()}, "genus_rel": cov}) + "\n")
        t = x["tpl"]; pred = max(e, key=e.get); g = "genus" if cov > 0 else "nogenus"
        for key in (t, "ALL", "ALL_" + g, t + "_" + g):
            R[key]["n"] += 1; R[key]["ev"] += pred == x["answer"]; R[key]["ch"] += x["chance"]
            R[key]["zs"] += parse_answer(zs.get(x["id"]), list(x["options"])) == x["answer"]
print("training items with evidence:", n_tr)
print(f"{'type':22s} {'n':>5s} {'relatives':>9s} {'zero-shot':>9s} {'chance':>7s}")
for k in sorted(R, key=lambda k: (not k.startswith("ALL"), k)):
    r = R[k]; n = r["n"]
    print(f"{k:22s} {n:5d} {100*r['ev']/n:9.1f} {100*r['zs']/n:9.1f} {100*r['ch']/n:7.1f}")
