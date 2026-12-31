"""Accuracy of each output file split by how far the question's plant is from the training plants:
  plant_in_train (should be empty: leakage check) | genus_seen | family_seen (genus unseen) | family_unseen.
Usage: python3 breakdown.py out/A.jsonl out/B.jsonl ...  (direction-subset or test files; answer = last 'Answer: X', else the
parsed reply, else the highest first-token option letter)"""
import json, re, sys, math, collections as C
D = "./"; K = "./kb/tables/"
sys.path.insert(0, D + "eval"); from prompts import parse_answer
PL = {p["id"]: p for p in map(json.loads, open(K + "plants.jsonl"))}
SG = json.load(open(D + "split/split_v1.json"))["split"]
PID = re.compile(r"(?<![A-Za-z])(P\d+)(?![0-9])")
X = {}; Ptr = set()
for l in open(D + "items_v2.jsonl"):
    x = json.loads(l); X[x["id"]] = x
    if SG.get(x["group"]) == "train":
        Ptr.update(PID.findall(x["id"])); Ptr.update(f.split(".")[0] for f in x.get("facts", []) if PID.fullmatch(f.split(".")[0]))
Gtr = {PL[p]["genus"] for p in Ptr if p in PL}; Ftr = {PL[p]["family"] for p in Ptr if p in PL}
def group(x):
    m = PID.findall(x["id"])
    if not m or m[0] not in PL: return "no_plant_id"
    p = m[0]
    if p in Ptr: return "plant_in_train"
    if PL[p]["genus"] in Gtr: return "genus_seen"
    if PL[p]["family"] in Ftr: return "family_seen"
    return "family_unseen"
ANS = re.compile(r"answer\s*(?:is|:)\s*\**\(?([A-H])\)?(?![A-Za-z])", re.I)
def pred(o, L):
    m = [g.upper() for g in ANS.findall(o.get("out") or "") if g.upper() in L]
    if m: return m[-1]
    p = parse_answer(o.get("out"), L)
    if p: return p
    lp = {k: v for k, v in (o.get("lp1") or {}).items() if k in L}
    return max(lp, key=lp.get) if lp else None
ORDER = ["genus_seen", "family_seen", "family_unseen", "plant_in_train", "no_plant_id", "ALL"]
print(f"{'file':42s} " + " ".join(f"{g:>20s}" for g in ORDER))
for fn in sys.argv[1:]:
    R = C.defaultdict(C.Counter)
    for l in open(fn):
        o = json.loads(l); iid = o["key"].split("|")[0]; x = X.get(iid)
        if not x or x["status"] != "gold" or SG.get(x["group"]) != "test": continue
        ok = pred(o, list(x["options"])) == x["answer"]
        for g in (group(x), "ALL"): R[g]["n"] += 1; R[g]["k"] += ok
    cell = lambda r: f"{100*r['k']/r['n']:5.1f}±{196*math.sqrt(r['k']/r['n']*(1-r['k']/r['n'])/r['n']):4.1f} n={r['n']:<5d}" if r["n"] else " " * 20
    print(f"{fn.split('/')[-1][:42]:42s} " + " ".join(f"{cell(R[g]):>20s}" for g in ORDER))
