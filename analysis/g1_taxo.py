import json, random, statistics as st, collections as C
S = json.load(open("split/split_v2.json")); T = set(S["test_plants"])
D = "./kb/tables/"
PL = {p["id"]: p for p in map(json.loads, open(D + "plants.jsonl"))}
A = C.defaultdict(lambda: C.defaultdict(set))   # attribute -> plant -> set of values
for r in map(json.loads, open(D + "plant_property.jsonl")):
    if not r["conflict"]:
        A[r["property"]][r["plant"]].add(r["value"])
for r in map(json.loads, open(D + "plant_condition.jsonl")):
    A["treats"][r["plant"]].add(r["condition"])
print("plants with each attribute:", {k: len(v) for k, v in A.items()})
X = [json.loads(l) for l in open("items_v2.jsonl")]
used = {f.split(".")[0] for x in X for f in x.get("facts", [])} & set(PL)
tr = used - T
te = T & set(PL)
g = lambda p: PL[p].get("genus")
f = lambda p: PL[p].get("family")
J = lambda a, b: len(a & b) / len(a | b)
random.seed(0)
print("attribute  level   n_test  relatives  random  rel_gt_rand")
for at, M in A.items():
    trp = [p for p in tr if M.get(p)]
    levels = (("genus", lambda p, q: g(q) == g(p)),
              ("family", lambda p, q: f(q) == f(p) and g(q) != g(p)))
    for lvl, rel in levels:
        sr, sx, win = [], [], 0
        for p in te:
            if not M.get(p):
                continue
            R = [q for q in trp if rel(p, q)]
            if not R:
                continue
            a = st.mean(J(M[p], M[q]) for q in R)
            b = st.mean(J(M[p], M[q]) for q in random.sample(trp, min(200, len(trp))))
            sr.append(a); sx.append(b); win += a > b
        if sr:
            print(f"{at:10s} {lvl:7s} {len(sr):6d} {st.mean(sr):10.3f} {st.mean(sx):7.3f} {win/len(sr):10.0%}")
