"""Per gold training row: relatives' evidence e(x) (leave-one-out, from evidence.jsonl) and the question plant's own
rasa / virya / vipaka (training facts, for the claim check in the EAPO reward). Writes train/eapo_meta.jsonl."""
import json
src = open("./paperfig/evidence.py").read()
exec(src.split("zs = {}")[0])
E = {}
for l in open(D + f"train/evidence{SUF}.jsonl"):
    r = json.loads(l); E[r["id"]] = r["e"]
SINGLE = {"rasa", "guna", "discrim", "p2c"}
XI = {x["id"]: x for x in X}
n = ne = no = 0; vals = C.Counter()
with open(D + f"train/eapo_meta{SUF}.jsonl", "w") as f:
    for l in open(D + "train/gold.jsonl"):
        r = json.loads(l); x = XI[r["id"]]; own = {}
        assert SG[x["group"]] == "train"
        if x["tpl"] in SINGLE:
            p = main_plant(x)
            if p and p not in TEST:
                own = {a: sorted(F[p].get(a, [])) for a in ("rasa", "virya", "vipaka")}
                for a, v in own.items(): vals.update(f"{a}={z}" for z in v)
        e = E.get(r["id"])
        if e: assert r["answer"] in e and set(e) <= set("ABCDEFGH"), (r["id"], e)
        f.write(json.dumps({"id": r["id"], "e": e, "own": own}) + "\n")
        n += 1; ne += bool(e); no += bool(own)
print("rows", n, "with e", ne, "with own facts", no)
print("value vocabulary:", sorted(vals))
