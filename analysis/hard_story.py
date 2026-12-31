"""Test set split by plant difficulty x type difficulty (same rules as make_layers.py), per model. Verified items, photo, rotation 0."""
import sys, os, json, collections as C
sys.path.insert(0, os.getcwd())
src = open("make_layers.py").read(); src = src[:src.index("json.dump(dict(version")]; exec(src)
sys.argv = sys.argv[:1]; sys.path.insert(0, "eval"); import score
out = {}
for m in ["qwen25vl-3b", "medgemma-4b", "internvl3-1b", "qwen3vl-2b", "smolvlm2-2b"]:
    g = C.defaultdict(list); crit_g = C.defaultdict(list)
    for r in score.rec(m):
        if r["cond"] != "photo" or r["rot"] != 0 or r["x"]["status"] != "gold": continue
        gr = r["x"]["group"]
        if Sp[gr] != "test": continue
        ph_ = bool(A[gr] & hardp); th = G[gr][0]["tpl"] in HT
        g[(ph_, th)].append(r)
        for p in A[gr]:
            if p in crit:
                for k, v in crit[p].items(): crit_g[(k, v)].append(r)
    f = lambda rs: dict(n=len(rs), q=len({r["x"]["group"] for r in rs}), acc=round(100 * sum(r["ok"] for r in rs) / len(rs), 1),
                        above=round(100 * sum((r["ok"] - r["ch"]) / (1 - r["ch"]) for r in rs) / len(rs), 1))
    out[m] = {f"plant_{int(a)}_type_{int(b)}": f(v) for (a, b), v in sorted(g.items())}
    out[m]["criteria"] = {f"{k}_{int(v)}": f(rs) for (k, v), rs in sorted(crit_g.items())}
    print(m, json.dumps(out[m]))
json.dump(out, open("eval/results/hard_story.test.json", "w"), indent=1)
