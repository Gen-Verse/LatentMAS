"""Build small, fixed, offline JSONL files for the information-asymmetric (Database -> Agent 1, Question -> Agent 2) study.

Each item: {"id","dataset","question","database","gold":[accepted answers],"meta":{...}}
  reg_lookup / reg_2hop : synthetic entity registry (no parametric knowledge possible, exact-match, tunable size)
  squad                 : SQuAD v1.1 validation, short passages (real text, short context)
  hotpot                : HotpotQA distractor validation, 2 gold + 2 distractor paragraphs ("distractor-lite")
"""
import json, os, random, sys, argparse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

FIRST = ["Kareen", "Dorvan", "Melisu", "Torvik", "Ilsabet", "Quenby", "Harlow", "Nerissa", "Branwick", "Odalys", "Pervan", "Sunniva",
         "Talmor", "Ysolde", "Cassian", "Withrow", "Lorcan", "Fennimore", "Zelda", "Marrick", "Ottoline", "Rafferty", "Bexley", "Ansel"]
LAST = ["Voss", "Telmarsh", "Okonkwo-Reyes", "Dunmere", "Kallistrat", "Vexley", "Orlovsky", "Thessaly", "Brindle", "Quillon",
        "Marchetti", "Ashgrove", "Pellinor", "Strand", "Yarrow", "Zimmerli", "Hollis", "Ravensdale", "Tumbrel", "Wexcombe"]
DEPT = ["Logistics", "Cartography", "Metallurgy", "Archives", "Hydrology", "Optics", "Fermentation", "Acoustics"]
CITY = ["Tarnow", "Ghent", "Valdivia", "Oulu", "Kandy", "Brno", "Tromso", "Salta", "Lviv", "Cusco", "Aveiro", "Hobart"]
COLOR = ["teal", "amber", "crimson", "ivory", "violet", "olive", "indigo", "scarlet"]


def make_registry(rng, n):
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    names = sorted(names); rng.shuffle(names)
    recs = []
    for i, nm in enumerate(names):
        recs.append(dict(name=nm, dept=rng.choice(DEPT), city=rng.choice(CITY), color=rng.choice(COLOR),
                         badge=str(rng.randint(10000, 99999)), manager=None))
    for i, r in enumerate(recs):            # every record except the first 3 has a manager among the others
        r["manager"] = rng.choice([x["name"] for x in recs if x["name"] != r["name"]])
    return recs


def registry_text(recs):
    lines = ["EMPLOYEE REGISTRY (name | department | city | favourite colour | badge number | manager)"]
    for r in recs:
        lines.append(f"{r['name']} | {r['dept']} | {r['city']} | {r['color']} | {r['badge']} | {r['manager']}")
    return "\n".join(lines)


def build_registry(kind, count, n_records, seed):
    rng = random.Random(seed)
    items = []
    for i in range(count):
        recs = make_registry(rng, n_records)
        by = {r["name"]: r for r in recs}
        t = rng.choice(recs)
        if kind == "reg_lookup":
            attr = rng.choice([("badge", "badge number"), ("city", "city"), ("dept", "department"), ("color", "favourite colour")])
            q = f"What is the {attr[1]} of {t['name']}?"
            gold = [t[attr[0]]]
            meta = dict(hops=1, attr=attr[0], position=recs.index(t) / max(1, n_records - 1))
        else:  # 2hop: attribute of the manager
            attr = rng.choice([("city", "city"), ("dept", "department"), ("badge", "badge number")])
            q = f"In which {attr[1]} does the manager of {t['name']} appear? Give the {attr[1]} of that manager." if False else \
                f"What is the {attr[1]} of the manager of {t['name']}?"
            gold = [by[t["manager"]][attr[0]]]
            meta = dict(hops=2, attr=attr[0], position=recs.index(t) / max(1, n_records - 1))
        items.append(dict(id=f"{kind}-{i}", dataset=kind, question=q, database=registry_text(recs), gold=gold, meta=meta))
    return items


def build_eq_linear(count, seed, n_funcs=3):
    """hidden equations: Agent 1 sees a table of linear functions f(x)=a*x+b, Agent 2 only sees 'What is h(6)?' (numeric answer)"""
    rng = random.Random(seed)
    names = ["f", "g", "h", "p", "q", "r", "s"]
    items = []
    for i in range(count):
        fs = {}
        for nm in rng.sample(names, n_funcs):
            fs[nm] = (rng.randint(2, 5), rng.randint(1, 9))
        t = rng.choice(sorted(fs)); x = rng.randint(2, 5)
        a, b = fs[t]
        lines = ["FUNCTION TABLE"] + [f"{nm}(x) = {fs[nm][0]}*x + {fs[nm][1]}" for nm in sorted(fs)]
        items.append(dict(id=f"eq_linear-{i}", dataset="eq_linear", question=f"What is {t}({x})?", database="\n".join(lines),
                          gold=[str(a * x + b)], meta=dict(func=t, x=x, a=a, b=b)))
    return items


def build_eq_compose(count, seed, n_funcs=3):
    """two-step hidden equations: What is f(g(3))?  (needs two lookups + two arithmetic steps)"""
    rng = random.Random(seed)
    names = ["f", "g", "h", "p", "q"]
    items = []
    for i in range(count):
        fs = {nm: (rng.randint(2, 5), rng.randint(1, 9)) for nm in rng.sample(names, n_funcs)}
        outer, inner = rng.sample(sorted(fs), 2); x = rng.randint(2, 5)
        (a1, b1), (a2, b2) = fs[outer], fs[inner]
        lines = ["FUNCTION TABLE"] + [f"{nm}(x) = {fs[nm][0]}*x + {fs[nm][1]}" for nm in sorted(fs)]
        items.append(dict(id=f"eq_compose-{i}", dataset="eq_compose", question=f"What is {outer}({inner}({x}))?", database="\n".join(lines),
                          gold=[str(a1 * (a2 * x + b2) + b1)], meta=dict(outer=outer, inner=inner, x=x)))
    return items


def build_squad(count, seed, max_words=220):
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(seed)
    idx = [i for i in range(len(ds)) if len(ds[i]["context"].split()) <= max_words]
    rng.shuffle(idx)
    items = []
    for i in idx[:count]:
        r = ds[i]
        items.append(dict(id=f"squad-{r['id']}", dataset="squad", question=r["question"], database=r["context"],
                          gold=sorted(set(r["answers"]["text"])), meta=dict(title=r["title"])))
    return items


def build_hotpot(count, seed, n_distractors=2):
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(seed)
    order = list(range(len(ds))); rng.shuffle(order)
    items = []
    for i in order:
        r = ds[i]
        titles, sents = r["context"]["title"], r["context"]["sentences"]
        sup = set(r["supporting_facts"]["title"])
        gold_idx = [k for k, t in enumerate(titles) if t in sup]
        dist_idx = [k for k, t in enumerate(titles) if t not in sup]
        if len(gold_idx) != 2 or len(dist_idx) < n_distractors:
            continue
        keep = gold_idx + rng.sample(dist_idx, n_distractors); rng.shuffle(keep)
        text = "\n\n".join(f"[{titles[k]}] " + "".join(sents[k]).strip() for k in keep)
        if len(text.split()) > 450:
            continue
        items.append(dict(id=f"hotpot-{r['id']}", dataset="hotpot", question=r["question"], database=text, gold=[r["answer"]],
                          meta=dict(type=r["type"], level=r["level"])))
        if len(items) >= count:
            break
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="items per dataset")
    ap.add_argument("--records", type=int, default=30, help="registry size (rows)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--which", default="reg_lookup,reg_2hop,squad,hotpot")
    ap.add_argument("--suffix", default="", help="appended to the output file name, e.g. _n100")
    a = ap.parse_args()
    for w in a.which.split(","):
        if w in ("reg_lookup", "reg_2hop"):
            items = build_registry(w, a.n, a.records, a.seed)
        elif w == "eq_linear":
            items = build_eq_linear(a.n, a.seed)
        elif w == "eq_compose":
            items = build_eq_compose(a.n, a.seed)
        elif w == "squad":
            items = build_squad(a.n, a.seed)
        elif w == "hotpot":
            items = build_hotpot(a.n, a.seed)
        else:
            raise SystemExit(f"unknown dataset {w}")
        path = os.path.join(OUT, f"{w}{a.suffix}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        words = [len(it["database"].split()) for it in items]
        print(f"{w}: {len(items)} items, database words min/mean/max = {min(words)}/{sum(words)//len(words)}/{max(words)} -> {path}")
