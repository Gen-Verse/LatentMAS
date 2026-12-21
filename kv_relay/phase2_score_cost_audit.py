"""LatentMAS log audit: answer scoring sensitivity, paired effects and asymmetric cost.

Reads the saved run results and uses the current LatentMAS answer parser.
"""
import csv
import json
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "phase2"
sys.path.insert(0, str(HERE.parent if (HERE.parent / "models.py").exists() else HERE.parent / "LatentMAS"))
from utils import _last_boxed_content, extract_gsm8k_answer, normalize_answer

MODELS = {
    "4B NF4": ("gsm8k_4b", "msweep_4b"),
    "0.6B BF16": ("gsm8k_0p6b_bf16", "msweep_0p6b_bf16"),
    "0.6B NF4": ("gsm8k_0p6b_nf4", "msweep_0p6b_nf4"),
}
N = 30
STEPS = (0, 10, 20, 40, 80)


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(row, gold):
    pred = normalize_answer(extract_gsm8k_answer(row["text"]))
    ok = pred is not None and pred == normalize_answer(gold)
    closed_box = _last_boxed_content(row["text"]) is not None
    if ok != row["ok"] or pred != row["pred"]:
        raise ValueError(f"Stored scoring differs from current repo scorer: {gold!r}, {row['pred']!r} vs {pred!r}")
    return dict(correct=ok, correct_boxed=ok and closed_box, correct_finished_boxed=ok and closed_box and row["finished"],
                closed_box=closed_box, finished=row["finished"], tokens=row["n"])


def summary(rows):
    return {k: sum(r[k] for r in rows) for k in ("correct", "correct_boxed", "correct_finished_boxed", "closed_box", "finished")}


def diff(a, b, metric="correct"):
    return dict(only_left=[i for i in a if a[i][metric] and not b[i][metric]],
                only_right=[i for i in a if b[i][metric] and not a[i][metric]])


def audit_gsm8k(out):
    result, indexed, audit_rows = {}, {}, []
    reference = None
    for label, (p1, sweep) in MODELS.items():
        src = read(RUN / p1 / "records.jsonl")
        assert [r["idx"] for r in src] == list(range(N)) and not any(r.get("error") for r in src)
        identity = [(r["question"], r["gold"]) for r in src]
        if reference is None:
            reference = identity
        assert identity == reference
        conditions = {c: {r["idx"]: score(r["e2e"][c], r["gold"]) for r in src} for c in src[0]["e2e"]}
        steps = {0: conditions["m0"], 40: conditions["full"]}
        sweep_rows = read(RUN / sweep / "records.jsonl")
        seen = set()
        for m in STEPS[1:]:
            subset = sorted((r for r in sweep_rows if r["m"] == m), key=lambda r: r["idx"])
            if not subset and m == 40:
                continue
            assert len(subset) == N and [r["idx"] for r in subset] == list(range(N))
            for r in subset:
                assert r["gold"] == src[r["idx"]]["gold"] and ("question" not in r or r["question"] == src[r["idx"]]["question"])
                seen.add((r["idx"], m))
            entries = {r["idx"]: score(r, r["gold"]) for r in subset}
            if m == 40:
                assert all(entries[i]["correct"] == steps[40][i]["correct"] for i in entries)
            steps[m] = entries
        assert len(seen) == len(sweep_rows)
        indexed[label] = conditions
        for name, rows in conditions.items():
            for i, metrics in rows.items():
                audit_rows.append(dict(model=label, source="P1", condition=name, idx=i, **metrics))
        for m, rows in steps.items():
            for i, metrics in rows.items():
                audit_rows.append(dict(model=label, source="m_sweep", condition=m, idx=i, **metrics))
        result[label] = dict(n=N, conditions={c: summary(r.values()) for c, r in conditions.items()},
                             m={str(m): summary(steps[m].values()) for m in STEPS},
                             full_vs_m0={k: diff(conditions["full"], conditions["m0"], k)
                                         for k in ("correct", "correct_boxed", "correct_finished_boxed")},
                             m0_vs_solo=diff(conditions["m0"], conditions["solo"]),
                             cutZ_vs_m0=diff(conditions["cutZ"], conditions["m0"]))
    bf16, nf4 = indexed["0.6B BF16"], indexed["0.6B NF4"]
    base_correct = {i for i in range(N) if bf16["m0"][i]["correct"] and nf4["m0"][i]["correct"]}
    harm = {label: set(d["full_vs_m0"]["correct"]["only_right"]) for label, d in result.items()}
    result["paired_precision"] = dict(n=N, shared_m0_correct=sorted(base_correct),
                                      harmed_bf16=sorted(harm["0.6B BF16"]), harmed_nf4=sorted(harm["0.6B NF4"]),
                                      harmed_both=sorted(harm["0.6B BF16"] & harm["0.6B NF4"]),
                                      harmed_bf16_on_shared=sorted(base_correct & harm["0.6B BF16"]),
                                      harmed_nf4_on_shared=sorted(base_correct & harm["0.6B NF4"]))
    with (out / "gsm8k_per_condition.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)
    return result


def audit_asymmetric():
    rows = read(RUN / "asym_4b" / "records.jsonl")
    assert len(rows) == 432 and not any(r.get("error") for r in rows)
    settings = ("A", "C", "D", "B0", "B10", "B40", "B80", "E40", "Lps40")
    result = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        series = {}
        for setting in settings:
            rs = sorted((r for r in rows if r["dataset"] == dataset and r["setting"] == setting), key=lambda r: r["idx"])
            assert len(rs) == 16 and [r["idx"] for r in rs] == list(range(16))
            series[setting] = rs
        assert all([r["id"] for r in rs] == [r["id"] for r in series["A"]] for rs in series.values())
        means = {}
        for setting, rs in series.items():
            times = [r["t1"] + r["t2"] for r in rs]
            means[setting] = dict(n=len(rs), correct=sum(int(r["em"]) for r in rs),
                                  mean_seconds=statistics.mean(times), median_seconds=statistics.median(times),
                                  mean_kv_slots=statistics.mean([r["kv_tokens"] for r in rs]),
                                  mean_sender_generated=statistics.mean([r["a1_gen"] for r in rs]),
                                  mean_receiver_generated=statistics.mean([r["a2_gen"] for r in rs]),
                                  mean_receiver_prefill=statistics.mean([r["a2_prefill"] for r in rs]))
        result[dataset] = dict(settings=means, only_b40_correct=sum(a["em"] > b["em"] for a, b in zip(series["B40"], series["B0"], strict=True)),
                               only_b0_correct=sum(a["em"] < b["em"] for a, b in zip(series["B40"], series["B0"], strict=True)))
    return result


def main():
    out = RUN / "score_cost_audit_20261218"
    out.mkdir(exist_ok=True)
    audit = dict(gsm8k=audit_gsm8k(out), asymmetric=audit_asymmetric())
    (out / "analysis.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for label in MODELS:
        d = audit["gsm8k"][label]
        print(label, "n=", d["n"], "m0", d["conditions"]["m0"], "full", d["conditions"]["full"])
        print("m sweep (correct / boxed-correct / finished+boxed-correct):", {m: [r[k] for k in ("correct", "correct_boxed", "correct_finished_boxed")] for m, r in d["m"].items()})
    print("paired precision", audit["gsm8k"]["paired_precision"])
    for dataset, obj in audit["asymmetric"].items():
        print(dataset, "n=16 per setting", "(correct, mean seconds, KV slots)")
        for setting in ("A", "C", "D", "B0", "B40", "Lps40"):
            v = obj["settings"][setting]
            print(setting, v["correct"], round(v["mean_seconds"], 2), round(v["mean_kv_slots"], 2))
        print("B40 vs B0 only-correct", obj["only_b40_correct"], obj["only_b0_correct"])


if __name__ == "__main__":
    main()
