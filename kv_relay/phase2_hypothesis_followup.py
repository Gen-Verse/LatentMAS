"""Descriptive comparison of LatentMAS P1-P4 and m sweeps across precision/model.

Reads complete existing logs. No inference, dataset download or GPU use.
"""
import json
from pathlib import Path

import numpy as np


RUN = Path(__file__).resolve().parent / "runs" / "phase2"
MODELS = {
    "4B NF4": ("gsm8k_4b", "msweep_4b"),
    "0.6B BF16": ("gsm8k_0p6b_bf16", "msweep_0p6b_bf16"),
    "0.6B NF4": ("gsm8k_0p6b_nf4", "msweep_0p6b_nf4"),
}
N = 30
STEPS = (0, 10, 20, 40, 80)
CONDS = ("solo", "m0", "full", "cutZ", "cutZP", "keepZP8")


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def paired(a, b):
    return dict(only_left=sum(x and not y for x, y in zip(a, b, strict=True)),
                only_right=sum(y and not x for x, y in zip(a, b, strict=True)),
                agree=sum(x == y for x, y in zip(a, b, strict=True)))


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def median(xs):
    return float(np.median(xs)) if len(xs) else None


def as_pairs(rows, left, right):
    return paired([r["e2e"][left]["ok"] for r in rows], [r["e2e"][right]["ok"] for r in rows])


def summarize(rows, sweep):
    assert len(rows) == N and [r["idx"] for r in rows] == list(range(N))
    assert all(set(CONDS) <= r["e2e"].keys() and not r.get("error") for r in rows)
    diag = [r for r in rows if "prune" in r]
    affected = [r for r in diag if r["prune"]["attn"]["40"]["kl"] > 0.5]
    harms = [r for r in rows if not r["e2e"]["full"]["ok"] and r["e2e"]["m0"]["ok"]]
    full_wrong = [r["e2e"]["full"] for r in rows if not r["e2e"]["full"]["ok"]]
    acc = {c: sum(r["e2e"][c]["ok"] for r in rows) for c in CONDS}
    step_acc = {0: acc["m0"], 40: acc["full"]}
    for m in STEPS[1:]:
        rs = sorted((r for r in sweep if r["m"] == m), key=lambda r: r["idx"])
        if not rs and m == 40:
            continue
        assert len(rs) == N and [r["idx"] for r in rs] == list(range(N))
        assert all(r["gold"] == p["gold"] and ("question" not in r or r["question"] == p["question"])
                   for r, p in zip(rs, rows, strict=True))
        step_acc[m] = sum(r["ok"] for r in rs)
        if m == 40:
            assert all(r["pred"] == p["e2e"]["full"]["pred"] and r["ok"] == p["e2e"]["full"]["ok"]
                       for r, p in zip(rs, rows, strict=True))

    kl = {method: {str(k): mean([r["prune"][method][str(k)]["kl"] for r in diag])
                   for k in (1, 4, 40)} for method in ("attn", "knorm", "vnorm", "random")}
    ratios = {str(k): mean([r["prune"]["attn"][str(k)]["kl"] / r["prune"]["attn"]["40"]["kl"]
                            for r in affected]) for k in (1, 4)}
    diag_ids = {r["idx"] for r in diag}
    transfer_rows = [r for r in diag if all(k in r.get("transfer", {}) for k in ("own", "critic_same_q", "prev_question", "random"))
                     and r["idx"] - 1 in diag_ids]
    transfer = {k: mean([r["transfer"][k]["kl"] for r in transfer_rows])
                for k in ("own", "critic_same_q", "prev_question", "random")}
    # Compare actual prompt regions against latents. The older P3 summary's
    # concatenated suffix also included Z_C and Z_R in its "text" average.
    region_norms = {tag: {region: [] for region in ("prefix", "prompt", "planner_latents", "top4_planner_latents")}
                    for tag in ("knorm", "vnorm")}
    correlations = []
    for r in diag:
        za, zb = r["lens"]["Z_P"]
        attention = np.asarray(r["zprof_judger"])
        top = np.argsort(attention)[-4:]
        for tag, groups in region_norms.items():
            norm = np.asarray(r[tag])
            prompt = np.concatenate([norm[a:b] for name, (a, b) in r["lens"].items() if name.startswith("P_")])
            for name, values in (("prefix", norm[:r["prefix"]]), ("prompt", prompt),
                                 ("planner_latents", norm[za:zb]), ("top4_planner_latents", norm[za:zb][top])):
                groups[name].append(float(values.mean()))
        k = np.asarray(r["knorm"])[za:zb]
        correlations.append(float(np.corrcoef(attention.argsort().argsort(), k.argsort().argsort())[0, 1]))
    return dict(n=N, accuracy=acc, m_sweep=step_acc,
                paired_full_m0=as_pairs(rows, "full", "m0"), paired_cutZ_m0=as_pairs(rows, "cutZ", "m0"),
                wrong_full=dict(n=len(full_wrong), unfinished=sum(not e["finished"] for e in full_wrong),
                                missing_box=sum(not e["boxed"] for e in full_wrong),
                                median_tokens=median([e["n"] for e in full_wrong])),
                kl_n=len(diag), affected_n=len(affected), kl_median_all=median([r["prune"]["attn"]["40"]["kl"] for r in diag]),
                kl_mean=kl, affected_mean_fraction_of_full=ratios, harmed_n=len(harms),
                harmed_with_kl=sum(r["idx"] in diag_ids for r in harms),
                harmed_and_kl_gt_0p5=len({r["idx"] for r in harms} & {r["idx"] for r in affected}),
                role_spearman_median=median([r["spearman_roles_same_q"] for r in diag if "spearman_roles_same_q" in r]),
                role_spearman_n=sum("spearman_roles_same_q" in r for r in diag),
                transfer_same_items_n=len(transfer_rows), transfer_kl_mean=transfer,
                norms={tag: {group: mean(values) for group, values in groups.items()} for tag, groups in region_norms.items()},
                spearman_attention_knorm_mean=mean(correlations))


def main():
    result, all_rows = {}, {}
    for label, (p1, sweep) in MODELS.items():
        rows = read(RUN / p1 / "records.jsonl")
        all_rows[label] = rows
        result[label] = summarize(rows, read(RUN / sweep / "records.jsonl"))
    reference = [(r["question"], r["gold"]) for r in all_rows["4B NF4"]]
    assert all([(r["question"], r["gold"]) for r in rows] == reference for rows in all_rows.values())
    bf, nf = all_rows["0.6B BF16"], all_rows["0.6B NF4"]
    same_questions = [(a, b) for a, b in zip(bf, nf, strict=True) if "prune" in a and "prune" in b]
    result["precision_top4_overlap"] = dict(n=len(same_questions),
        mean=mean([len(set(a["top_attn_judger"][:4]) & set(b["top_attn_judger"][:4])) for a, b in same_questions]))
    out = RUN / "hypotheses_followup_20261218"
    out.mkdir(exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
