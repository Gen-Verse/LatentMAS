"""Semantic-match and answer-agreement analysis for the asymmetric benchmarks.

Usage: python followup_analysis.py <label> <out.md> <records.jsonl> [<records.jsonl> ...] [--group-by dataset|all] [--ref B0]
Records of the same (id, setting) are de-duplicated (first file wins), so overlapping runs can be merged.

Scores (all computed from `pred`, the boxed answer extracted by run_asym.py):
  EM      exact match after run_asym's own normalisation (field `em`)
  lenient normalised equality, OR one answer's token sequence contained in the other, OR token F1 >= 0.8,
          after lower-casing, stripping \\text{}, punctuation, articles/"of", and mapping number words to digits.
          This over-counts verbose answers and misses true paraphrases; true semantic accuracy lies between EM and lenient.
  Agreement with the reference setting: same rule applied between two predictions of the same question.
"""
import json, re, sys, collections, argparse

NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
STOP = {"a", "an", "the", "of"}


def norm_tokens(s):
    s = str(s).lower()
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\ ", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [NUMW.get(t, t) for t in s.split() if t not in STOP]
    return toks


def contains_seq(a, b):  # b contiguous in a
    n = len(b)
    return n > 0 and any(a[i:i + n] == b for i in range(len(a) - n + 1))


def f1(a, b):
    c = collections.Counter(a) & collections.Counter(b)
    k = sum(c.values())
    if not k:
        return 0.0
    p, r = k / len(a), k / len(b)
    return 2 * p * r / (p + r)


def same(a, b):
    ta, tb = norm_tokens(a), norm_tokens(b)
    if not ta or not tb:
        return False
    return ta == tb or contains_seq(ta, tb) or contains_seq(tb, ta) or f1(ta, tb) >= 0.8


def lenient(pred, golds):
    return any(same(pred, g) for g in golds)


def load(paths):
    seen, rows = set(), []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.endswith("\n"):
                continue
            r = json.loads(line)
            key = (r["id"], r["setting"])
            if key in seen or r.get("error"):
                continue
            seen.add(key)
            g = r["gold"]
            r["gold"] = g if isinstance(g, list) else [g]
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label"); ap.add_argument("out"); ap.add_argument("files", nargs="+")
    ap.add_argument("--group-by", default="dataset", choices=["dataset", "all"])
    ap.add_argument("--ref", default="B0")
    ap.add_argument("--order", default="A,C,D,B0,B2,B5,B10,B20,B40,B80,Lps40,E40")
    a = ap.parse_args()
    rows = load(a.files)
    order = a.order.split(",")
    groups = collections.defaultdict(list)
    for r in rows:
        groups["all" if a.group_by == "all" else r["dataset"]].append(r)
    L = [f"# {a.label}", "", "Nguồn: " + ", ".join(a.files), "",
         "Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). "
         "Chưa phải giám khảo LLM.", ""]
    for gname, rs in sorted(groups.items()):
        by = collections.defaultdict(dict)
        for r in rs:
            by[r["setting"]][r["id"]] = r
        settings = [s for s in order if s in by] + sorted(s for s in by if s not in order)
        L += [f"## {gname}", "", "| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |", "|---|---:|---:|---:|---:|---:|"]
        len_ok = {}
        for s in settings:
            d = by[s]
            len_ok[s] = {i: lenient(r["pred"], r["gold"]) for i, r in d.items()}
            n = len(d)
            L.append(f"| {s} | {n} | {sum(bool(r['em']) for r in d.values())} | {sum(len_ok[s].values())} | "
                     f"{int(sum(r['inc'] for r in d.values()))} | {sum(r['f1'] for r in d.values())/n:.2f} |")
        ref = a.ref
        if ref in by:
            L += ["", f"Tương đồng đầu ra so với {ref} (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; "
                  f"`giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác {ref} theo nghĩa mềm; "
                  "`sửa/làm sai` theo khớp mềm so với gold.", "",
                  "| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for s in settings:
                if s == ref:
                    continue
                common = by[ref].keys() & by[s].keys()
                if not common:
                    continue
                ex = sum(norm_tokens(by[ref][i]["pred"]) == norm_tokens(by[s][i]["pred"]) for i in common)
                sm = sum(same(by[ref][i]["pred"], by[s][i]["pred"]) for i in common)
                fix = sum((not len_ok[ref][i]) and len_ok[s][i] for i in common)
                bad = sum(len_ok[ref][i] and not len_ok[s][i] for i in common)
                efix = sum((not by[ref][i]["em"]) and by[s][i]["em"] for i in common)
                ebad = sum(by[ref][i]["em"] and not by[s][i]["em"] for i in common)
                L.append(f"| {s} | {len(common)} | {ex} | {sm} | {len(common)-sm} | {fix} | {bad} | {efix}/{ebad} |")
            # pairwise agreement between B-settings
            bs = [s for s in settings if re.fullmatch(r"B\d+", s)]
            if len(bs) > 2:
                L += ["", "Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: " +
                      str(sum(all(same(by[bs[0]][i]["pred"], by[s][i]["pred"]) for s in bs[1:])
                              for i in set.intersection(*[set(by[s]) for s in bs]))) +
                      f"/{len(set.intersection(*[set(by[s]) for s in bs]))}"]
        L.append("")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
