#!/usr/bin/env python
"""Write REPORT.md for a run and zip everything: python scripts/make_report.py results/<model>/<run-id>

Needs judged.jsonl (run scripts/judge_run.py first). Accuracy = EM, or accepted by the LLM judge when EM = 0.
Output: <run>/REPORT.md and results/<model>_<run-id>.zip (records, judged, analyses, logs, manifest, report).
"""
import collections, json, sys, time, zipfile
from pathlib import Path

run = Path(sys.argv[1]).resolve()
mf = json.loads((run / "manifest.json").read_text(encoding="utf-8")) if (run / "manifest.json").exists() else {}
data = collections.defaultdict(lambda: collections.defaultdict(dict))        # dataset -> setting -> {id: record}
parts = collections.defaultdict(set)
for f in sorted(run.glob("asym_*/*/judged.jsonl")):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        data[r["dataset"]][r["setting"]][r["id"]] = r
        parts[r["dataset"]].add(f.parent.name)
if not data:
    sys.exit("no judged.jsonl found: run scripts/judge_run.py first")
judge_model = "?"
for f in sorted(run.glob("SUMMARY_JUDGE_*.md")):
    for line in open(f, encoding="utf-8"):
        if line.startswith("Giám khảo:"):
            judge_model = line.split("`")[1]; break
    break
ok = lambda r: r["em"] >= 1 or r.get("judge") == 1
order = ["B0", "B10", "B40", "B80", "Lps40", "E40", "Kdb0", "C", "D", "A", "B2", "B5", "B20", "Kdb10", "Kdb40", "Kqi0"]
L = [f"# Báo cáo chạy: {mf.get('model','?')} ({mf.get('quant','?')}), run `{run.name}`", "",
     f"- Tạo lúc {time.strftime('%Y-%m-%d %H:%M')}; commit mã `{mf.get('git_commit','?')}`; dòng lệnh: `{mf.get('cmdline','?')}`",
     f"- Giám khảo LLM: `{judge_model}`. Câu EM = 1 giữ nguyên là đúng, không gọi giám khảo; câu EM = 0 được giám khảo chấm (chỉ thấy câu hỏi, đáp án chuẩn, đáp án của model).",
     "- Độ chính xác = EM hoặc giám khảo chấp nhận. Mọi số chỉ để quan sát: một seed, không có khoảng tin cậy; giám khảo là LLM nên có thể sai ở cả hai phía (đã thấy xu hướng chấp nhận câu trả lời dài lan man).", ""]
n_done = sum(v == "done" for v in mf.get("commands", {}).values()); n_all = len(mf.get("commands", {}))
L.append(f"- Trạng thái lệnh: {n_done}/{n_all} xong." if n_all else "")
L.append("")
for ds in sorted(data):
    sets = data[ds]; names = [s for s in order if s in sets] + [s for s in sets if s not in order]
    ref = sets.get("B0", {})
    L += [f"## {ds}", "", f"{len(ref) or max(len(v) for v in sets.values())} câu; {len(parts[ds])} phần.", "",
          "| Setting | n | EM | Chính xác (EM+giám khảo) | % | Giám khảo thêm | So với B0: sửa đúng / làm sai |", "|---|---:|---:|---:|---:|---:|---|"]
    for s in names:
        rs = sets[s]; n = len(rs); em = sum(r["em"] >= 1 for r in rs.values()); a = sum(ok(r) for r in rs.values())
        if ref and s != "B0":
            both = [i for i in rs if i in ref]
            fix = sum(ok(rs[i]) and not ok(ref[i]) for i in both); worse = sum(ok(ref[i]) and not ok(rs[i]) for i in both)
            vs = f"{fix} / {worse}"
        else:
            vs = "—"
        L.append(f"| {s} | {n} | {em} | {a} | {100*a/max(n,1):.1f} | {a-em} | {vs} |")
    L.append("")
L += ["## Cách đọc", "",
      "- B0 = chỉ KV của prompt; B10/B40/B80 = thêm 10/40/80 bước latent; Lps40 = chỉ latent (che prompt); E40 = KV của câu khác; Kdb0 = chỉ giữ token database; C = chỉ câu hỏi; D = text relay; A = thấy database.",
      "- Cột cuối: số câu mà setting đúng còn B0 sai / B0 đúng còn setting sai (theo độ chính xác đã gồm giám khảo).",
      "- Dữ liệu thô nằm trong `asym_*/<lệnh>/records.jsonl` và `judged.jsonl` (`judge_raw` ghi phản hồi của giám khảo).", ""]
(run / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
zp = run.parent.parent / f"{run.parent.name}_{run.name}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(run.rglob("*")):
        if f.is_file():
            z.write(f, Path(run.parent.name) / run.name / f.relative_to(run))
print(f"{run / 'REPORT.md'}\n{zp}  ({zp.stat().st_size/1e6:.1f} MB)")
