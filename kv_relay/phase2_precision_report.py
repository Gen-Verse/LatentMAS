"""Compare the completed BF16 and NF4 runs on the same 30 GSM8K items."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "runs" / "phase2"
N = 30
STEPS = (10, 20, 40, 80)
CONDITIONS = ("solo", "m0", "full", "cutZ", "cutZP", "keepZP8")


def read_rows(path, key, expected):
    items = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            index = key(item)
            if index in items or index not in expected or "error" in item or "skipped" in item:
                raise ValueError(f"{path}: unexpected, duplicate or failed result {index}")
            items[index] = item
    missing = expected - items.keys()
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} of {len(expected)} results")
    return items


def identity(row):
    return row["question"], row["gold"]


def pair(left, right):
    only_left = sum(a["ok"] and not b["ok"] for a, b in zip(left, right, strict=True))
    only_right = sum(not a["ok"] and b["ok"] for a, b in zip(left, right, strict=True))
    return f"{only_left} : {only_right}"


def count(rows, field="ok"):
    return sum(row[field] for row in rows)


def summarize():
    modes = {}
    reference = None
    for label, tag in (("BF16", "bf16"), ("NF4", "nf4")):
        p1 = read_rows(ROOT / f"gsm8k_0p6b_{tag}" / "records.jsonl", lambda row: row["idx"], set(range(N)))
        sweep = read_rows(ROOT / f"msweep_0p6b_{tag}" / "records.jsonl", lambda row: (row["idx"], row["m"]),
                          {(i, m) for i in range(N) for m in STEPS})
        current = [identity(p1[i]) for i in range(N)]
        if reference is None:
            reference = current
        if current != reference or any(identity(row) != reference[i] for (i, _), row in sweep.items()):
            raise ValueError(f"{label}: questions or gold answers differ across runs")
        p1_by_condition = {c: [p1[i]["e2e"][c] for i in range(N)] for c in CONDITIONS}
        by_step = {0: p1_by_condition["m0"], **{m: [sweep[i, m] for i in range(N)] for m in STEPS}}
        agree = sum(a["pred"] == b["pred"] and a["ok"] == b["ok"]
                    for a, b in zip(by_step[40], p1_by_condition["full"], strict=True))
        modes[label] = p1_by_condition, by_step, agree, sum("prune" in r for r in p1.values())

    print(f"Qwen3-0.6B, GSM8K test, n = {N} câu giống nhau, non-thinking, greedy, tối đa 384 token.")
    print("\n| Điều kiện P1 | BF16 đúng | NF4 đúng | BF16 kết thúc | NF4 kết thúc |")
    print("|---|---:|---:|---:|---:|")
    for c in CONDITIONS:
        rows = [mode[0][c] for mode in modes.values()]
        print(f"| {c} | {count(rows[0])}/{N} | {count(rows[1])}/{N} | "
              f"{count(rows[0], 'finished')}/{N} | {count(rows[1], 'finished')}/{N} |")
    print("\n| Cặp P1, chỉ trái đúng : chỉ phải đúng | BF16 | NF4 |")
    print("|---|---:|---:|")
    for left, right in (("full", "m0"), ("full", "cutZ"), ("full", "solo"), ("m0", "solo")):
        print(f"| {left} : {right} | " + " | ".join(pair(p1[left], p1[right]) for p1, _, _, _ in modes.values()) + " |")
    print("\n| m | BF16 đúng | NF4 đúng | BF16 chỉ m đúng : chỉ m0 đúng | NF4 chỉ m đúng : chỉ m0 đúng |")
    print("|---:|---:|---:|---:|---:|")
    for m in (0, *STEPS):
        runs = [mode[1] for mode in modes.values()]
        print(f"| {m} | {count(runs[0][m])}/{N} | {count(runs[1][m])}/{N} | "
              f"{pair(runs[0][m], runs[0][0])} | {pair(runs[1][m], runs[1][0])} |")
    deltas = []
    for label, (p1, _, agree, kl_n) in modes.items():
        delta = count(p1["full"]) - count(p1["m0"])
        deltas.append(delta)
        print(f"\n- {label}: full trừ m0 = {delta:+d} câu đúng. "
              f"P1 và lượt quét m = 40 khớp dự đoán ở {agree}/{N} câu. Có KL cho {kl_n}/{N} câu.")
    if all(d < 0 for d in deltas):
        print("\n**Diễn giải.** Mức giảm ở m = 40 lặp lại với cả hai dạng trọng số trên 0.6B. "
              "NF4 không phải điều kiện cần để thấy mức giảm trong thiết lập này.")
    elif any(d < 0 for d in deltas):
        print("\n**Diễn giải.** Chiều thay đổi số câu đúng ở m = 40 phụ thuộc cấu hình trọng số trên mẫu này. "
              "Cần đối chiếu riêng 4B BF16 để biết kết quả cũ của 4B nhạy với NF4 đến đâu.")
    else:
        print("\n**Diễn giải.** Ở m = 40, cả hai cấu hình của 0.6B đều đạt ít nhất số câu đúng của m0 trên mẫu này.")
    print("\nCác số dùng để quan sát log. Phạm vi là checkpoint 0.6B và thiết lập probe trên đây. "
          "Cần dữ liệu riêng để đánh giá thinking, ngân sách token dài hơn và Qwen3-4B BF16.")
    return deltas


def save(markdown, deltas):
    out = ROOT / "precision_comparison"
    out.mkdir(exist_ok=True)
    (out / "summary.md").write_text(markdown, encoding="utf-8")

    report = ROOT.parents[2] / "KV_RELAY_EXPERIMENT_REPORT_VI.md"
    original = report.read_text(encoding="utf-8")
    intro = "<!-- precision-results-start -->"
    end = "<!-- precision-results-end -->"
    result = f"{intro}\n{markdown.strip()}\n{end}"
    if intro in original and end in original:
        start_idx = original.index(intro)
        end_idx = original.index(end, start_idx) + len(end)
        updated = original[:start_idx] + result + original[end_idx:]
    else:
        anchor = "#### 11.4.9 Chuẩn bị đối chiếu bằng pipeline repo"
        if original.count(anchor) != 1 or intro in original or end in original:
            raise RuntimeError(f"Đã lưu {out / 'summary.md'}. Cần kiểm tra vị trí chèn kết quả trong báo cáo.")
        updated = original.replace(anchor, f"{result}\n\n{anchor}", 1)
    status = ("**Trạng thái ngày 18/12/2026.** Đã khởi chạy BF16 sau khi xác nhận kernel Jupyter đã đóng. "
              "Checkpoint và GSM8K nạp từ cache cục bộ. NF4 và hai lượt quét m được xếp chạy tuần tự. "
              "[Nhật ký các lượt chạy](kv_relay/runs/phase2/precision_sequence_v3.log).")
    updated = updated.replace(status, "Đã chạy xong P1–P4 và quét m cho BF16/NF4. "
                              "[Bảng đối chiếu](kv_relay/runs/phase2/precision_comparison/summary.md).", 1)
    await_row = ("| P1/M đối chiếu dtype | P1 và quét m trên cùng checkpoint GSM8K | 0.6B BF16 / NF4 | "
                 "30 câu dự kiến mỗi cấu hình | Chờ GPU cục bộ | Chưa có kết quả (mục 11.4.8) |")
    delta = f"full trừ m0: BF16 {deltas[0]:+d}, NF4 {deltas[1]:+d} câu đúng (11.4.8)"
    updated = updated.replace(await_row, f"| P1/M đối chiếu dtype | P1 và quét m trên cùng checkpoint GSM8K | "
                              f"0.6B BF16 / NF4 | 30 câu mỗi cấu hình | Xong | {delta} |", 1)
    updated = updated.replace("Chờ đối chiếu 0.6B BF16/NF4 |", f"Đối chiếu 0.6B: {delta} |", 1)
    updated = updated.replace("| 1 | Chạy P1 (`solo`, `m0`, `full`, `cutZ`) và quét",
                              "| 1 | **Xong (11.4.8).** Chạy P1 (`solo`, `m0`, `full`, `cutZ`) và quét", 1)
    if updated != original:
        if report.read_text(encoding="utf-8") != original:
            raise RuntimeError(f"Báo cáo vừa thay đổi. Kết quả đã lưu riêng ở {out / 'summary.md'}.")
        report.write_text(updated, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Save the comparison and update the Vietnamese report")
    args = parser.parse_args()
    with redirect_stdout(io.StringIO()) as buffer:
        deltas = summarize()
    markdown = buffer.getvalue()
    if args.save:
        save(markdown, deltas)
    print(markdown, end="")


if __name__ == "__main__":
    main()
