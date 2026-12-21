"""Evaluate no-relay and latent-only controls with a paired ten-item stopping rule."""

import argparse
import json
from pathlib import Path

from run_public_asym import HERE, offline_env, read_records, run_job, save_report


CONTROLS = ("C", "Lps20")
REFERENCES = ("B0", "B2", "B5", "B10", "B20", "D")


def metrics(rows):
    n = len(rows)
    return {"n": n, "correct": int(sum(r["em"] for r in rows)),
            "f1": sum(r["f1"] for r in rows) / n if n else 0.0,
            "errors": sum(bool(r["error"]) for r in rows)}


def checked_rows(path, setting, samples, offset=0):
    rows = [r for r in read_records(path) if r["setting"] == setting]
    expected = [(r["id"], r["question"], r["gold"]) for r in samples[offset:offset + len(rows)]]
    actual = [(r["id"], r["question"], r["gold"]) for r in rows]
    if actual != expected:
        raise ValueError(f"Sample mismatch in {path} ({setting})")
    return rows


def references(args, dataset, samples, setting):
    stage = "text" if setting == "D" else "latent"
    return checked_rows(args.reference / dataset / stage / "records.jsonl", setting, samples)


def decisions(args, dataset, samples):
    base = references(args, dataset, samples, "B0")[:args.pilot]
    base_score = metrics(base)
    result = {}
    for case in CONTROLS:
        rows = checked_rows(args.out / dataset / "pilot" / "records.jsonl", case, samples)
        score = metrics(rows)
        if len(base) != args.pilot or len(rows) != args.pilot:
            action = "waiting"
        elif score["errors"] or base_score["errors"]:
            action = "execution_error"
        elif (base_score["correct"] - score["correct"] >= 2
              and base_score["f1"] - score["f1"] >= 0.15):
            action = "stop"
        else:
            action = "extend"
        result[case] = {"action": action, "B0": base_score, "control": score}
    return result


def write_report(args):
    lines = ["# Đối chứng không relay và chỉ relay latent", "",
             f"Qwen3-4B NF4, cùng {args.n} mẫu đã chuẩn bị cho mỗi benchmark. "
             f"Đánh giá trước {args.pilot} câu đầu mỗi bộ.", "",
             "C: Agent 2 chỉ nhận câu hỏi. Lps20: Agent 2 thấy 20 vị trí latent và system prefix; "
             "KV của nội dung prompt Agent 1 bị che bằng attention mask. Phép thử đánh giá thông tin latent, "
             "chưa đo nén vật lý cache.", "",
             "Quy tắc dừng trên 10 cặp: số câu EM đúng thấp hơn B0 ít nhất 2 và F1 trung bình thấp hơn ít nhất 0,15. "
             "Nếu chưa đạt cả hai điều kiện, mở rộng đến 48 câu. Lỗi thực thi được báo riêng.", ""]
    header = list(lines)
    for dataset in args.datasets:
        start = len(lines)
        samples = read_records(HERE / "data" / f"{dataset}_n48.jsonl")[:args.n]
        choices = decisions(args, dataset, samples)
        lines.extend([f"## {dataset}", "", "| Setting | EM pilot | F1 pilot | Tổng EM/n | F1 tổng | Quyết định |",
                      "|---|---:|---:|---:|---:|---|"])
        for case in (*REFERENCES, *CONTROLS):
            if case in CONTROLS:
                pilot = checked_rows(args.out / dataset / "pilot" / "records.jsonl", case, samples)
                extension = checked_rows(args.out / dataset / "extension" / "records.jsonl", case, samples, args.pilot)
                total = pilot + extension
                action = choices[case]["action"]
                status = {"waiting": "Chờ đủ 10 cặp", "stop": "Dừng sau pilot", "extend": "Mở rộng",
                          "execution_error": "Lỗi thực thi"}[action]
            else:
                total = references(args, dataset, samples, case)
                pilot = total[:args.pilot]
                status = "Tham chiếu"
            p, t = metrics(pilot), metrics(total)
            p_em = f"{p['correct']}/{p['n']}" if p['n'] else "—"
            t_em = f"{t['correct']}/{t['n']}" if t['n'] else "—"
            p_f1 = f"{p['f1']:.3f}" if p['n'] else "—"
            t_f1 = f"{t['f1']:.3f}" if t['n'] else "—"
            lines.append(f"| {case} | {p_em} | {p_f1} | {t_em} | {t_f1} | {status} |")
        lines.append("")
        save_report(args.out / dataset / "summary.md", header + lines[start:])
        (args.out / dataset / "decision.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    save_report(args.out / "summary.md", lines)


def config(dataset, cases, n, offset):
    return {"model": "Qwen/Qwen3-4B", "quant": "4bit", "datasets": f"{dataset}_n48", "n": n,
            "offset": offset, "settings": ",".join(cases), "thinking": 0, "terse": 1,
            "max_new_tokens": 160, "temperature": 0.001, "allow_unknown": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="The existing n48 sweep output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=["squad", "hotpot"], default=["squad", "hotpot"])
    parser.add_argument("--pilot", type=int, default=10)
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    args.reference, args.out = args.reference.resolve(), args.out.resolve()
    if args.pilot != 10 or args.n != 48:
        parser.error("The specified stopping rule is defined for pilot=10 and n=48")
    write_report(args)
    if args.results:
        return 0
    env = offline_env()
    failed = False
    for dataset in args.datasets:
        samples = read_records(HERE / "data" / f"{dataset}_n48.jsonl")
        if len(references(args, dataset, samples, "B0")) < args.pilot:
            print(f"Waiting for B0 reference: {dataset}", flush=True)
            failed = True
            continue
        failed |= run_job(args.out / dataset / "pilot", config(dataset, CONTROLS, args.pilot, 0), env) != 0
        write_report(args)
    for dataset in args.datasets:
        samples = read_records(HERE / "data" / f"{dataset}_n48.jsonl")
        choices = decisions(args, dataset, samples)
        print(f"{dataset}: {json.dumps(choices)}", flush=True)
        extend = [case for case, result in choices.items() if result["action"] == "extend"]
        if extend:
            failed |= run_job(args.out / dataset / "extension",
                              config(dataset, extend, args.n - args.pilot, args.pilot), env) != 0
            write_report(args)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
