"""Run each public asymmetric benchmark separately, with KV conditions before text relay."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime


HERE = Path(__file__).resolve().parent
STAGES = {
    "latent": ["B0", "B10", "B40", "B80", "Lps40", "E40", "A", "C"],
    "text": ["D"],
}


def read_records(path):
    if not path.exists():
        return []
    # The producer flushes each JSONL row. Ignore only a still-incomplete last line.
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def save_report(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}-{os.getpid()}.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def offline_env(hf_home=None):
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    cache = hf_home or env.get("HF_HOME")
    local_cache = HERE.parent / ".latentmas_test" / "hf"
    if cache or local_cache.is_dir():
        env["HF_HOME"] = str(Path(cache or local_cache).resolve())
    return env


def run_job(out, expected, env):
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if any(meta["args"].get(k) != v for k, v in expected.items()):
            raise ValueError(f"Existing job has different settings: {out}")
        count = expected["n"] * len(expected["settings"].split(","))
        if meta["n"] == count and len(read_records(out / "records.jsonl")) == count:
            print(f"Already complete: {out}", flush=True)
            return 0
    if out.exists():
        backup = out.parent / "attempts" / f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        shutil.copytree(out, backup)
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-B", "-X", "utf8", str(HERE / "run_asym.py")]
    for key, value in expected.items():
        command += [f"--{key}", str(value)]
    command += ["--device", "cuda", "--out", str(out)]
    print(f"Starting {expected['datasets']}: n={expected['n']}, {expected['settings']} -> {out}", flush=True)
    with (out / "stdout.log").open("w", encoding="utf-8") as log:
        return subprocess.run(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def write_report(args, root):
    lines = [f"# Asymmetric KV relay — {args.model} ({args.quant})", "",
             f"N = {args.n} câu mỗi benchmark. EM là số câu khớp đáp án chuẩn; F1 là trung bình. "
             "Ô chưa đủ n chỉ là tiến độ. Thời gian gồm prefill/generation, chưa đo truyền cache giữa máy.",
             "Non-thinking, seed 0, temperature 0,001, tối đa 160 token, prompt terse.", ""]
    header = list(lines)
    for dataset in args.datasets:
        first_line = len(lines)
        samples = read_records(HERE / "data" / f"{dataset}{args.data_suffix}.jsonl")[:args.n]
        expected = [(r["id"], r["question"], r["gold"]) for r in samples]
        lines.extend([f"## {dataset} ({dataset}{args.data_suffix}.jsonl)", "", "| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        outcomes = {}
        for stage, settings in args.settings_by_stage.items():
            records = read_records(root / dataset / stage / "records.jsonl")
            for setting in settings:
                rows = [r for r in records if r["setting"] == setting]
                actual = [(r["id"], r["question"], r["gold"]) for r in rows]
                if actual != expected[:len(actual)] or len(actual) > args.n:
                    raise ValueError(f"Unexpected sample IDs/order for {dataset}/{setting}")
                if not rows:
                    lines.append(f"| {setting} | Chờ | — | — | — | — | — |")
                    continue
                count = len(rows)
                outcomes[setting] = {r["id"]: bool(r["em"]) for r in rows}
                correct = sum(r["em"] for r in rows)
                f1 = sum(r["f1"] for r in rows) / count
                includes = sum(r["inc"] for r in rows)
                kv = sum(r["kv_tokens"] for r in rows) / count
                seconds = sum(r["t1"] + r["t2"] for r in rows) / count
                errors = sum(bool(r["error"]) for r in rows)
                lines.append(f"| {setting} | {int(correct)}/{count} | {f1:.3f} | {int(includes)}/{count} | {kv:.0f} | {seconds:.1f} | {errors} |")
        lines.extend(["", "So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.", "",
                      "| Setting | Sửa đúng | Làm sai | n cặp |", "|---|---:|---:|---:|"])
        reference = outcomes.get("B0", {})
        for case in (*args.latent_settings, *args.control_settings, "D"):
            if case in ("B0", "A"):
                continue
            candidate = outcomes.get(case, {})
            common = reference.keys() & candidate.keys()
            if common:
                improved = sum(not reference[i] and candidate[i] for i in common)
                worsened = sum(reference[i] and not candidate[i] for i in common)
                lines.append(f"| {case} | {improved} | {worsened} | {len(common)} |")
        lines.append("")
        save_report(root / dataset / "summary.md", header + lines[first_line:])
    save_report(root / "summary.md", lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--quant", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--datasets", nargs="+", choices=["squad", "hotpot"], default=["squad", "hotpot"])
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--data-suffix", default="", help="Use files such as squad_n48.jsonl with --data-suffix _n48")
    parser.add_argument("--latent-settings", nargs="+", default=STAGES["latent"],
                        help="KV settings to run before D, e.g. B0 B2 B5 B10 B20")
    parser.add_argument("--control-settings", nargs="+", default=[],
                        help="Additional settings in a separate output stage, e.g. C Lps20")
    parser.add_argument("--stages", nargs="+", choices=("latent", "controls", "text"),
                        help="Run selected stages; defaults to latent, optional controls, then text")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--results", action="store_true", help="Read results only; do not load a model")
    args = parser.parse_args()
    if args.data_suffix and not args.data_suffix.replace("_", "").isalnum():
        parser.error("data suffix may contain letters, digits and underscores")
    if not args.latent_settings or len(set(args.latent_settings)) != len(args.latent_settings) or "D" in args.latent_settings:
        parser.error("latent settings must be unique; D belongs to the text stage")
    if (len(set(args.control_settings)) != len(args.control_settings) or
            set(args.control_settings) & (set(args.latent_settings) | {"D"})):
        parser.error("control settings must be unique and distinct from the original settings")
    args.settings_by_stage = {"latent": args.latent_settings}
    if args.control_settings:
        args.settings_by_stage["controls"] = args.control_settings
    args.settings_by_stage["text"] = STAGES["text"]
    args.stages = args.stages or list(args.settings_by_stage)
    if set(args.stages) - set(args.settings_by_stage):
        parser.error("controls stage requires --control-settings")
    root = args.out.resolve()
    for dataset in args.datasets:
        count = len(read_records(HERE / "data" / f"{dataset}{args.data_suffix}.jsonl"))
        if not 1 < args.n <= count:
            parser.error(f"{dataset} contains {count} cached items; choose 2 <= n <= {count}")
    write_report(args, root)
    if args.results:
        print(root / "summary.md")
        return 0

    env = offline_env(args.hf_home)
    failed = False
    for stage in args.stages:
        for dataset in args.datasets:
            out = root / dataset / stage
            settings = ",".join(args.settings_by_stage[stage])
            expected = {"model": args.model, "quant": args.quant, "datasets": dataset + args.data_suffix, "n": args.n,
                        "settings": settings, "thinking": 0, "terse": 1, "max_new_tokens": 160,
                        "temperature": 0.001, "allow_unknown": 1}
            failed |= run_job(out, expected, env) != 0
            write_report(args, root)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
