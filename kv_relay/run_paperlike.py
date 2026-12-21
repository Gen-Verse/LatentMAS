"""Run the same LatentMAS experiment matrix on a workstation or a job server."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "launch.py" if (ROOT / "launch.py").exists() else ROOT / "LatentMAS" / "launch.py"
CONFIG = ROOT / "kv_relay" / "runs" / "phase2" / "paper_like_server" / "config.json"
MODELS = {"local": "Qwen/Qwen3-0.6B", "server": "Qwen/Qwen3-4B"}
CASES = {
    "baseline": ("baseline", 0, False),
    "text_mas": ("text_mas", 0, False),
    "latent_m0": ("latent_mas", 0, False),
    "prompt_kv": ("latent_mas", 0, True),
    "latent_m10": ("latent_mas", 10, False),
    "latent_m40": ("latent_mas", 40, False),
}
CORE_CASES = list(CASES)
SENDER_MODES = {"prompt_kv_sender_omit": "omit", "prompt_kv_sender_closed": "closed"}
CASES.update({case: ("latent_mas", 0, True) for case in SENDER_MODES})


def print_table(headers, rows, output_format):
    if output_format == "markdown":
        print("| " + " | ".join(headers) + " |")
        print("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            print("| " + " | ".join(map(str, row)) + " |")
        print()
    else:
        print("\t".join(headers))
        for row in rows:
            print("\t".join(map(str, row)))


def collect_results(matrix, output, model_dir, samples):
    """Read finished native jobs; reject inconsistent prediction counts or datasets."""
    reference = None
    outcomes = {}
    headers = ["case", "seed", "correct/n", "seconds", "wall_seconds", "final_output_tokens",
               "total_output_tokens", "total_latent_steps", "immediate_think_close", "plan_feedback", "status"]
    rows = []
    for case, seed in matrix:
        job = output / f"{model_dir}_n{samples}_{case}" / f"seed-{seed}"
        if not (job / "DONE").exists():
            meta_path = job / "meta.json"
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                meta = {}
            status = "failed" if meta.get("returncode", 0) != 0 else "incomplete" if meta else "pending"
            partial = job / "preds.jsonl.partial"
            if partial.exists():
                with partial.open("rb") as stream:
                    recorded = sum(line.endswith(b"\n") for line in stream)
                status += f" ({recorded}/{samples} saved)"
            rows.append([case, seed, *(["-"] * 8), status])
            continue
        summary = json.loads((job / "summary.json").read_text(encoding="utf-8"))
        meta = json.loads((job / "meta.json").read_text(encoding="utf-8"))
        if "seconds" not in meta:
            rows.append([case, seed, *(["-"] * 8), "finalizing"])
            continue
        predictions = [json.loads(line) for line in (job / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
        questions = [(row["question"], row["gold"]) for row in predictions]
        correct = sum(bool(row["correct"]) for row in predictions)
        if len(predictions) != samples or correct != summary["correct"] or summary["max_samples"] != samples:
            raise ValueError(f"Inconsistent sample/accuracy count in {job}")
        if reference is None:
            reference = questions
        elif reference != questions:
            raise ValueError(f"Questions or gold answers differ in {job}")
        outcomes[case, seed] = [bool(row["correct"]) for row in predictions]
        final_role = predictions[0]["agents"][-1]["role"]
        token_stats = summary["token_stats"]
        final_tokens = token_stats[final_role]["output_tokens"]
        total_tokens = sum(role["output_tokens"] for role in token_stats.values())
        total_steps = sum(role["latent_steps"] for role in token_stats.values())
        final_outputs = [row["agents"][-1]["output"] for row in predictions]
        immediate_close = sum(output.lstrip().startswith("</think>") for output in final_outputs)
        plan_feedback = sum("original plan" in output.lower() and "feedback" in output.lower()
                            for output in final_outputs)
        rows.append([case, seed, f"{correct}/{samples}", f"{summary['total_time_sec']:.1f}",
                     f"{meta['seconds']:.1f}", final_tokens, total_tokens, total_steps,
                     immediate_close, plan_feedback, "done"])
    comparisons = [
        ("latent_m0", "prompt_kv"),
        ("prompt_kv", "latent_m10"),
        ("prompt_kv", "latent_m40"),
        ("latent_m0", "latent_m10"),
        ("latent_m0", "latent_m40"),
        ("latent_m10", "latent_m40"),
        ("prompt_kv", "prompt_kv_sender_omit"),
        ("prompt_kv", "prompt_kv_sender_closed"),
        ("baseline", "text_mas"),
    ]
    pair_rows = []
    for seed in sorted({seed for _, seed in matrix}):
        for before, after in comparisons:
            if (before, seed) in outcomes and (after, seed) in outcomes:
                pairs = list(zip(outcomes[before, seed], outcomes[after, seed]))
                improved = sum(not a and b for a, b in pairs)
                worsened = sum(a and not b for a, b in pairs)
                pair_rows.append([before, after, seed, improved, worsened, len(pairs)])
    return headers, rows, ["reference", "candidate", "seed", "improved", "worsened", "paired_n"], pair_rows


def show_results(matrix, output, model_dir, samples, output_format):
    headers, rows, pair_headers, pair_rows = collect_results(matrix, output, model_dir, samples)
    if output_format == "markdown":
        completed = sum(row[-1] == "done" for row in rows)
        print(f"# Kết quả LatentMAS — {model_dir.replace('--', '/')}")
        print(f"\nĐã hoàn thành {completed}/{len(matrix)} job, n = {samples} câu mỗi job. "
              "Bảng chỉ tính điểm từ predictions của job có DONE.\n")
    print_table(headers, rows, output_format)
    if output_format == "markdown":
        print("## Đối chiếu theo cặp trên cùng câu hỏi\n")
    print_table(pair_headers, pair_rows, output_format)
    if output_format == "markdown":
        print("Số token được repo đếm lại từ văn bản sinh. "
              "Thời gian phụ thuộc phần cứng và tùy chọn quản lý bộ nhớ của mỗi job. "
              "Các kết quả dùng để quan sát thực nghiệm theo từng seed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=MODELS, required=True)
    parser.add_argument("--model", help="Cached model ID (defaults to the profile's model)")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CORE_CASES)
    parser.add_argument("--out", type=Path, help="Output root; defaults to phase2/paper_like_<profile>/")
    parser.add_argument("--hf-home", type=Path, help="Existing HF cache; defaults to HF_HOME or local cached directory")
    parser.add_argument("--cuda-visible-devices", help="Override scheduler GPU visibility only when specified")
    parser.add_argument("--release-cuda-cache", action="store_true", help="Release unused GPU memory between batches")
    parser.add_argument("--continue-on-error", action="store_true", help="Run remaining independent jobs after a failure")
    parser.add_argument("--job-index", type=int, help="Zero-based index in the selected case/seed matrix")
    parser.add_argument("--format", choices=("tsv", "markdown"), default="tsv", help="Result table format")
    parser.add_argument("--report-file", type=Path, help="Write the result table directly as UTF-8")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list", action="store_true", help="Show native run.py commands")
    actions.add_argument("--check", action="store_true", help="Check the offline runtime environment")
    actions.add_argument("--run", action="store_true", help="Execute the selected jobs sequentially")
    actions.add_argument("--results", action="store_true", help="Read completed jobs and validate paired samples")
    args = parser.parse_args()
    if args.samples <= 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.cases)) != len(args.cases):
        parser.error("samples must be positive; seeds and cases must be unique")

    model = args.model or MODELS[args.profile]
    output = (args.out or ROOT / "kv_relay" / "runs" / "phase2" / f"paper_like_{args.profile}").resolve()
    hf_home = args.hf_home or os.environ.get("HF_HOME")
    local_cache = ROOT / ".latentmas_test" / "hf"
    if not hf_home and args.profile == "local" and local_cache.is_dir():
        hf_home = local_cache
    matrix = list(itertools.product(args.cases, args.seeds))
    index = args.job_index
    if index is None and os.environ.get("SLURM_ARRAY_TASK_ID"):
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if index is not None:
        if not 0 <= index < len(matrix):
            parser.error(f"job index must be between 0 and {len(matrix) - 1}")
        matrix = [matrix[index]]

    model_dir = model.replace("/", "--")
    if args.results:
        if args.report_file:
            with io.StringIO() as buffer, redirect_stdout(buffer):
                result = show_results(matrix, output, model_dir, args.samples, args.format)
                args.report_file.write_text(buffer.getvalue(), encoding="utf-8")
            return result
        return show_results(matrix, output, model_dir, args.samples, args.format)
    if args.report_file:
        parser.error("--report-file requires --results")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if set(config.get("sweep", {})) - {"seed"}:
        parser.error("The shared config can only sweep seed; use --cases and --seeds for the matrix")
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    failed = False
    for case, seed in matrix:
        method, steps, relay = CASES[case]
        overrides = {
            "name": f"{model_dir}_n{args.samples}_{case}",
            "model_name": model,
            "method": method,
            "max_samples": args.samples,
            "latent_steps": steps,
            "relay_kv_at_m0": relay,
            "machine.python": sys.executable,
            "machine.offline": "on",
            "machine.output_root": str(output),
        }
        if hf_home:
            overrides["machine.hf_home"] = str(Path(hf_home).resolve())
        if args.cuda_visible_devices is not None:
            overrides["machine.cuda_visible_devices"] = args.cuda_visible_devices
        if args.release_cuda_cache:
            overrides["extra.release_cuda_cache"] = True
        if case in SENDER_MODES:
            overrides["extra.sender_think_mode"] = SENDER_MODES[case]
        command = [sys.executable, "-B", "-X", "utf8", str(LAUNCHER), "--config", str(args.config.resolve())]
        for key, value in overrides.items():
            encoded = value if isinstance(value, str) else json.dumps(value)
            command.extend(["--set", f"{key}={encoded}"])
        command.extend(["--sweep", f"seed={seed}", "--job-index", "0", "--fail-fast"])
        if args.list:
            command.append("--list")
        elif args.check:
            command.append("--check")
        if args.run:
            job = output / f"{model_dir}_n{args.samples}_{case}" / f"seed-{seed}"
            if job.exists() and not (job / "DONE").exists():
                archive = job.parent / "attempts" / f"{job.name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
                shutil.copytree(job, archive)
                print(f"Archived incomplete attempt: {archive}", flush=True)
        print(f"[{case}, seed={seed}] {model}, n={args.samples}", flush=True)
        result = subprocess.run(command, cwd=LAUNCHER.parent, env=env)
        if result.returncode:
            failed = True
            if not args.continue_on_error or not args.run:
                return result.returncode
    if args.run:
        show_results(matrix, output, model_dir, args.samples, args.format)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
