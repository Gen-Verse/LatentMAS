#!/usr/bin/env python
"""Run the KV-relay study's experiment suites on any Qwen3 model (e.g. 8B / 14B on a server GPU).

    python scripts/run_suite.py --model Qwen/Qwen3-8B --list                                  # print the commands only
    python scripts/run_suite.py --model Qwen/Qwen3-8B --suite asym_public --smoke --run       # 2 items per command; goes to results/_smoke/
    python scripts/run_suite.py --model Qwen/Qwen3-8B --suite all --run                       # new run, id = timestamp
    python scripts/run_suite.py --model Qwen/Qwen3-8B --suite all --run --run-id 8b_full      # named run; re-running the same id resumes it
    python scripts/run_suite.py --model Qwen/Qwen3-8B --run-id 8b_full --index 3 --run        # one command only (SLURM array)

Layout of the results (one folder per run, never overwritten by another run):
    results/<model>_<bf16|nf4>/<run-id>/
        manifest.json                 model, quant, git commit, arguments, status of every command
        <suite>/<command>/            records.jsonl / summary.json / ... written by the experiment itself
        <suite>/<command>/analysis.md exact + lenient match and agreement with B0 (asymmetric suites)
        <suite>/<command>.log         stdout+stderr of the command
        <suite>/<command>/DONE        written when the command finished; finished commands are skipped on re-run
    results/INDEX.md                  list of all runs (regenerated after every command)
Observation only: n = 16-100, one seed (h6: 3), no statistical tests.
"""
import argparse, itertools, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "kv_relay"
RESULTS = REPO / "results"
PY = sys.executable

ASYM_COMMON = ["--temperature", "0.001", "--allow_unknown", "1", "--terse", "1"]
# A=database visible, C=question only, D=text relay, B<m>=prompt KV + m latent steps, E=KV of another item (derangement control),
# Lps=latent only (prompt masked), Kdb=only database tokens kept, Kqi=everything except database tokens.
# Order = priority: latent relay first, then its controls, then the references.  (4B study: B0 = B2 = B5 = B10 = B20, so B2/B5/B20 are only in --profile full)
CORE_PUBLIC = "B0,B10,B40,Lps40,E40,Kdb0,C,D,A"
FULL_PUBLIC = "B0,B2,B5,B10,B20,B40,B80,Lps40,E40,Kdb0,Kdb10,Kqi0,C,D,A"
CORE_SYNTH = "B0,B10,B40,B80,Lps40,E40,Kdb0,C,D,A"
FULL_SYNTH = "B0,B10,B40,B80,Lps40,E40,Kdb0,Kdb40,Kqi0,C,D,A"
CORE_THINK = "B0,B10,C,D"
FULL_THINK = "B0,B10,Kdb0,C,D"
CORE_CASES = ["prompt_kv", "prompt_kv_sender_omit", "latent_m10", "latent_m40", "baseline", "text_mas", "prompt_kv_sender_closed"]
FULL_CASES = ["prompt_kv", "prompt_kv_sender_omit", "latent_m10", "latent_m40", "latent_m0", "baseline", "text_mas", "prompt_kv_sender_closed"]


def model_tag(model, quant):
    return f"{model.replace('/', '--')}_{'nf4' if quant in ('4bit', 'nf4') else 'bf16'}"



def ensure_data(args, run):
    """squad_n<N> / hotpot_n<N> (and the synthetic sets) are built once from the public datasets; deterministic (seed 7, prefix-stable)."""
    need = []
    for stem, which, n in (("squad_n%d", "squad,hotpot", args.size), ("eq_linear_n%d", "eq_linear,eq_compose,reg_lookup", args.synth_size)):
        first = which.split(",")[0]
        if not (HERE / "data" / f"{first}_n{n}.jsonl").exists():
            need.append(["prep_asym_data.py", "--n", str(n), "--which", which, "--suffix", f"_n{n}"])
    for argv in need:
        print("    data:", " ".join(argv), "(needs network or the HF datasets cache)", flush=True)
        if run:
            subprocess.run([PY, "-X", "utf8", *argv], cwd=HERE, check=True, env={**os.environ, "PYTHONUTF8": "1"})


def build(args, run_dir):
    size = 2 if args.smoke else args.size
    n_syn = 2 if args.smoke else args.synth_size
    n_thk = 2 if args.smoke else args.think_n
    n_g = 2 if args.smoke else 30
    shards = 1 if args.smoke else max(1, args.shards)
    core = args.profile == "core"
    pub = args.settings or (CORE_PUBLIC if core else FULL_PUBLIC)
    thk = CORE_THINK if core else FULL_THINK
    syn = CORE_SYNTH if core else FULL_SYNTH
    q_asym = ["--quant", "4bit" if args.quant in ("4bit", "nf4") else "none"]
    q_phase = ["--quant", "nf4" if args.quant in ("4bit", "nf4") else "none"]
    jobs = []

    def add(suite, name, argv, **kw):
        jobs.append(dict(suite=suite, name=name, argv=[PY, "-X", "utf8", *argv], out=run_dir / suite / name, **kw))

    def asym(suite, label, ds, total, settings, thinking, max_new):
        chunk = -(-total // shards)
        for part in range(shards):
            off, n = part * chunk, min(chunk, total - part * chunk)
            if n <= 0:
                break
            name = label if shards == 1 else f"{label}_part{part:02d}"
            add(suite, name, ["run_asym.py", "--model", args.model, *q_asym, "--device", args.device, "--thinking", str(thinking),
                              "--max_new_tokens", str(max_new), *ASYM_COMMON, "--datasets", ds, "--offset", str(off), "--n", str(n),
                              "--settings", settings, "--out", "{out}"], asym=True, group=label)

    # order = priority: latent relay on real text, synthetic, GSM8K latent sweep, paper-like pipeline (thinking-tag failure), thinking-mode runs last (slowest)
    for stem in ("squad", "hotpot"):
        ds = f"{stem}_n{args.size}"
        asym("asym_public", ds, ds, size, pub, 0, 160)
    asym("asym_synth", "synthetic", f"eq_linear_n{args.synth_size},eq_compose_n{args.synth_size},reg_lookup_n{args.synth_size}", n_syn, syn, 0, 160)
    add("gsm8k", "msweep_core", ["kv_phase2.py", "--model", args.model, *q_phase, "--n", str(n_g), "--max_new", "384", "--out", "{out}"])
    add("gsm8k", "msweep_ext", ["kv_phase2_msweep.py", "--model", args.model, *q_phase, "--n", str(n_g), "--ms", "10,20,80", "--out", "{out}"])
    hf = ["--hf-home", args.hf_home] if args.hf_home else []
    cases = CORE_CASES if core else FULL_CASES
    seeds = ["1"] if args.smoke else [str(s) for s in args.seeds]
    for seed, case in itertools.product(seeds, cases):          # seed 1 for every case first, then seed 2, 3
        add("h6_paperlike", f"{case}_seed{seed}",
            ["run_paperlike.py", "--profile", "server", "--model", args.model, *hf, "--samples", str(args.gsm_n if not args.smoke else 2), "--seeds", seed,
             "--cases", case, "--out", "{out}", "--run"])
    for stem in ("squad", "hotpot"):
        ds = f"{stem}_n{args.size}"
        asym("asym_thinking", ds, ds, n_thk, thk, 1, 1536)
    if args.suite == "asym":
        jobs = [j for j in jobs if j["suite"] in ("asym_public", "asym_synth")]
    elif args.suite != "all":
        jobs = [j for j in jobs if j["suite"] == args.suite]
    return jobs


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def update_manifest(run_dir, args, run_id, jobs, status):
    m = dict(run_id=run_id, model=args.model, quant=args.quant, smoke=args.smoke, git_commit=git_commit(),
             created=status.get("_created"), updated=time.strftime("%Y-%m-%d %H:%M:%S"), cmdline=" ".join(sys.argv),
             commands={f"{j['suite']}/{j['name']}": ("done" if (j["out"] / "DONE").exists() else status.get(f"{j['suite']}/{j['name']}", "pending")) for j in jobs})
    (run_dir / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")


def update_index():
    lines = ["# Kết quả các lần chạy\n", "Mỗi dòng là một run (`results/<model>/<run-id>/`). Chi tiết ở `manifest.json` của run.\n",
             "| Model | Run | Cập nhật | Xong / tổng lệnh | Commit |", "|---|---|---|---|---|"]
    for mf in sorted(RESULTS.glob("*/*/manifest.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        cmds = m["commands"]; done = sum(v == "done" for v in cmds.values())
        lines.append(f"| {mf.parent.parent.name} | {mf.parent.name} | {m['updated']} | {done}/{len(cmds)} | {m['git_commit']} |")
    (RESULTS / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyse(job):
    rec = job["out"] / "records.jsonl"
    if job.get("asym") and rec.exists():
        subprocess.run([PY, "-X", "utf8", "followup_analysis.py", job["name"], str(job["out"] / "analysis.md"), os.path.relpath(rec, HERE).replace(os.sep, "/"), "--ref", "B0"],
                       cwd=HERE, env={**os.environ, "PYTHONUTF8": "1"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-8B, Qwen/Qwen3-14B")
    ap.add_argument("--quant", default="none", choices=["none", "4bit", "nf4"], help="none = bf16 (about 2 GB per 1B parameters)")
    ap.add_argument("--suite", choices=["asym", "all", "asym_public", "asym_synth", "asym_thinking", "gsm8k", "h6_paperlike"], default="asym",
                    help="asym = SQuAD + HotpotQA + synthetic (default); all = also gsm8k, h6_paperlike, asym_thinking")
    ap.add_argument("--run-id", help="name of the run folder; default = timestamp. Re-using an id resumes that run (needed for SLURM arrays)")
    ap.add_argument("--size", type=int, default=512, help="items per SQuAD / HotpotQA set (data/<set>_n<size>.jsonl is built if missing)")
    ap.add_argument("--synth-size", type=int, default=512, help="items in each synthetic set (eq_linear, eq_compose, reg_lookup)")
    ap.add_argument("--think-n", type=int, default=30, help="items per thinking run (slow: minutes per item)")
    ap.add_argument("--gsm-n", type=int, default=30, help="GSM8K items for the h6 / paper-like suite")
    ap.add_argument("--profile", choices=["core", "full"], default="core", help="core = the settings that carry the conclusions, latent first (9 for asym); full = adds B2/B5/B20/B80/Kdb10/Kqi0 for completeness")
    ap.add_argument("--settings", help="override the asym_public settings, comma separated")
    ap.add_argument("--shards", type=int, default=1, help="split every asym command into K independent parts (offset/n) so a cluster can run them in parallel")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hf-home", help="HF cache holding the model (offline clusters)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="seeds for the paper-like (h6) suite")
    ap.add_argument("--smoke", action="store_true", help="2 items per command, results go to results/_smoke/")
    ap.add_argument("--index", type=int, help="run only the i-th command (0-based) of the selected list")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M")
    base = RESULTS / ("_smoke" if args.smoke else "") / model_tag(args.model, args.quant)
    run_dir = base / run_id
    all_jobs = build(args, run_dir)
    jobs = [all_jobs[args.index]] if args.index is not None else all_jobs
    env = {**os.environ, "PYTHONUTF8": "1"}
    if args.hf_home:
        env["HF_HOME"] = args.hf_home
    if not args.smoke:
        ensure_data(args, args.run)
    status = {}
    mf = run_dir / "manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text(encoding="utf-8")); status = dict(old["commands"]); status["_created"] = old.get("created")
    status.setdefault("_created", time.strftime("%Y-%m-%d %H:%M:%S"))
    if args.run:
        run_dir.mkdir(parents=True, exist_ok=True)
        update_manifest(run_dir, args, run_id, all_jobs, status)
    rc_all = 0
    for i, j in enumerate(jobs):
        key = f"{j['suite']}/{j['name']}"
        argv = [a.replace("{out}", str(j["out"])) for a in j["argv"]]
        print(f"[{i if args.index is None else args.index}] {key}\n    cd {HERE} && " + " ".join(argv), flush=True)
        if not args.run:
            continue
        if (j["out"] / "DONE").exists():
            print("    skip (DONE)"); status[key] = "done"; continue
        j["out"].mkdir(parents=True, exist_ok=True)
        status[key] = "running"; update_manifest(run_dir, args, run_id, all_jobs, status)
        t0 = time.time()
        with open(j["out"].parent / f"{j['name']}.log", "w", encoding="utf-8") as lf:
            rc = subprocess.run(argv, cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f"    rc={rc} {time.time()-t0:.0f}s", flush=True)
        if rc == 0:
            (j["out"] / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + f" {time.time()-t0:.0f}s\n"); status[key] = "done"; analyse(j)
        else:
            status[key] = f"failed rc={rc}"; rc_all = rc
        update_manifest(run_dir, args, run_id, all_jobs, status)
        if not args.smoke:
            update_index()
        if rc != 0 and not args.continue_on_error:
            sys.exit(rc)
    print(f"\nrun folder: {run_dir}")
    sys.exit(rc_all)


if __name__ == "__main__":
    main()
