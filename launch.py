#!/usr/bin/env python3
"""Config-driven launcher for LatentMAS experiments. One file, standard library only (it never imports torch itself).

What it gives you
  * every tunable parameter in one place (`Experiment`), every machine-specific setting in another (`Machine`);
  * the same command works on any machine: cache/output paths, GPU selection, offline mode, dtype and the python
    interpreter come from `Machine` (env var, config file or --set), and `--check` reports what is wrong before a job starts;
  * sweeps and array jobs: each combination in SWEEP is one job, `--job-index N` (or the scheduler's array index) runs only job N;
  * every job gets its own folder with config.json, meta.json (host, GPU, package versions, git commit), stdout.log,
    summary.json and preds.jsonl, and a finished job is skipped on re-submission.

Precedence (later wins):  defaults below < env vars LATENTMAS_* (Machine only) < --preset < --config file < --set / --sweep

Typical use
  python launch.py --check                                     # environment report, runs nothing
  python launch.py --preset smoke                              # tiny end-to-end run to validate a new machine
  python launch.py --list --sweep latent_steps=0,10,40 --sweep seed=1,2,3      # show jobs + exact commands
  python launch.py --prefetch --set model_name=Qwen/Qwen3-4B --set task=gsm8k   # on a node WITH internet
  python launch.py --config exp.json --job-index $SLURM_ARRAY_TASK_ID          # job server: one array task = one job

Config file (JSON):  {"experiment": {...}, "machine": {...}, "sweep": {"latent_steps": [0, 10, 40]}}

Adding a method (nothing to change in this file)
  1. write methods/my_method.py and register it with @register_method (see methods/registry.py);
  2. run it with  --set method=my_method  and pass its own flags through `extra`:  --set extra.my_ratio=0.25
     (they are forwarded to run.py as --my_ratio 0.25); sweep them with  --sweep extra.my_ratio=0.1,0.25,0.5

Network note: with machine.offline = "auto" the launcher opens one TCP connection to huggingface.co:443 (no data sent) to
decide whether to run the job in HF offline mode. Set offline to "on" or "off" to skip that check.
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import itertools
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parent


# =====================================================================================================================
# 1. CONFIG  (edit the values here, or override them from the command line / a config file)
# =====================================================================================================================
@dataclass
class Machine:
    """Everything that differs between machines. Each field can also come from the env var named in ENV_OVERRIDES."""
    python: str = sys.executable              # interpreter that runs run.py (point it at the env that has torch/transformers)
    hf_home: Optional[str] = None             # model + dataset cache (HF_HOME). None = keep the environment's own value
    output_root: str = "outputs"              # relative paths are resolved against the repo
    offline: str = "auto"                     # "on" | "off" | "auto" (auto: on when huggingface.co is unreachable)
    cuda_visible_devices: Optional[str] = None  # e.g. "0" or "0,1". None = keep what the scheduler set
    min_free_gpu_gb: float = 0.0              # > 0: refuse to start a job if the first visible GPU has less free memory
    strict_versions: bool = False             # True: package versions outside requirements.txt are errors, not warnings


@dataclass
class Experiment:
    """One job = one run.py invocation. Field names equal the run.py flags, so a new run.py flag is a new field here
    (or simply an entry in `extra`). None / False fields are not passed."""
    name: str = "latentmas"                   # experiment name = sub-folder of output_root (launcher only)
    extra: Dict[str, Any] = field(default_factory=dict)   # flags of registered methods that are not fields below (launcher only)
    # what to run
    method: str = "latent_mas"                # any name registered in methods/ (baseline, text_mas, latent_mas, ...)
    model_name: str = "Qwen/Qwen3-4B"
    task: str = "gsm8k"
    prompt: str = "sequential"                # sequential | hierarchical
    split: str = "test"
    max_samples: int = -1                     # -1 = the whole split
    seed: int = 42
    # generation
    max_new_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    generate_bs: int = 20
    # latent method
    latent_steps: int = 10
    relay_kv_at_m0: bool = False
    latent_space_realign: bool = False
    think: bool = False
    text_mas_context_length: int = -1
    # hardware / precision
    device: str = "auto"                      # auto | cpu | cuda | cuda:N
    dtype: str = "auto"                       # auto | bfloat16 | float16 | float32
    # vLLM backend (optional)
    use_vllm: bool = False
    enable_prefix_caching: bool = False
    use_second_HF_model: bool = False
    device2: str = "cuda:1"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9


MACHINE = Machine()
EXPERIMENT = Experiment()
SWEEP: Dict[str, list] = {}                   # e.g. {"latent_steps": [0, 10, 40], "seed": [1, 2, 3]}  -> 9 jobs

PRESETS: Dict[str, Dict[str, Any]] = {
    # tiny end-to-end run (downloads/needs Qwen3-0.6B + GSM8K); use it to validate a new machine
    "smoke": {"experiment": {"name": "smoke", "method": "latent_mas", "model_name": "Qwen/Qwen3-0.6B", "task": "gsm8k",
                             "max_samples": 2, "generate_bs": 2, "max_new_tokens": 64, "latent_steps": 2}},
}

ENV_OVERRIDES = {                              # Machine field -> environment variable
    "python": "LATENTMAS_PYTHON", "hf_home": "LATENTMAS_HF_HOME", "output_root": "LATENTMAS_OUTPUT",
    "offline": "LATENTMAS_OFFLINE", "cuda_visible_devices": "LATENTMAS_CUDA_VISIBLE_DEVICES",
    "min_free_gpu_gb": "LATENTMAS_MIN_FREE_GPU_GB", "strict_versions": "LATENTMAS_STRICT_VERSIONS",
}
ARRAY_INDEX_ENV = ("JOB_INDEX", "SLURM_ARRAY_TASK_ID", "PBS_ARRAY_INDEX")   # tried in this order for --job-index
LAUNCHER_ONLY = {"name", "extra"}              # Experiment fields that are not run.py flags
VLLM_ONLY = {"enable_prefix_caching", "use_second_HF_model", "device2", "tensor_parallel_size", "gpu_memory_utilization"}  # only passed with use_vllm


# =====================================================================================================================
# 2. Config plumbing: typed overrides, config files, sweeps
# =====================================================================================================================
_HINTS = {"experiment": typing.get_type_hints(Experiment), "machine": typing.get_type_hints(Machine)}


def _base_type(tp):
    args = [a for a in typing.get_args(tp) if a is not type(None)]
    return args[0] if args else tp


def coerce(value: Any, tp) -> Any:
    """Turn a command-line string into the type of the field; non-strings (from JSON) pass through unchanged."""
    if not isinstance(value, str):
        return value
    if value.lower() in ("none", "null"):
        return None
    tp = _base_type(tp)
    if tp is bool:
        if value.lower() in ("1", "true", "yes", "on"):
            return True
        if value.lower() in ("0", "false", "no", "off"):
            return False
        raise SystemExit(f"cannot read '{value}' as a boolean")
    if tp is int:
        return int(value)
    if tp is float:
        return float(value)
    return value


def _unknown(kind: str, key: str) -> SystemExit:
    close = difflib.get_close_matches(key, list(_HINTS[kind]), n=3)
    return SystemExit(f"unknown {kind} setting '{key}'" + (f" (did you mean: {', '.join(close)}?)" if close else
                                                          f". Valid: {', '.join(_HINTS[kind])}"))


def assign(exp: Experiment, machine: Machine, key: str, value: Any) -> None:
    """key is  <experiment field> | extra.<name> | machine.<field>"""
    if key.startswith("machine."):
        name = key[len("machine."):]
        if name not in _HINTS["machine"]:
            raise _unknown("machine", name)
        setattr(machine, name, coerce(value, _HINTS["machine"][name]))
    elif key.startswith("extra."):
        exp.extra[key[len("extra."):]] = _json_or_str(value)
    else:
        if key not in _HINTS["experiment"] or key == "extra":
            raise _unknown("experiment", key)
        setattr(exp, key, coerce(value, _HINTS["experiment"][key]))


def _json_or_str(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def apply_dict(exp: Experiment, machine: Machine, sweep: Dict[str, list], d: Dict[str, Any]) -> None:
    for key in d:
        if key not in ("experiment", "machine", "sweep"):
            raise SystemExit(f"unknown top-level key '{key}' in config (use experiment / machine / sweep)")
    for k, v in d.get("experiment", {}).items():
        if k == "extra":
            exp.extra.update(v)
        else:
            assign(exp, machine, k, v)
    for k, v in d.get("machine", {}).items():
        assign(exp, machine, "machine." + k, v)
    for k, v in d.get("sweep", {}).items():
        sweep[k] = list(v)


def build_config(args) -> tuple[Experiment, Machine, Dict[str, list]]:
    exp, machine, sweep = dataclasses.replace(EXPERIMENT, extra=dict(EXPERIMENT.extra)), dataclasses.replace(MACHINE), dict(SWEEP)
    for fname, var in ENV_OVERRIDES.items():
        if os.environ.get(var) not in (None, ""):
            assign(exp, machine, "machine." + fname, os.environ[var])
    if args.preset:
        if args.preset not in PRESETS:
            raise SystemExit(f"unknown preset '{args.preset}'. Available: {', '.join(PRESETS)}")
        apply_dict(exp, machine, sweep, PRESETS[args.preset])
    if args.config:
        apply_dict(exp, machine, sweep, json.loads(Path(args.config).read_text(encoding="utf-8")))
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        assign(exp, machine, k.strip(), v)
    for item in args.sweep:
        if "=" not in item:
            raise SystemExit(f"--sweep expects KEY=V1,V2,..., got '{item}'")
        k, v = item.split("=", 1)
        sweep[k.strip()] = v.split(",")
    return exp, machine, sweep


@dataclass
class Job:
    index: int
    job_id: str
    exp: Experiment
    dir: Path


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def expand_jobs(exp: Experiment, machine: Machine, sweep: Dict[str, list]) -> List[Job]:
    keys = list(sweep)
    root = resolve_path(machine.output_root) / _slug(exp.name)
    jobs = []
    for i, combo in enumerate(itertools.product(*(sweep[k] for k in keys))):
        e = dataclasses.replace(exp, extra=dict(exp.extra))
        for k, v in zip(keys, combo):
            assign(e, machine, k, v)
        job_id = "__".join(f"{_slug(k.replace('extra.', ''))}-{_slug(str(v))}" for k, v in zip(keys, combo)) or "run"
        jobs.append(Job(i, job_id, e, root / job_id))
    return jobs


def resolve_path(p: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(p)))
    return path if path.is_absolute() else REPO / path


def _flag(name: str, v: Any) -> List[str]:
    opt = "--" + name
    if v is None or v is False:
        return []
    if v is True:
        return [opt]
    if isinstance(v, (list, tuple)):
        return [opt, *map(str, v)]
    return [opt, str(v)]


def command_for(job: Job, machine: Machine) -> List[str]:
    cmd = [machine.python, str(REPO / "run.py")]
    for f in fields(job.exp):
        if f.name in LAUNCHER_ONLY or (f.name in VLLM_ONLY and not job.exp.use_vllm):
            continue
        cmd += _flag(f.name, getattr(job.exp, f.name))
    for k, v in job.exp.extra.items():
        cmd += _flag(k, v)
    return cmd + ["--summary_json", str(job.dir / "summary.json"), "--save_preds", str(job.dir / "preds.jsonl")]


def shell_line(cmd: List[str]) -> str:
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def registered_methods() -> List[str]:
    """Method names found by scanning methods/*.py (no imports, so it works without torch)."""
    names: List[str] = []
    for p in sorted((REPO / "methods").glob("*.py")):
        if p.name != "registry.py":
            names += re.findall(r"register_method\(\s*[\"']([\w.-]+)[\"']", p.read_text(encoding="utf-8", errors="replace"))
    return names


# =====================================================================================================================
# 3. Machine handling: environment, probing, offline mode
# =====================================================================================================================
_PROBE = r'''
import json, sys, importlib.metadata as md
out = {"python": sys.version.split()[0], "executable": sys.executable, "packages": {}, "problems": [], "cuda": None}
for p in ("torch", "transformers", "datasets", "accelerate", "numpy", "tqdm", "vllm"):
    try:
        out["packages"][p] = md.version(p)
    except md.PackageNotFoundError:
        out["packages"][p] = None
try:
    from packaging.requirements import Requirement
    for line in open(sys.argv[1], encoding="utf-8"):
        line = line.split("#")[0].strip()
        if not line:
            continue
        r = Requirement(line)
        try:
            v = md.version(r.name)
        except md.PackageNotFoundError:
            out["problems"].append(f"{r.name} is not installed (requirements.txt: {line})")
            continue
        if r.specifier and not r.specifier.contains(v, prereleases=True):
            out["problems"].append(f"{r.name} {v} is outside requirements.txt ({line})")
except ImportError:
    out["problems"].append("package 'packaging' missing: could not check requirements.txt")
try:
    import torch
    if torch.cuda.is_available():
        devs = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            pr = torch.cuda.get_device_properties(i)
            devs.append({"name": pr.name, "cc": f"{pr.major}.{pr.minor}", "total_gb": round(total / 2**30, 1), "free_gb": round(free / 2**30, 1)})
        out["cuda"] = {"torch_cuda": torch.version.cuda, "devices": devs}
except Exception as e:
    out["problems"].append("importing torch failed: " + repr(e))
print("@@PROBE@@" + json.dumps(out))
'''


def hub_reachable(timeout: float = 3.0) -> bool:
    try:
        socket.create_connection(("huggingface.co", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def want_offline(machine: Machine) -> bool:
    if machine.offline == "on":
        return True
    if machine.offline == "off":
        return False
    if machine.offline == "auto":
        return not hub_reachable()
    raise SystemExit(f"machine.offline must be on, off or auto (got '{machine.offline}')")


def build_env(machine: Machine, offline: bool) -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if machine.hf_home:
        env["HF_HOME"] = str(resolve_path(machine.hf_home))
    if machine.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(machine.cuda_visible_devices)
    if offline:
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            env[var] = "1"
    return env


def probe(machine: Machine, env: Dict[str, str]) -> Dict[str, Any]:
    """Inspect the interpreter that will run the jobs (it may differ from the one running this launcher)."""
    try:
        r = subprocess.run([machine.python, "-c", _PROBE, str(REPO / "requirements.txt")], env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"problems": [f"cannot run '{machine.python}': {e}"], "packages": {}, "cuda": None}
    for line in r.stdout.splitlines():
        if line.startswith("@@PROBE@@"):
            return json.loads(line[len("@@PROBE@@"):])
    return {"problems": [f"probe failed (rc={r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}"], "packages": {}, "cuda": None}


def git_state() -> Dict[str, Any]:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return {"commit": run("rev-parse", "HEAD") or None, "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def disk_free_gb(path: Path) -> Optional[float]:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / 2**30, 1)
    except OSError:
        return None


def check_environment(machine: Machine, jobs: List[Job]) -> int:
    """Print a report; the return value is the number of blocking problems."""
    blocking = 0
    offline = want_offline(machine)
    env = build_env(machine, offline)
    info = probe(machine, env)
    print(f"host            {socket.gethostname()}  ({platform.system()} {platform.release()})")
    print(f"launcher python {sys.executable}")
    print(f"job python      {machine.python}  (python {info.get('python', '?')})")
    for pkg, ver in info.get("packages", {}).items():
        print(f"  {pkg:13s} {ver or '-'}")
    g = git_state()
    print(f"git             {g['branch']} {str(g['commit'])[:10]}{' (uncommitted changes)' if g['dirty'] else ''}")
    cuda = info.get("cuda")
    if cuda:
        for i, d in enumerate(cuda["devices"]):
            bf16 = "" if int(d["cc"].split(".")[0]) >= 8 else "  [no native bf16: emulated and slow; try --set dtype=float32 if memory allows]"
            print(f"gpu {i}          {d['name']}  cc {d['cc']}  {d['free_gb']}/{d['total_gb']} GiB free{bf16}")
    else:
        print("gpu             none visible (jobs run on CPU; set machine.cuda_visible_devices if this is unexpected)")
    out_root = resolve_path(machine.output_root)
    print(f"output_root     {out_root}  ({disk_free_gb(out_root)} GiB free)")
    hf = env.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    print(f"HF_HOME         {hf}  ({disk_free_gb(Path(hf))} GiB free)")
    print(f"offline mode    {'ON' if offline else 'off'}  (machine.offline={machine.offline})")
    known = registered_methods()
    for j in jobs[:1]:
        if known and j.exp.method not in known:
            print(f"PROBLEM  method '{j.exp.method}' is not registered (found: {', '.join(known)})")
            blocking += 1
    for msg in info.get("problems", []):
        is_version = " is outside requirements" in msg
        print(f"{'WARNING' if is_version and not machine.strict_versions else 'PROBLEM'}  {msg}")
        blocking += 0 if (is_version and not machine.strict_versions) else 1
    print("OK" if not blocking else f"{blocking} blocking problem(s)")
    return blocking


def prefetch(machine: Machine, jobs: List[Job]) -> int:
    """Download models and dataset splits into HF_HOME. Run it where there is internet; jobs can then run offline."""
    env = build_env(machine, offline=False)
    seen, rc = set(), 0
    for j in jobs:
        for kind, key in (("model", j.exp.model_name), ("task", (j.exp.task, j.exp.split))):
            if (kind, key) in seen:
                continue
            seen.add((kind, key))
            if kind == "model":
                code = "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))"
                argv = [key]
            else:
                code = ("import sys; sys.path.insert(0, sys.argv[1]); from data import load_task; "
                        "it = iter(load_task(sys.argv[2], sys.argv[3])); next(it); print('dataset ready')")
                argv = [str(REPO), key[0], key[1]]
            print(f"[prefetch] {kind}: {key}", flush=True)
            r = subprocess.run([machine.python, "-c", code, *argv], env=env)
            rc = rc or r.returncode
    return rc


# =====================================================================================================================
# 4. Running jobs
# =====================================================================================================================
def _stream(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            log.write(line)
            log.flush()
            try:
                sys.stdout.write(line)
            except UnicodeEncodeError:
                sys.stdout.write(line.encode(sys.stdout.encoding or "ascii", "replace").decode(sys.stdout.encoding or "ascii"))
            sys.stdout.flush()
        return p.wait()


def run_job(job: Job, machine: Machine, env: Dict[str, str], info: Dict[str, Any], force: bool) -> str:
    """Returns 'done', 'skipped' or 'failed'."""
    cfg = {"experiment": dataclasses.asdict(job.exp), "machine": dataclasses.asdict(machine)}
    done, cfg_path = job.dir / "DONE", job.dir / "config.json"
    if done.exists() and not force:
        same = cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8")).get("experiment") == cfg["experiment"]
        if same:
            print(f"[job {job.index}] {job.job_id}: already finished, skipping (use --force to rerun)")
            return "skipped"
        print(f"[job {job.index}] {job.job_id}: ERROR the folder holds a finished run with a DIFFERENT config; "
              f"change experiment.name or use --force", file=sys.stderr)
        return "failed"
    if machine.min_free_gpu_gb > 0:
        devs = (info.get("cuda") or {}).get("devices") or []
        if not devs or devs[0]["free_gb"] < machine.min_free_gpu_gb:
            have = devs[0]["free_gb"] if devs else "no GPU"
            print(f"[job {job.index}] {job.job_id}: ERROR needs {machine.min_free_gpu_gb} GiB free on GPU 0, found {have}", file=sys.stderr)
            return "failed"
    job.dir.mkdir(parents=True, exist_ok=True)
    if done.exists():
        done.unlink()
    cmd = command_for(job, machine)
    cfg["command"] = cmd
    cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"host": socket.gethostname(), "platform": platform.platform(), "git": git_state(), "probe": info,
            "env": {k: env[k] for k in ("HF_HOME", "HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES") if k in env},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (job.dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[job {job.index}] {job.job_id}\n  $ {shell_line(cmd)}\n  -> {job.dir}", flush=True)
    t0 = time.time()
    rc = _stream(cmd, env, job.dir / "stdout.log")
    summary_path = job.dir / "summary.json"
    meta.update(returncode=rc, seconds=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if rc == 0 and summary_path.exists():
        meta["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    (job.dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    if rc == 0 and summary_path.exists():
        done.write_text(meta["finished"], encoding="utf-8")
        s = meta["summary"]
        print(f"[job {job.index}] done in {meta['seconds']}s: accuracy={s.get('accuracy')} ({s.get('correct')}/{s.get('max_samples')})")
        return "done"
    print(f"[job {job.index}] FAILED (rc={rc}); see {job.dir / 'stdout.log'}", file=sys.stderr)
    return "failed"


# =====================================================================================================================
# 5. CLI
# =====================================================================================================================
def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Config-driven launcher for LatentMAS experiments.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Typical use")[1].split("Config file")[0])
    ap.add_argument("--config", help="JSON file: {experiment: {...}, machine: {...}, sweep: {...}}")
    ap.add_argument("--preset", help=f"named config overlay ({', '.join(PRESETS)})")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="experiment field, extra.NAME or machine.FIELD (repeatable)")
    ap.add_argument("--sweep", action="append", default=[], metavar="KEY=V1,V2",
                    help="cartesian sweep over values; each combination is one job (repeatable)")
    ap.add_argument("--list", action="store_true", help="show the jobs and their exact commands, run nothing")
    ap.add_argument("--check", action="store_true", help="report the environment (python, packages, GPU, paths), run nothing")
    ap.add_argument("--prefetch", action="store_true", help="download the models/datasets of the selected jobs, run nothing")
    ap.add_argument("--job-index", type=int, default=None,
                    help=f"run only this job; defaults to the first of {'/'.join(ARRAY_INDEX_ENV)} that is set")
    ap.add_argument("--index-base", type=int, default=0, help="subtract this from the scheduler's array index (1 for SGE/LSF)")
    ap.add_argument("--force", action="store_true", help="rerun jobs that already finished")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failed job")
    args = ap.parse_args(argv)

    exp, machine, sweep = build_config(args)
    if not exp.model_name:
        raise SystemExit("experiment.model_name is empty")
    jobs = expand_jobs(exp, machine, sweep)
    known = registered_methods()
    for j in jobs:
        if known and j.exp.method not in known:
            raise SystemExit(f"method '{j.exp.method}' is not registered (found: {', '.join(known)}). "
                             f"Register it with @register_method in methods/ first.")

    index = args.job_index
    if index is None:
        for var in ARRAY_INDEX_ENV:
            if os.environ.get(var, "").strip().isdigit():
                index = int(os.environ[var]) - args.index_base
                break
    if index is not None:
        if not 0 <= index < len(jobs):
            raise SystemExit(f"job index {index} is out of range: this config has {len(jobs)} job(s) (0..{len(jobs) - 1})")
        jobs = [jobs[index]]

    if args.list:
        print(f"{len(jobs)} job(s)")
        for j in jobs:
            print(f"[{j.index}] {j.job_id}  ->  {j.dir}\n    {shell_line(command_for(j, machine))}")
        return 0
    if args.check:
        return 1 if check_environment(machine, jobs) else 0
    if args.prefetch:
        return prefetch(machine, jobs)

    offline = want_offline(machine)
    env = build_env(machine, offline)
    info = probe(machine, env)
    blocking = [m for m in info.get("problems", []) if machine.strict_versions or " is outside requirements" not in m]
    if blocking:
        for m in blocking:
            print(f"PROBLEM  {m}", file=sys.stderr)
        raise SystemExit("environment check failed (run --check for the full report)")
    print(f"{len(jobs)} job(s); offline={'on' if offline else 'off'}; python={machine.python}", flush=True)
    results: List[str] = []
    for j in jobs:
        results.append(run_job(j, machine, env, info, args.force))
        if results[-1] == "failed" and args.fail_fast:
            break
    print("summary: " + ", ".join(f"{r}={results.count(r)}" for r in ("done", "skipped", "failed")))
    return 1 if "failed" in results else 0


if __name__ == "__main__":
    sys.exit(main())
