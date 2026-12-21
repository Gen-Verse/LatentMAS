"""Quét số bước latent m cho relay đầy đủ (Judger, GSM8K, non-thinking, greedy).
Mặc định giữ cấu hình 4B NF4 cũ. Dùng thư mục --out riêng cho mỗi cấu hình."""
import argparse, itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kv_attn_probe import Probe
import torch
from data import load_task
from models import _past_length
from utils import extract_gsm8k_answer, normalize_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--ms", default="10,20,80")
    ap.add_argument("--max_new", type=int, default=384)
    ap.add_argument("--out", help="Output directory (required when changing model or quantization)")
    a = ap.parse_args()
    try:
        ms = list(dict.fromkeys(int(x) for x in a.ms.split(",")))
    except ValueError:
        ap.error("--ms must contain comma-separated integers")
    if min(ms) < 0 or a.n < 1 or a.max_new < 1:
        ap.error("--ms must be nonnegative and --n / --max_new must be positive")
    legacy = (a.model, a.quant, a.max_new) == ("Qwen/Qwen3-4B", "nf4", 384)
    if a.out is None:
        if not legacy:
            ap.error("use a separate --out when changing --model, --quant, or --max_new")
        a.out = os.path.join(HERE, "runs", "phase2", "msweep_4b")
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    config = dict(model=a.model, quant=a.quant, max_new=a.max_new, task="gsm8k", split="test", thinking=False)
    manifest = os.path.join(a.out, "config.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            if json.load(f) != config:
                ap.error("--out already contains a different sweep configuration")
    else:
        if os.path.exists(jp) and not legacy:
            ap.error("cannot resume records without known configuration in this --out")
        with open(manifest, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    done = set()
    if os.path.exists(jp):
        with open(jp, encoding="utf-8") as f:
            done = {(d["idx"], d["m"]) for d in map(json.loads, f)}
    print(f"[config] {config}; n={a.n}; m={ms}; existing records={len(done)}", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    if len(items) != a.n:
        ap.error(f"requested {a.n} items, found {len(items)}")
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            for m in ms:
                if (i, m) in done:
                    continue
                t0 = time.time()
                past, seg, s = P.build(it["question"], m)
                T3 = _past_length(past)
                _, ids_j, _ = P.encode("judger", it["question"])
                out = P.greedy(past, ids_j, torch.ones(T3, dtype=torch.long, device=P.device), T3, a.max_new)
                text = P.tok.decode(out)
                pred = normalize_answer(extract_gsm8k_answer(text))
                w = text.split(); b = list(zip(w, w[1:]))
                rec = dict(idx=i, m=m, question=it["question"], gold=it["gold"], pred=pred, ok=bool(pred is not None and pred == normalize_answer(it["gold"])),
                           n=len(out), finished=len(out) < a.max_new, boxed="\\boxed{" in text, distinct=len(set(b)) / max(1, len(b)), text=text, secs=time.time() - t0)
                jl.write(json.dumps(rec, ensure_ascii=False) + "\n"); jl.flush()
                del past; torch.cuda.empty_cache()
                print(f"[q{i} m={m}] ok={int(rec['ok'])} pred={pred} gold={it['gold']} n={len(out)} distinct={rec['distinct']:.2f} {rec['secs']:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
