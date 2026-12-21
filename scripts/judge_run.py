#!/usr/bin/env python
"""LLM judge for the asymmetric runs: is the model's answer equivalent to the gold answer?

    python scripts/judge_run.py results/<model>/<run-id> --judge-model Qwen/Qwen3-4B [--quant none|4bit] [--limit N]

Reads every asym_*/<command>/records.jsonl of a run, judges only the answers that exact match (EM) did not already accept,
writes <command>/judged.jsonl (every record + `judge` = 1/0/null) and one table per dataset: SUMMARY_JUDGE_<suite>_<dataset>.md
with EM, lenient match and judge-corrected accuracy (EM or judge) per setting.
The judge sees question, gold answers and the model's final answer only (not the database, not the setting).
A judge is itself an LLM: use a model at least as strong as the one being judged, and spot-check `judged.jsonl` (field `judge_raw`).
"""
import argparse, collections, json, os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "kv_relay"))

PROMPT = """You are a strict grader for question answering. Decide whether the system answer states the same answer as a reference answer.

Rules:
- CORRECT only if the system answer contains the key fact of a reference answer (same entity, number, date or concept). Different wording, extra words, or a longer sentence around the right fact are fine.
- INCORRECT if it names a different entity, number or concept, even a related, broader, narrower or plausible one; if it only lists many possibilities without committing; if it is vague; or if it says it does not know / is empty.
- Judge only against the reference; do not use your own knowledge of whether the system answer could also be true.

Examples:
Question: Who wrote Hamlet? Reference: William Shakespeare. System answer: Shakespeare wrote it in about 1600. -> CORRECT
Question: Which organisms do antibiotics not affect? Reference: fungi. System answer: eukaryotes -> INCORRECT
Question: In which year did the war end? Reference: 1945. System answer: 1944 -> INCORRECT
Question: What did the law reduce? Reference: pollution. System answer: It can affect the environment in many ways. -> INCORRECT

Question: {q}
Reference answer(s): {gold}
System answer: {pred}
Reply with exactly one word: CORRECT or INCORRECT."""


def load_judge(model_name, quant, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if quant in ("4bit", "nf4"):
        kw.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    else:
        kw["device_map"] = {"": 0} if device.startswith("cuda") else None
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    return tok, model


def judge_one(tok, model, rec, max_pred_chars=400):
    import torch
    pred = (rec.get("pred") or "").strip()[:max_pred_chars]
    if not pred:
        return 0, "(empty)"
    gold = " | ".join(rec["gold"]) if isinstance(rec["gold"], list) else str(rec["gold"])
    msgs = [{"role": "user", "content": PROMPT.format(q=rec["question"], gold=gold, pred=pred)}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=4, do_sample=False)
    raw = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    up = raw.upper()
    if up.startswith("INCORRECT"):
        return 0, raw
    if up.startswith("CORRECT"):
        return 1, raw
    return None, raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--judge-model", default="Qwen/Qwen3-4B", help="default Qwen3-4B")
    ap.add_argument("--quant", default="none", choices=["none", "4bit", "nf4"], help="judge precision (none = bf16, ~8 GB for 4B)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="judge at most N records per file (spot check)")
    ap.add_argument("--glob", default="asym_*/*/records.jsonl")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    files = sorted(args.run_dir.glob(args.glob))
    if not files:
        sys.exit(f"no records.jsonl under {args.run_dir}")
    tok, model = load_judge(args.judge_model, args.quant, args.device)
    t0 = time.time(); calls = 0
    allrecs = collections.defaultdict(list)           # (suite, dataset) -> records
    for f in files:
        outp = f.parent / "judged.jsonl"
        done = {}
        if outp.exists():                                # resume
            for l in open(outp, encoding="utf-8"):
                r = json.loads(l); done[(r["id"], r["setting"])] = r
        rows, todo = [], 0
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("error"):
                continue
            key = (r["id"], r["setting"])
            if key in done and "judge" in done[key]:
                r = done[key]
            elif r["em"] >= 1:
                r["judge"], r["judge_raw"] = 1, "(EM)"
            elif args.limit and todo >= args.limit:
                r["judge"], r["judge_raw"] = None, "(skipped: --limit)"
            else:
                r["judge"], r["judge_raw"] = judge_one(tok, model, r); todo += 1; calls += 1
            rows.append(r)
        with open(outp, "w", encoding="utf-8") as o:
            for r in rows:
                o.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{f.relative_to(args.run_dir)}: {len(rows)} records, {todo} judged  [{time.time()-t0:.0f}s]", flush=True)
        for r in rows:
            allrecs[(f.parent.parent.name, r["dataset"])].append(r)
    for (suite, ds), rows in allrecs.items():
        by = collections.OrderedDict()
        for r in rows:
            by.setdefault(r["setting"], []).append(r)
        L = [f"# LLM judge: {suite} / {ds}", "", f"Giám khảo: `{args.judge_model}` ({args.quant}); chỉ chấm các câu EM chưa đúng. Chạy lúc {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "| Setting | n | EM | EM hoặc giám khảo | Giám khảo thêm | chưa chấm |", "|---|---:|---:|---:|---:|---:|"]
        for st, rs in by.items():
            em = sum(r["em"] >= 1 for r in rs); ok = sum(r["judge"] == 1 for r in rs); un = sum(r["judge"] is None for r in rs)
            L.append(f"| {st} | {len(rs)} | {em} | {ok} | {ok-em} | {un} |")
        (args.run_dir / f"SUMMARY_JUDGE_{suite}_{ds}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"wrote SUMMARY_JUDGE_{suite}_{ds}.md")
    print(f"{calls} judge calls, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
