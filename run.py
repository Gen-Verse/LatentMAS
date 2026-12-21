import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

from tqdm import tqdm

from data import TASKS, load_task
from methods.registry import METHODS, discover
from models import ModelWrapper
from utils import auto_device, set_seed
import time


def evaluate(preds: List[Dict]) -> Tuple[float, int]:
    total = len(preds)
    correct = sum(1 for p in preds if p.get("correct", False))
    acc = correct / total if total > 0 else 0.0
    return acc, correct


def prediction_record(res: Dict) -> Dict:
    record = {k: res.get(k) for k in ("question", "gold", "prediction", "correct")}
    record["agents"] = [
        {k: a.get(k) for k in ("name", "role", "latent_steps", "output")} for a in res.get("agents", [])
    ]
    return record


# Main processing function for each batch
def process_batch(
    method,
    batch: List[Dict],
    processed: int,
    preds: List[Dict],
    progress,
    max_samples: int,
    args: argparse.Namespace,
) -> Tuple[int, List[Dict]]:
    remaining = max_samples - processed
    if remaining <= 0:
        return processed, preds
    current_batch = batch[:remaining]
    if args.use_vllm and hasattr(method, "run_batch_vllm"):
        results = method.run_batch_vllm(current_batch)
    else:
        results = method.run_batch(current_batch)
    if len(results) > remaining:
        results = results[:remaining]
    batch_start = processed
    for offset, res in enumerate(results):
        preds.append(res)
        problem_idx = batch_start + offset + 1
        print(f"\n==================== Problem #{problem_idx} ====================")
        print("Question:")
        print(res.get("question", "").strip())
        agents = res.get("agents", [])
        for a in agents:
            name = a.get("name", "Agent")
            role = a.get("role", "")
            agent_header = f"----- Agent: {name} ({role}) -----"
            print(agent_header)
            agent_input = a.get("input", "").rstrip()
            agent_output = a.get("output", "").rstrip()
            latent_steps = a.get("latent_steps", None)
            print("[To Tokenize]")
            print(agent_input)
            if latent_steps is not None:
                print("[Latent Steps]")
                print(latent_steps)
            print("[Output]")
            print(agent_output)
            print("----------------------------------------------")
        print(f"Result: Pred={res.get('prediction')} | Gold={res.get('gold')} | OK={res.get('correct')}")

    processed += len(results)
    partial_preds = getattr(args, "partial_preds", None)
    if partial_preds:
        with open(partial_preds, "a", encoding="utf-8") as f:
            for res in results:
                f.write(json.dumps(prediction_record(res), ensure_ascii=False) + "\n")
    if progress is not None:
        progress.update(len(results))
    if getattr(args, "release_cuda_cache", False):
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return processed, preds


def main(argv=None):
    # avoid UnicodeEncodeError when printing model outputs on consoles that are not UTF-8 (e.g. cp1252 on Windows)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    discover()  # imports every module in methods/ so that all @register_method calls have run
    parser = argparse.ArgumentParser()

    # core args for experiments
    parser.add_argument("--method", choices=sorted(METHODS), required=True,
                        help="Which method to run: " + "; ".join(f"'{n}' = {s.description or n}" for n, s in sorted(METHODS.items())))
    parser.add_argument("--model_name", type=str, required=True,
                        help="HF model id to use (e.g. 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-4B', 'Qwen/Qwen3-8B', 'Qwen/Qwen3-14B').")
    parser.add_argument("--max_samples", type=int, default=-1, help="Number of questions to evaluate; set -1 to use all samples.")
    parser.add_argument("--task", choices=sorted(TASKS), default="gsm8k",
                        help="Dataset/task to evaluate. Controls which loader is used.")
    parser.add_argument("--prompt", type=str, choices=["sequential", "hierarchical"], default="sequential", help="Multi-agent system architecture: 'sequential' or 'hierarchical'.")

    # other args
    parser.add_argument("--device", type=str, default="auto", help="'auto' = cuda if available, else cpu; or e.g. 'cpu', 'cuda:1'.")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--latent_steps", type=int, default=10,
                        help="Number of latent steps for LatentMAS (paper explores 0-80). NOTE: with 0 the Judger ignores the "
                             "KV of earlier agents unless --relay_kv_at_m0 is given.")
    parser.add_argument("--relay_kv_at_m0", action="store_true",
                        help="Pass the previous agents' KV to the Judger even when --latent_steps 0 (KV relay without latent thoughts).")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--generate_bs", type=int, default=20, help="Batch size for generation")
    parser.add_argument("--text_mas_context_length", type=int, default=-1, help="TextMAS context length limit")
    parser.add_argument("--think", action="store_true", help="Manually add think token in the prompt for LatentMAS")
    parser.add_argument("--sender_think_mode", choices=["inherit", "omit", "closed"], default="inherit",
                        help="LatentMAS sender prompt suffix; independent of the Judger's --think flag.")
    parser.add_argument("--latent_space_realign", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto",
                        help="Weights dtype. 'auto' = bfloat16 if CUDA is available else float32 (upstream behaviour).")
    parser.add_argument("--release_cuda_cache", action="store_true",
                        help="Release unused CUDA allocator blocks after each batch on memory-constrained machines.")

    # optional result files (everything is also printed to stdout as before)
    parser.add_argument("--summary_json", type=str, default=None, help="Also write the final summary dict to this file.")
    parser.add_argument("--save_preds", type=str, default=None,
                        help="Write one JSON line per sample (question, gold, prediction, correct, per-agent outputs) to this file.")

    # vLLM support
    parser.add_argument("--use_vllm", action="store_true", help="Use vLLM backend for generation")
    parser.add_argument("--enable_prefix_caching", action="store_true", help="Enable prefix caching in vLLM for latent_mas")
    parser.add_argument("--use_second_HF_model", action="store_true", help="Use a second HF model for latent generation in latent_mas")
    parser.add_argument("--device2", type=str, default="cuda:1")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="How many GPUs vLLM should shard the model across")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="Target GPU memory utilization for vLLM")

    # flags that only a registered method needs
    for spec in METHODS.values():
        if spec.add_args is not None:
            spec.add_args(parser)

    args = parser.parse_args(argv)
    args.partial_preds = args.save_preds + ".partial" if args.save_preds else None
    if args.partial_preds:
        with open(args.partial_preds, "w", encoding="utf-8"):
            pass
    
    if args.method == "latent_mas" and args.use_vllm:
        args.use_second_HF_model = True 
        args.enable_prefix_caching = True
    
    set_seed(args.seed)
    device = auto_device(args.device)
    model = ModelWrapper(args.model_name, device, use_vllm=args.use_vllm, args=args)
    
    start_time = time.time()

    # method selection (see methods/registry.py)
    method = METHODS[args.method].build(model, args)

    preds: List[Dict] = []
    processed = 0
    batch: List[Dict] = []

    # dataset loading (see TASKS in data.py)
    dataset_iter = load_task(args.task, split=args.split)

    if args.max_samples == -1:
        dataset_iter = list(dataset_iter)  
        args.max_samples = len(dataset_iter)

    progress = tqdm(total=args.max_samples)

    for item in dataset_iter:
        if processed >= args.max_samples:
            break
        batch.append(item)
        if len(batch) == args.generate_bs or processed + len(batch) == args.max_samples:
            processed, preds = process_batch(
                method,
                batch,
                processed,
                preds,
                progress,
                args.max_samples,
                args,
            )
            batch = []
            if processed >= args.max_samples:
                break

    if batch and processed < args.max_samples:
        processed, preds = process_batch(
            method,
            batch,
            processed,
            preds,
            progress,
            max_samples=args.max_samples,
            args=args,
        )
    progress.close()
    
    total_time = time.time() - start_time

    acc, correct = evaluate(preds)

    # token accounting per agent role (paper reports tokens; upstream run.py did not count them).
    # input = prompt tokens of the agent's own message; output = decoded tokens (latent agents decode none,
    # their cost is `latent_steps` extra forward passes per sample).
    token_stats: Dict[str, Dict[str, int]] = {}
    tokenizer = getattr(model, "tokenizer", None)
    for res in preds:
        for a in res.get("agents", []):
            role = a.get("role", "agent")
            st = token_stats.setdefault(role, {"input_tokens": 0, "output_tokens": 0, "latent_steps": 0})
            st["input_tokens"] += len(a.get("input_ids", []))
            if tokenizer is not None and a.get("output"):
                st["output_tokens"] += len(tokenizer(a["output"], add_special_tokens=False)["input_ids"])
            st["latent_steps"] += int(a.get("latent_steps") or 0)

    summary = {
        "method": args.method,
        "model": args.model_name,
        "split": args.split,
        "seed": args.seed,
        "max_samples": args.max_samples,
        "accuracy": acc,
        "correct": correct,
        "total_time_sec": round(total_time, 4),
        "time_per_sample_sec": round(total_time / args.max_samples, 4),
        "token_stats": token_stats,
    }
    if args.save_preds:
        os.replace(args.partial_preds, args.save_preds)
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    # Load results in JSON format
    print(json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
