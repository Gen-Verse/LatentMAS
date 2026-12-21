"""
Phase-2 probe of the KV relay on gsm8k (Qwen3-4B nf4): end-to-end accuracy, prune curves, K/V-norm diagnostic, mask transfer.
Builds on kv_attn_probe.Probe (the repo's sequential pipeline planner -> critic -> refiner -> judger; same cache layout, same ablation = attention mask,
RoPE positions kept).  Observation only: n is small, so read the per-question logs, not p-values.

Per question (receiver = judger unless stated):
  P1  end-to-end answer (greedy, up to --max_new tokens) under six conditions
        solo        judger prompt alone, no cache at all                       (no relay)
        m0          relay of the three agents' PROMPTS only, no latent step     (what is left when m = 0)
        full        the normal relay with m latent steps                        (LatentMAS default)
        cutZ        full cache, all latent slots (Z_P, Z_C, Z_R) masked         (prompt KV kept, latents ignored)
        cutZP       full cache, only the planner's latents masked
        keepZP<k>   only the k most attended planner latents kept (rest of Z_P masked)   (a first look at compression)
      score = normalised last \\boxed{} (or last number) == gold, as the repo does; also: finished?, has \\boxed?, distinct-bigram ratio (low = looping/echo).
  P2  prune curves: cut the k most attended / largest-||K|| / random planner latents, k in KS -> KL(full||cut) on the first --resp_len response tokens (teacher forced)
  P3  K / V norm per cache slot (mean over layers and KV heads): are the slots that matter outliers?
  P4  mask transfer (k = 4): cut top-4 of (own attention) / (previous question's attention) / (critic's attention on the same question) / random
Writes <out>/records.jsonl (one line per question, resumable).
"""
import argparse, itertools, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kv_attn_probe import Probe, kl_and_flip, attn_profile, gini, spearman, mean   # also puts the LatentMAS repo on sys.path

import numpy as np
import torch
from transformers import DynamicCache
from data import load_task
from models import _past_length
from utils import extract_gsm8k_answer, normalize_answer

KS = [1, 2, 4, 8, 16, 40]


def distinct_ratio(text):
    w = text.split()
    b = list(zip(w, w[1:]))
    return len(set(b)) / max(1, len(b))


def kv_norms(past):
    """mean over layers and KV heads of ||K|| and ||V|| at every cache slot -> two [T] float arrays"""
    kn, vn = None, None
    for lay in past.layers:
        k = lay.keys[0].float().norm(dim=-1).mean(0)
        v = lay.values[0].float().norm(dim=-1).mean(0)
        kn = k if kn is None else kn + k
        vn = v if vn is None else vn + v
    n = len(past.layers)
    return (kn / n).cpu().numpy(), (vn / n).cpu().numpy()


def run_question(P, q, gold, m, resp_len, max_new, keep_k, rng, prev_top, rec):
    t0 = time.time()
    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    za, zb = seg["Z_P"]
    rec["lens"] = {k: list(v) for k, v in seg.items()}
    rec["prefix"], rec["T3"] = s, T3
    dev = P.device
    _, ids_j, _ = P.encode("judger", q)
    ones = torch.ones(T3, dtype=torch.long, device=dev)
    gold_n = normalize_answer(gold)

    def slots(*names):
        return torch.cat([torch.arange(seg[n][0], seg[n][1]) for n in names]).to(dev)

    def score(resp_ids):
        text = P.tok.decode(resp_ids)
        pred = normalize_answer(extract_gsm8k_answer(text))
        return dict(ok=bool(pred is not None and pred == gold_n), pred=pred, n=len(resp_ids), finished=len(resp_ids) < max_new,
                    boxed="\\boxed{" in text, distinct=distinct_ratio(text), text=text)

    def vis_without(idx):
        v = ones.clone()
        v[idx] = 0
        return v

    # ---- P1: full-cache answer first (its first resp_len tokens are the teacher-forced reference for P2/P4)
    e2e = {}
    t1 = time.time()
    full = P.greedy(past, ids_j, ones, T3, max_new)
    e2e["full"] = score(full)
    rec["t_full_s"] = time.time() - t1
    resp = full[:resp_len]
    short_reference = len(resp) < 4
    if short_reference:
        rec["diagnostic_skip"] = "full response shorter than 4 tokens"
        # Score P1 even when full immediately emits EOS. Use Judger prompt attention
        # to rank the keepZP positions when the generated reference is too short.
        atts = P.fwd(past, ids_j, ones, T3, keep=1, attn=True).attentions
        n_queries = ids_j.shape[1]
    else:
        lp_full, atts = P.resp_logprobs(past, ids_j, resp, ones, T3, attn=True)
        n_queries = ids_j.shape[1] + len(resp)
    prof = attn_profile(atts, T3, n_queries)
    del atts
    zprof = prof[:, za:zb].mean(0).numpy()                                  # attention of the judger on each planner latent (mean over layers/heads/queries)
    rec["zprof_judger"] = zprof.tolist()
    rec["share_judger"] = {"Z_P": prof[:, za:zb].sum(-1).mean().item(), "prefix": prof[:, :s].sum(-1).mean().item(), "self": prof[:, T3:].sum(-1).mean().item()}
    del prof

    # ---- P3: K/V norms per cache slot
    kn, vn = kv_norms(past)
    rec["knorm"], rec["vnorm"] = kn.tolist(), vn.tolist()
    kz, vz = kn[za:zb], vn[za:zb]

    # ---- the other e2e conditions that reuse this cache
    top_attn = np.argsort(zprof)[::-1]
    keep_idx = torch.tensor([za + int(j) for j in top_attn[:keep_k]], device=dev)
    cut_zp_rest = slots("Z_P")[~torch.isin(slots("Z_P"), keep_idx)]
    for name, idx in (("cutZ", slots("Z_P", "Z_C", "Z_R")), ("cutZP", slots("Z_P")), (f"keepZP{keep_k}", cut_zp_rest)):
        e2e[name] = score(P.greedy(past, ids_j, vis_without(idx), T3, max_new))
    rec["keep_set"] = [int(j) for j in top_attn[:keep_k]]

    if not short_reference:
        # ---- P2: prune curves
        def kl_cut(idx):
            lp, _ = P.resp_logprobs(past, ids_j, resp, vis_without(idx), T3)
            return kl_and_flip(lp_full, lp)

        order = {"attn": np.argsort(zprof)[::-1], "knorm": np.argsort(kz)[::-1], "vnorm": np.argsort(vz)[::-1]}
        curves = {k: {} for k in list(order) + ["random"]}
        for k in KS:
            for name, od in order.items():
                kl, fl = kl_cut(torch.tensor([za + int(j) for j in od[:k]], device=dev))
                curves[name][k] = dict(kl=kl, flip=fl)
            rs = []
            for _ in range(1 if k >= zb - za else 3):            # k = all of Z_P: the "random" set is the whole region
                rj = rng.sample(range(zb - za), min(k, zb - za))
                rs.append(kl_cut(torch.tensor([za + j for j in rj], device=dev)))
            curves["random"][k] = dict(kl=mean([x[0] for x in rs]), flip=mean([x[1] for x in rs]))
        rec["prune"] = curves
        rec["overlap_attn_knorm_top4"] = len(set(order["attn"][:4]) & set(order["knorm"][:4]))

        # ---- P4: mask transfer (critic's attention profile on the same question; previous question's judger profile)
        Tc = zb
        vis_c = torch.zeros(T3, dtype=torch.long, device=dev)
        vis_c[:Tc] = 1
        _, ids_c, _ = P.encode("critic", q)
        resp_c = P.greedy(past, ids_c, vis_c, Tc, resp_len)
        tr = {}
        if len(resp_c) >= 4:
            _, atts_c = P.resp_logprobs(past, ids_c, resp_c, vis_c, Tc, attn=True)
            zprof_c = attn_profile(atts_c, Tc, ids_c.shape[1] + len(resp_c))[:, za:zb].mean(0).numpy()
            del atts_c
            rec["zprof_critic"] = zprof_c.tolist()
            rec["spearman_roles_same_q"] = spearman(zprof, zprof_c)
            top_c = list(np.argsort(zprof_c)[::-1][:4])
            sets = {"own": list(order["attn"][:4]), "critic_same_q": top_c}
            if prev_top is not None:
                sets["prev_question"] = list(prev_top[:4])
            for name, js in sets.items():
                kl, fl = kl_cut(torch.tensor([za + int(j) for j in js], device=dev))
                tr[name] = dict(kl=kl, flip=fl, set=[int(j) for j in js])
            tr["random"] = dict(curves["random"][4])
        rec["transfer"] = tr
    rec["top_attn_judger"] = [int(j) for j in top_attn[:8]]

    # ---- the cache-free / latent-free baselines last (they need their own caches)
    del past
    torch.cuda.empty_cache()
    solo_cache = DynamicCache()
    e2e["solo"] = score(P.greedy(solo_cache, ids_j, torch.zeros(0, dtype=torch.long, device=dev), 0, max_new))
    del solo_cache
    p0, seg0, _ = P.build(q, 0)
    T0 = _past_length(p0)
    e2e["m0"] = score(P.greedy(p0, ids_j, torch.ones(T0, dtype=torch.long, device=dev), T0, max_new))
    del p0
    torch.cuda.empty_cache()
    rec["e2e"] = e2e
    rec["total_s"] = time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--resp_len", type=int, default=40, help="tokens of the full response used for teacher-forced KL")
    ap.add_argument("--max_new", type=int, default=384, help="tokens of the end-to-end answer")
    ap.add_argument("--keep_k", type=int, default=8)
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "phase2", "gsm8k_4b"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    config = {key: value for key, value in vars(a).items() if key not in {"out", "n"}}
    manifest = os.path.join(a.out, "config.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            if json.load(f) != config:
                ap.error("--out already contains a different probe configuration")
    elif not os.path.exists(jp):
        with open(manifest, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    print(f"[config] {config}; n={a.n}", flush=True)
    done = [json.loads(l) for l in open(jp, encoding="utf-8")] if os.path.exists(jp) else []
    print(f"[resume] {len(done)} questions already in {jp}", flush=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    t = time.time()
    P = Probe(a.model, a.quant, thinking=bool(a.thinking))
    print(f"[init] loaded in {time.time()-t:.0f}s  GPU={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    items = list(itertools.islice(load_task(a.task, "test"), a.n))
    prev_top = None
    for d in done:                                                       # restore the previous-question profile for the transfer test
        if "zprof_judger" in d:
            prev_top = list(np.argsort(np.array(d["zprof_judger"]))[::-1][:4])
        if "prune" in d:
            za, zb = d["lens"]["Z_P"]
            width = zb - za
            for k in KS:
                for _ in range(1 if k >= width else 3):
                    rng.sample(range(width), min(k, width))
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            rec = dict(idx=i, question=it["question"], gold=it["gold"])
            try:
                run_question(P, it["question"], it["gold"], a.m, a.resp_len, a.max_new, a.keep_k, rng, prev_top, rec)
            except Exception as e:                                       # keep going; the record says what failed
                import traceback
                rec["error"] = traceback.format_exc()[-600:]
                print(f"[q{i}] ERROR {e}", flush=True)
                torch.cuda.empty_cache()
            if "zprof_judger" in rec:
                prev_top = list(np.argsort(np.array(rec["zprof_judger"]))[::-1][:4])
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            e = rec.get("e2e", {})
            pr = rec.get("prune", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s gold={rec['gold']}  " + "  ".join(f"{k}={'Y' if v['ok'] else 'n'}({v['pred']})" for k, v in e.items())
                  + (f"  | KL cut top4 attn={pr['attn'][4]['kl']:.3f} rand={pr['random'][4]['kl']:.3f}" if pr else ""), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
