"""
KV-relay attention / ablation probe (pilot: E0 tools, E1 region cut, E2 attention profile, mini-E3 leave-one-out, E5c latent similarity).
See KV_ATTENTION_PLAN_DRAFT_VI.md.  Observation only (tiny n).

Pipeline = the repo's sequential LatentMAS (planner -> critic -> refiner -> judger) with the repo's prompts and its generate_latent_batch.
Cache:   [P_planner | Z_planner | P_critic | Z_critic | P_refiner | Z_refiner]      (Z_* = m latent steps)
Receiver view  (what a receiver sees in its cache before reading its own prompt):
   critic : [P_planner, Z_planner]                      refiner: + [P_critic, Z_critic]            judger: + [P_refiner, Z_refiner]
Measure: the receiver reads its prompt and writes a text response (greedy, `resp_len` tokens, made with the FULL cache); every ablation is scored by
teacher-forcing that same response: KL(p_full || p_ablated) per token (nats) and the fraction of tokens whose argmax flips.
Ablation = attention-mask the chosen cache slots; RoPE positions of everything stay the original ones; the first `s` tokens (system prefix / sink) always stay.
Controls: a random set of the same size (taken from the other visible slots).
"""
import argparse, copy, itertools, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE) if os.path.exists(os.path.join(os.path.dirname(HERE), "models.py")) else os.path.join(os.path.dirname(HERE), "LatentMAS")   # this folder lives inside the LatentMAS repo
sys.path.insert(0, REPO)
if os.path.isdir("D:/Projects/a2i2/.latentmas_test/hf"):
    os.environ.setdefault("HF_HOME", "D:/Projects/a2i2/.latentmas_test/hf")   # author's local cache; elsewhere set HF_HOME yourself
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from data import load_task
from models import ModelWrapper, _past_length
from prompts import build_agent_message_sequential_latent_mas


# ----------------------------------------------------------------------------- small helpers
def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return float("nan")
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def spearman(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ra, rb = a.argsort().argsort().astype(np.float64), b.argsort().argsort().astype(np.float64)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


# ----------------------------------------------------------------------------- model
class Probe:
    def __init__(self, model_name, quant, device="cuda", thinking=False):
        self.thinking = thinking
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.tok.padding_side = "left"
        kw = dict(attn_implementation="eager", dtype=torch.bfloat16)
        if quant == "nf4":
            kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
                      device_map={"": 0})
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        if quant != "nf4":
            self.model.to(self.device)
        self.model.eval()
        self.cfg = self.model.config
        self.ns = argparse.Namespace(model_name=model_name, task="gsm8k", latent_space_realign=True)
        # the repo's wrapper, built without loading a second copy of the model (and with the realignment matrix computed on CPU: 151936 x d fp32 does not fit next to the 4-bit model)
        mw = ModelWrapper.__new__(ModelWrapper)
        mw.model_name, mw.device, mw.use_vllm, mw.vllm_engine = model_name, self.device, False, None
        mw.latent_space_realign, mw._latent_realign_matrices, mw.args, mw.pre_aligned = True, {}, self.ns, None
        mw.tokenizer, mw.model = self.tok, self.model
        t = time.time()
        mat = mw._build_latent_realign_matrix(self.model, torch.device("cpu"), self.ns)
        mw._latent_realign_matrices[id(self.model)] = mat
        self.wa_dev = (mat[0] - torch.eye(mat[0].shape[0])).abs().max().item()
        self.target_norm = float(mat[1])
        print(f"[init] realign matrix built on CPU in {time.time()-t:.0f}s  |Wa-I|max={self.wa_dev:.2e}  tied={self.cfg.tie_word_embeddings}  target_norm={self.target_norm:.3f}", flush=True)
        self.mw = mw
        self.eos = {self.tok.eos_token_id}
        ge = getattr(self.model.generation_config, "eos_token_id", None)
        if ge is not None:
            self.eos |= set(ge if isinstance(ge, (list, tuple)) else [ge])

    # ---- prompts
    def encode(self, role, q):
        msgs = build_agent_message_sequential_latent_mas(role=role, question=q, context="", method="latent_mas", args=self.ns)
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        return text, enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    # ---- the repo's latent pipeline (planner -> critic -> refiner), full information, batch size 1
    @torch.no_grad()
    def build(self, q, m):
        past, seg, prefix = None, {}, None
        for role, name in (("planner", "P"), ("critic", "C"), ("refiner", "R")):
            text, ids, mask = self.encode(role, q)
            prev = _past_length(past)
            if prefix is None:
                prefix = len(self.tok(text[: text.index("You are a Planner Agent")], add_special_tokens=False)["input_ids"])
            past = self.mw.generate_latent_batch(ids, attention_mask=mask, latent_steps=m, past_key_values=past)
            n = ids.shape[1]
            seg["P_" + name] = (prev, prev + n)
            seg["Z_" + name] = (prev + n, prev + n + m)
        seg["P_P"] = (prefix, seg["P_P"][1])          # the system prefix / first tokens are never ablated
        return past, seg, prefix

    # ---- one forward with explicit RoPE positions and an explicit visibility mask over the existing cache slots
    @torch.no_grad()
    def fwd(self, past, ids, vis, t_view, keep, attn=False):
        T = _past_length(past)
        n = ids.shape[1]
        full = torch.cat([vis[None].long(), torch.ones((1, n), dtype=torch.long, device=self.device)], dim=-1)
        pos = (t_view + torch.arange(n, device=self.device))[None]
        out = self.model(input_ids=ids, attention_mask=full, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True,
                         logits_to_keep=keep, output_attentions=attn)
        past.crop(T)                                  # restore the cache to what it was before this receiver read it
        return out

    @torch.no_grad()
    def greedy(self, past, ids, vis, t_view, n_new):
        T = _past_length(past)
        full = torch.cat([vis[None].long(), torch.ones((1, ids.shape[1]), dtype=torch.long, device=self.device)], dim=-1)
        pos = (t_view + torch.arange(ids.shape[1], device=self.device))[None]
        x, out_ids = ids, []
        for _ in range(n_new):
            o = self.model(input_ids=x, attention_mask=full, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
            nxt = int(o.logits[0, -1].argmax())
            if nxt in self.eos:
                break
            out_ids.append(nxt)
            x = torch.tensor([[nxt]], device=self.device)
            full = torch.cat([full, torch.ones((1, 1), dtype=torch.long, device=self.device)], dim=-1)
            pos = pos[:, -1:] + 1
        past.crop(T)
        return out_ids

    @torch.no_grad()
    def resp_logprobs(self, past, ids_r, resp, vis, t_view, attn=False):
        ids = torch.cat([ids_r, torch.tensor([resp], device=self.device)], dim=1)
        out = self.fwd(past, ids, vis, t_view, keep=len(resp) + 1, attn=attn)
        lp = out.logits[0].float()[:-1].log_softmax(-1)          # [resp_len, V]: distribution that predicts each response token
        return lp, (out.attentions if attn else None)


def kl_and_flip(lp_full, lp_abl):
    kl = (lp_full.exp() * (lp_full - lp_abl)).sum(-1)
    flip = (lp_full.argmax(-1) != lp_abl.argmax(-1)).float()
    return kl.mean().item(), flip.mean().item()


def attn_profile(attentions, T_total, n_new):
    """mean attention per key slot over (all layers, heads, query tokens). returns [L, T_total + n_new] float cpu"""
    return torch.stack([a[0].float().mean(dim=(0, 1)).cpu() for a in attentions])


# ----------------------------------------------------------------------------- one question
def run_question(P, q, m, resp_len, e3, rng, out_rec, check):
    t0 = time.time()
    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    T1, T2 = seg["Z_P"][1], seg["Z_C"][1]
    views = {"critic": (T1, ["P_P", "Z_P"]), "refiner": (T2, ["P_P", "Z_P", "P_C", "Z_C"]),
             "judger": (T3, ["P_P", "Z_P", "P_C", "Z_C", "P_R", "Z_R"])}
    out_rec["build_s"] = time.time() - t0
    out_rec["lens"] = {k: list(v) for k, v in seg.items()}
    out_rec["prefix"] = s

    # E5c-lite: similarity of the planner's latent steps (V and K at 3 depths)
    sim = {}
    for tag, key in (("V", "values"), ("K", "keys")):
        for l in (P.cfg.num_hidden_layers // 4, P.cfg.num_hidden_layers // 2, 3 * P.cfg.num_hidden_layers // 4):
            x = getattr(past.layers[l], key)[0, :, seg["Z_P"][0]:seg["Z_P"][1], :].float()      # [Hkv, m, hd]
            x = x.permute(1, 0, 2).reshape(m, -1)
            x = torch.nn.functional.normalize(x - x.mean(0, keepdim=True), dim=-1)               # centre: remove the shared component
            c = x @ x.T
            th = m // 3
            adj = torch.diagonal(c, 1)
            sim[f"{tag}{l}"] = dict(adjacent_early=adj[:th].mean().item(), adjacent_late=adj[-th:].mean().item(),
                                    early_vs_late=c[:th, -th:].mean().item(), mean_offdiag=((c.sum() - c.diag().sum()) / (m * (m - 1))).item())
    out_rec["sim"] = sim

    out_rec["views"] = {}
    for vname, (T_v, regions) in views.items():
        role = vname
        text_r, ids_r, _ = P.encode(role, q)
        base = torch.zeros(T3, dtype=torch.long, device=P.device)
        base[:T_v] = 1
        t1 = time.time()
        resp = P.greedy(past, ids_r, base, T_v, resp_len)
        if len(resp) < 4:
            out_rec["views"][vname] = dict(skipped="response shorter than 4 tokens")
            continue
        lp_full, atts = P.resp_logprobs(past, ids_r, resp, base, T_v, attn=True)
        agree = (lp_full.argmax(-1) == torch.tensor(resp, device=P.device)).float().mean().item()
        prof = attn_profile(atts, T3, ids_r.shape[1] + len(resp))          # [L, T3 + n_new]
        del atts
        # attention share per region (mean over layers, heads, query tokens)
        share = {"self": prof[:, T3:].sum(-1).mean().item(), "prefix": prof[:, :s].sum(-1).mean().item()}
        for r in regions:
            a, b = seg[r]
            share[r] = prof[:, a:b].sum(-1).mean().item()
        zname = "Z_P"
        a, b = seg[zname]
        zprof = prof[:, a:b].mean(0).numpy()                              # attention per planner-latent position j (mean over layers)
        V = dict(resp_text=P.tok.decode(resp), resp_len=len(resp), tf_top1_agree=agree, share=share, zprof_gini=gini(zprof),
                 zprof=zprof.tolist(), zprof_by_band={f"L{lo}-{hi}": prof[lo:hi + 1, a:b].mean(0).numpy().tolist()
                                                      for lo, hi in ((0, P.cfg.num_hidden_layers // 3 - 1), (P.cfg.num_hidden_layers // 3, 2 * P.cfg.num_hidden_layers // 3 - 1),
                                                                     (2 * P.cfg.num_hidden_layers // 3, P.cfg.num_hidden_layers - 1))})
        # ablations ----------------------------------------------------------------------------
        def region_slots(rs):
            return torch.cat([torch.arange(seg[r][0], seg[r][1]) for r in rs])

        conds = {}
        for r in regions:
            conds[f"cut {r}"] = region_slots([r])
        Pr = [r for r in regions if r.startswith("P_")]
        Zr = [r for r in regions if r.startswith("Z_")]
        if len(regions) > 2:
            conds["cut all P"] = region_slots(Pr)
            conds["cut all Z"] = region_slots(Zr)
        conds["cut all"] = region_slots(regions)
        cut_sets = dict(conds)
        for name, idx in cut_sets.items():
            if name == "cut all":
                continue
            others = [i for i in range(s, T_v) if i not in set(idx.tolist())]
            k = min(len(idx), len(others))
            conds["rand " + name[4:]] = torch.tensor(sorted(rng.sample(others, k)))
        res = {}
        for name, idx in conds.items():
            vis = base.clone()
            vis[idx.to(P.device)] = 0
            lp, _ = P.resp_logprobs(past, ids_r, resp, vis, T_v)
            kl, flip = kl_and_flip(lp_full, lp)
            res[name] = dict(n_cut=int(len(idx)), kl=kl, flip=flip)
        V["cuts"] = res
        # mini-E3: leave-one-out over the planner's latent positions, seen by this receiver
        if e3 and vname == "critic":
            za, zb = seg["Z_P"]
            d = []
            for j in range(za, zb):
                vis = base.clone()
                vis[j] = 0
                lp, _ = P.resp_logprobs(past, ids_r, resp, vis, T_v)
                d.append(kl_and_flip(lp_full, lp)[0])
            V["delta_j"] = d
            V["spearman_attn_delta"] = spearman(zprof, d)
            V["delta_gini"] = gini(d)
            V["delta_top10_share"] = float(np.sort(d)[::-1][:10].sum() / max(1e-12, np.sum(d)))
        V["secs"] = time.time() - t1
        out_rec["views"][vname] = V
        del lp_full, prof
        torch.cuda.empty_cache()

    # E0 sanity (first question only): greedy text of the critic view through the repo's own generate_text_batch vs my loop
    if check:
        _, ids_c, mk = P.encode("critic", q)
        cp = copy.deepcopy(past)
        cp.crop(T1)
        from models import set_relay_mask
        set_relay_mask(cp, torch.ones((1, T1), dtype=torch.long, device=P.device))
        txt, _ = P.mw.generate_text_batch(ids_c, mk, max_new_tokens=resp_len, temperature=1e-4, top_p=1.0, past_key_values=cp)
        mine = out_rec["views"]["critic"].get("resp_text", "")
        out_rec["e0_check"] = dict(repo_text=txt[0], mine=mine, same=txt[0].strip() == mine.strip())
        del cp
    out_rec["total_s"] = time.time() - t0


# ----------------------------------------------------------------------------- summary
def summarize(recs, m):
    print("\n" + "=" * 100 + f"\nSUMMARY  (n={len(recs)} questions, m={m}, resp tokens per receiver ~ per-question; observation only)\n" + "=" * 100)
    if recs and "e0_check" in recs[0]:
        c = recs[0]["e0_check"]
        print(f"E0 check: my greedy loop == repo generate_text_batch (critic view, first question): {c['same']}\n   repo: {c['repo_text'][:90]!r}\n   mine: {c['mine'][:90]!r}")
    print("teacher-forced top-1 agreement with the greedy response (should be ~1.0):",
          {v: round(mean([r["views"][v].get("tf_top1_agree") for r in recs if "tf_top1_agree" in r["views"].get(v, {})]), 3) for v in ("critic", "refiner", "judger")})
    print("\nE5c-lite  similarity between planner latent steps (centred cos; adjacent pairs early/late third, early-vs-late third):")
    keys = list(recs[0]["sim"].keys())
    for k in keys:
        print(f"   {k:5s} adj_early={mean([r['sim'][k]['adjacent_early'] for r in recs]):6.3f} adj_late={mean([r['sim'][k]['adjacent_late'] for r in recs]):6.3f} "
              f"early_vs_late={mean([r['sim'][k]['early_vs_late'] for r in recs]):6.3f} mean_offdiag={mean([r['sim'][k]['mean_offdiag'] for r in recs]):6.3f}")
    for v in ("critic", "refiner", "judger"):
        rs = [r["views"][v] for r in recs if "cuts" in r["views"].get(v, {})]
        if not rs:
            continue
        print(f"\n--- receiver = {v}  (n={len(rs)}) ---")
        print("E2 attention share by region (mean over layers/heads/query tokens):  " + "  ".join(f"{k}={mean([x['share'][k] for x in rs])*100:5.1f}%" for k in rs[0]["share"]))
        print("E1 cut -> KL(full||cut) nats/token, flip% of argmax   (| matched random cut of the same size)")
        names = [n for n in rs[0]["cuts"] if n.startswith("cut")]
        for n in names:
            rn = "rand " + n[4:]
            line = f"   {n:11s} size={mean([x['cuts'][n]['n_cut'] for x in rs]):6.1f}  KL={mean([x['cuts'][n]['kl'] for x in rs]):7.4f}  flip={mean([x['cuts'][n]['flip'] for x in rs])*100:5.1f}%"
            if rn in rs[0]["cuts"]:
                line += f"   | random: KL={mean([x['cuts'][rn]['kl'] for x in rs]):7.4f}  flip={mean([x['cuts'][rn]['flip'] for x in rs])*100:5.1f}%"
            print(line)
    # E2 positional profile of the planner latents as seen by each receiver + mini E3
    for v in ("critic", "refiner", "judger"):
        rs = [r["views"][v] for r in recs if "zprof" in r["views"].get(v, {})]
        if not rs:
            continue
        z = np.mean([np.array(x["zprof"]) for x in rs], 0)
        z = z / z.sum()
        th = m // 3
        print(f"\nE2 profile of attention on planner latents z_1..z_{m} seen by {v}: Gini(mean)={mean([x['zprof_gini'] for x in rs]):.3f}  share by thirds = "
              f"{z[:th].sum()*100:.0f}% / {z[th:2*th].sum()*100:.0f}% / {z[2*th:].sum()*100:.0f}%   top-5 positions (1-based): {[int(i)+1 for i in np.argsort(z)[::-1][:5]]}")
        for band in rs[0]["zprof_by_band"]:
            zb = np.mean([np.array(x["zprof_by_band"][band]) for x in rs], 0)
            zb = zb / zb.sum()
            print(f"      layers {band:8s}: first position share={zb[0]*100:5.1f}%  thirds={zb[:th].sum()*100:.0f}/{zb[th:2*th].sum()*100:.0f}/{zb[2*th:].sum()*100:.0f}%  Gini={gini(zb):.3f}")
    e3 = [r["views"]["critic"] for r in recs if "delta_j" in r["views"].get("critic", {})]
    if e3:
        print(f"\nmini-E3  leave-one-out Delta_j of the planner latents, critic receiver (n={len(e3)} questions):")
        for i, x in enumerate(e3):
            d = np.array(x["delta_j"])
            print(f"   q{i}: sum={d.sum():.4f} max={d.max():.4f} (at j={int(d.argmax())+1}) Gini={x['delta_gini']:.3f} top-10 share={x['delta_top10_share']*100:.0f}% "
                  f"Spearman(attention, Delta)={x['spearman_attn_delta']:+.3f}")
        dm = np.mean([np.array(x["delta_j"]) for x in e3], 0)
        print("   mean Delta_j by position (1..%d, x1000): " % m + " ".join(f"{v*1000:.0f}" for v in dm))
    print("\nper-question timings (s): " + ", ".join(f"{r['total_s']:.0f}" for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--resp_len", type=int, default=32)
    ap.add_argument("--e3_n", type=int, default=2, help="how many questions also get the m-pass leave-one-out (critic receiver)")
    ap.add_argument("--thinking", type=int, default=0, help="Qwen3 template thinking mode (0: receiver answers directly, so the first tokens already depend on the plan)")
    ap.add_argument("--resume", type=int, default=1, help="continue from <out>/records.json if it exists")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "attn", "pilot"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    t = time.time()
    P = Probe(a.model, a.quant, thinking=bool(a.thinking))
    print(f"[init] model loaded in {time.time()-t:.0f}s  GPU alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB  quant={a.quant}", flush=True)
    items = list(itertools.islice(load_task(a.task, "test"), a.n))
    recs = []
    rp = os.path.join(a.out, "records.json")
    if a.resume and os.path.exists(rp):
        recs = json.load(open(rp, encoding="utf-8"))
        print(f"[resume] {len(recs)} questions already in {rp}", flush=True)
    for i, it in enumerate(items):
        if i < len(recs):
            continue
        rec = dict(idx=i, question=it["question"], gold=it["gold"])
        run_question(P, it["question"], a.m, a.resp_len, i < a.e3_n, rng, rec, check=(i == 0))
        recs.append(rec)
        vs = rec["views"]
        print(f"[q{i}] {rec['total_s']:.0f}s (build {rec['build_s']:.0f}s)  peak GPU={torch.cuda.max_memory_allocated()/2**30:.2f} GiB  "
              + "  ".join(f"{v}: cutZ_P KL={vs[v]['cuts'].get('cut Z_P', {}).get('kl', float('nan')):.4f} cutP_P KL={vs[v]['cuts'].get('cut P_P', {}).get('kl', float('nan')):.4f}"
                          for v in vs if 'cuts' in vs[v]), flush=True)
        json.dump(recs, open(os.path.join(a.out, "records.json"), "w"), ensure_ascii=False)
    summarize(recs, a.m)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
