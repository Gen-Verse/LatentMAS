"""
Is realignment the cause of the latent-vs-text divergence?  (Agent 1 only, no relay.)
Same lens as probe_latent_lens2, but the vector fed back at each step differs:
  snap     : E[argmax word]                         (ordinary greedy text; reference)
  soft     : sum_v p_v E[v]                         (expected input embedding under the LM-head distribution; a continuous vector that
                                                     lies INSIDE the input-embedding space = "ideally aligned" h; norm left as is)
  soft_rs  : same, rescaled to the mean embedding norm
  latent   : normalize(h Wa) * mean-embedding-norm  (LatentMAS as in the repo; Wa ~ I for tied-embedding Qwen3-0.6B)
  raw_h    : h rescaled ONLY in norm (no Wa) -- equals `latent` when Wa = I; run as a check that Wa plays no role here
If realignment were the whole story, `soft` (perfectly in the embedding space) should track the text chain; if the gap is the
continuous-vs-discrete step itself, it will not.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_asym as RA
import torch
import torch.nn.functional as F


@torch.no_grad()
def chain(R, user, m, mode, Ef, rn, ref_ids=None):
    mw, model, tok = R.mw, R.model, R.tok
    _, ids, mask = R.encode(user)
    out = model(input_ids=ids, attention_mask=mask, position_ids=mw._position_ids(mask, ids.shape[1]),
                use_cache=True, output_hidden_states=True, return_dict=True, logits_to_keep=1)
    past, h = out.past_key_values, out.hidden_states[-1][:, -1, :]
    E = model.get_input_embeddings().weight
    tgt = rn.mean()
    full_mask, prev = mask, None
    rec = dict(ids=[], p1=[], ent=[], nn_cos=[], cos_prev=[], ptext=[], nonascii=[], fed_norm=[])
    for i in range(m):
        p = model.lm_head(h).float().softmax(-1)[0]
        t1 = int(p.argmax())
        if mode == "snap":
            fed = E[t1].float()
        elif mode == "soft":
            fed = p @ Ef
        elif mode == "soft_rs":
            s = p @ Ef
            fed = s / s.norm() * tgt
        elif mode == "latent":
            fed = mw._apply_latent_realignment(h, model).float()[0]
        elif mode == "raw_h":
            hf = h.float()[0]
            fed = hf / hf.norm() * tgt
        rec["ids"].append(t1)
        rec["p1"].append(p[t1].item())
        rec["ent"].append(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
        rec["nn_cos"].append(((Ef @ fed) / rn / fed.norm().clamp_min(1e-9)).max().item())
        rec["cos_prev"].append(None if prev is None else F.cosine_similarity(fed, prev, dim=0).item())
        rec["ptext"].append(None if ref_ids is None else p[ref_ids[i]].item())
        rec["nonascii"].append(float(any(ord(c) > 127 for c in tok.decode([t1]))))
        rec["fed_norm"].append(fed.norm().item())
        full_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=full_mask.dtype, device=full_mask.device)], dim=-1)
        out = model(inputs_embeds=fed.to(E.dtype)[None, None, :], attention_mask=full_mask,
                    position_ids=mw._position_ids(full_mask, 1), past_key_values=past, use_cache=True,
                    output_hidden_states=True, return_dict=True)
        past, h, prev = out.past_key_values, out.hidden_states[-1][:, -1, :], fed
    rec["text"] = tok.decode(rec["ids"])
    return rec


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--datasets", default="reg_lookup,squad")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "lens"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = RA.Runner(a.model, thinking=False, temperature=1e-3, max_new=64, device=dev)
    Ef = R.model.get_input_embeddings().weight.float()
    rn = Ef.norm(dim=1)
    wa = R.mw._ensure_latent_realign_matrix(R.model, torch.device(dev), R.mw.args)[0]
    print(f"model={a.model} tied={R.model.config.tie_word_embeddings} mean_emb_norm={rn.mean().item():.3f} "
          f"|Wa - I|_max={(wa - torch.eye(wa.shape[0], device=wa.device)).abs().max().item():.2e}", flush=True)
    modes = ["snap", "soft", "soft_rs", "raw_h", "latent"]
    for ds in a.datasets.split(","):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][: a.n]
        recs = {n: [] for n in modes}
        for k, it in enumerate(items):
            user = RA.p_agent1_read(it["question"], it["database"])
            snap = chain(R, user, a.m, "snap", Ef, rn)
            recs["snap"].append(snap)
            for n in modes[1:]:
                recs[n].append(chain(R, user, a.m, n, Ef, rn, ref_ids=snap["ids"]))
            if k < 3:
                print(f"\n--- {ds} item {k}: {it['question']!r}", flush=True)
                for n in modes:
                    print(f"  {n:8s} lens top-1 per step: {recs[n][-1]['text']!r}", flush=True)
        print(f"\n=== {ds}  n={len(items)}  m={a.m}", flush=True)
        print(f"{'chain':8s} {'p1':>6} {'H':>6} {'|fed|':>7} {'cos(fed,nearest)':>17} {'cos_prev':>9} {'non-ASCII':>10} {'P(text word)':>13} {'agree w/ text':>14}", flush=True)
        for n in modes:
            R_ = recs[n]
            ag = mean([float(R_[j]["ids"][i] == recs["snap"][j]["ids"][i]) for j in range(len(items)) for i in range(a.m)])
            fl = lambda key: mean([x for r in R_ for x in r[key]])
            pt = fl("ptext") if n != "snap" else float("nan")
            print(f"{n:8s} {fl('p1'):6.3f} {fl('ent'):6.2f} {fl('fed_norm'):7.2f} {fl('nn_cos'):17.3f} {fl('cos_prev'):9.3f} "
                  f"{fl('nonascii'):10.3f} {pt:13.3f} {ag:14.3f}", flush=True)
        print("per-step agreement with the text chain's word:", flush=True)
        print("step           " + " ".join(f"{i+1:>5d}" for i in range(a.m)), flush=True)
        for n in modes[1:]:
            ags = [mean([float(recs[n][j]["ids"][i] == recs["snap"][j]["ids"][i]) for j in range(len(items))]) for i in range(a.m)]
            print(f"{n:8s} agree " + " ".join(f"{x:5.2f}" for x in ags), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
