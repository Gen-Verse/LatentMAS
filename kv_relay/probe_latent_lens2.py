"""
Why can Agent 1's latent chain NOT be "debugged" (read as text) even before any KV relay?
No Agent 2, no relay: only Agent 1's own m steps, three chains on the same prompt:
  snap  (alpha=0): feed the embedding of the arg-max word            -> ordinary greedy text decoding
  mix   (alpha=.5): feed normalize(.5*unit(latent) + .5*unit(word)) * |latent|   -> half-anchored to the word
  latent(alpha=1): feed the realigned hidden state (LatentMAS)
Per step i we log what the LM head says (logit lens; exact here, hidden_states[-1] is post-norm) and compare with the
text chain: top-1 agreement, probability given to the text chain's word, how word-like the fed vector is.
Uses the patched LatentMAS ModelWrapper, batch size 1. Run with the .latentmas_test venv.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_asym as RA
import torch
import torch.nn.functional as F


@torch.no_grad()
def chain(R, user, m, alpha, En, ref_ids=None):
    mw, model, tok = R.mw, R.model, R.tok
    _, ids, mask = R.encode(user)
    out = model(input_ids=ids, attention_mask=mask, position_ids=mw._position_ids(mask, ids.shape[1]),
                use_cache=True, output_hidden_states=True, return_dict=True, logits_to_keep=1)
    past, h = out.past_key_values, out.hidden_states[-1][:, -1, :]
    E = model.get_input_embeddings().weight
    full_mask, prev = mask, None
    rec = dict(ids=[], p1=[], ent=[], cos_top1=[], nn_cos=[], cos_prev=[], ptext=[], nonascii=[], unit_dot_text=[])
    for i in range(m):
        p = model.lm_head(h).float().softmax(-1)[0]
        t1 = int(p.argmax())
        lat = mw._apply_latent_realignment(h, model)
        latf = lat.float()[0]
        rec["ids"].append(t1)
        rec["p1"].append(p[t1].item())
        rec["ent"].append(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
        rec["cos_top1"].append(F.cosine_similarity(latf, E[t1].float(), dim=0).item())
        rec["nn_cos"].append((En @ F.normalize(latf, dim=0)).max().item())
        rec["cos_prev"].append(None if prev is None else F.cosine_similarity(latf, prev, dim=0).item())
        rec["ptext"].append(None if ref_ids is None else p[ref_ids[i]].item())
        rec["nonascii"].append(float(any(ord(c) > 127 for c in tok.decode([t1]))))
        if alpha >= 1:
            feed = lat.unsqueeze(1)
        elif alpha <= 0:
            feed = E[t1][None, None, :]
        else:
            v = F.normalize(alpha * F.normalize(latf, dim=0) + (1 - alpha) * F.normalize(E[t1].float(), dim=0), dim=0) * latf.norm()
            feed = v.to(E.dtype)[None, None, :]
        full_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=full_mask.dtype, device=full_mask.device)], dim=-1)
        out = model(inputs_embeds=feed, attention_mask=full_mask, position_ids=mw._position_ids(full_mask, 1),
                    past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
        past, h, prev = out.past_key_values, out.hidden_states[-1][:, -1, :], latf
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
    E = R.model.get_input_embeddings().weight
    En = F.normalize(E.float(), dim=-1)
    names = [("snap", 0.0), ("mix", 0.5), ("latent", 1.0)]
    allres = {}
    for ds in a.datasets.split(","):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][: a.n]
        recs = {n: [] for n, _ in names}
        for k, it in enumerate(items):
            user = RA.p_agent1_read(it["question"], it["database"])
            snap = chain(R, user, a.m, 0.0, En)
            recs["snap"].append(snap)
            for n, al in names[1:]:
                recs[n].append(chain(R, user, a.m, al, En, ref_ids=snap["ids"]))
            if k < 3:
                print(f"\n--- {ds} item {k}: {it['question']!r}", flush=True)
                for n, _ in names:
                    print(f"  {n:6s} lens top-1 per step: {recs[n][-1]['text']!r}", flush=True)
        print(f"\n=== {ds}  n={len(items)}  m={a.m}   (what the LM head reads off Agent 1's own chain; no Agent 2)", flush=True)
        print(f"{'chain':7s} {'p1':>6} {'H':>6} {'cos(fed,top1)':>14} {'cos(fed,nearest)':>17} {'cos_prev':>9} {'non-ASCII':>10} {'P(text word)':>13} {'agree w/ text':>14}", flush=True)
        for n, _ in names:
            R_ = recs[n]
            ag = mean([float(R_[j]["ids"][i] == recs["snap"][j]["ids"][i]) for j in range(len(items)) for i in range(a.m)])
            fl = lambda key: mean([x for r in R_ for x in r[key]])
            pt = fl("ptext") if n != "snap" else float("nan")
            print(f"{n:7s} {fl('p1'):6.3f} {fl('ent'):6.2f} {fl('cos_top1'):14.3f} {fl('nn_cos'):17.3f} {fl('cos_prev'):9.3f} "
                  f"{fl('nonascii'):10.3f} {pt:13.3f} {ag:14.3f}", flush=True)
        print("\nper-step agreement of the lens top-1 with the text chain's word (step 1 is identical by construction), then P(text word):", flush=True)
        print("step    " + " ".join(f"{i+1:>5d}" for i in range(a.m)), flush=True)
        for n, _ in names[1:]:
            ags = [mean([float(recs[n][j]["ids"][i] == recs["snap"][j]["ids"][i]) for j in range(len(items))]) for i in range(a.m)]
            pts = [mean([recs[n][j]["ptext"][i] for j in range(len(items))]) for i in range(a.m)]
            cps = [mean([recs[n][j]["cos_prev"][i] for j in range(len(items))]) for i in range(a.m)]
            print(f"{n:6s} agree " + " ".join(f"{x:5.2f}" for x in ags), flush=True)
            print(f"{n:6s} P(txt)" + " ".join(f"{x:5.2f}" for x in pts), flush=True)
            print(f"{n:6s} cosprv" + " ".join(f"{(x if x==x else 0):5.2f}" for x in cps), flush=True)
        allres[ds] = {n: [{k: v for k, v in r.items()} for r in recs[n]] for n, _ in names}
    json.dump(allres, open(os.path.join(a.out, "lens2.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
