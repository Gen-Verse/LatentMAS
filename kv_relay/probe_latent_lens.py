"""
Observation probe (not statistics): what is a latent step, seen from word space?

For Agent 1's m latent steps we look at each latent vector through the LM head ("logit lens"):
  - p1 / entropy : how peaked is the next-token distribution at that position (how much a single word would keep)
  - cos_top1     : cosine between the vector that is actually fed back and the embedding of its arg-max word
  - nn_cos       : cosine to the NEAREST word embedding in the whole vocabulary (is the vector close to any word?)
  - cos_prev     : cosine to the previous latent vector (are consecutive steps redundant?)
Then a causal check: replace every latent vector by the embedding of its arg-max word ("snap"; this is exactly
greedy text decoding of m tokens followed by KV relay) and compare Agent 2's answer with the real latent relay.

Uses the PATCHED LatentMAS ModelWrapper, batch size 1. Run with the .latentmas_test venv.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_asym as RA                      # puts LatentMAS on sys.path, sets HF_HOME
import torch
import torch.nn.functional as F
from models import set_relay_mask, _past_length


@torch.no_grad()
def latent_trace(R, user, m, snap=False, En=None):
    mw, model, tok = R.mw, R.model, R.tok
    _, ids, mask = R.encode(user)
    out = model(input_ids=ids, attention_mask=mask, position_ids=mw._position_ids(mask, ids.shape[1]),
                use_cache=True, output_hidden_states=True, return_dict=True, logits_to_keep=1)
    past = out.past_key_values
    last_hidden = out.hidden_states[-1][:, -1, :]
    # sanity: hidden_states[-1] must be the post-norm state that feeds lm_head
    chk = (model.lm_head(last_hidden).float() - out.logits[:, -1, :].float()).abs().max().item()
    E = model.get_input_embeddings().weight
    full_mask, prev, rows = mask, None, []
    for step in range(m):
        p = model.lm_head(last_hidden).float().softmax(-1)[0]
        top = p.topk(5)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
        lat = mw._apply_latent_realignment(last_hidden, model)            # exactly what LatentMAS feeds back
        t1 = int(top.indices[0])
        latf = lat.float()[0]
        cos_top1 = F.cosine_similarity(latf, E[t1].float(), dim=0).item()
        nn_cos, nn_id = (En @ F.normalize(latf, dim=0)).max(0)
        rows.append(dict(
            step=step + 1, top1=tok.decode([t1]), p1=round(top.values[0].item(), 4), entropy=round(ent, 3),
            top5=[(tok.decode([int(i)]), round(v.item(), 3)) for i, v in zip(top.indices, top.values)],
            cos_top1=round(cos_top1, 4), nn_cos=round(nn_cos.item(), 4), nn_tok=tok.decode([int(nn_id)]),
            cos_prev=None if prev is None else round(F.cosine_similarity(latf, prev, dim=0).item(), 4),
            norm_h=round(last_hidden.float().norm().item(), 1), norm_lat=round(latf.norm().item(), 2)))
        feed = E[t1][None, None, :] if snap else lat.unsqueeze(1)
        full_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=full_mask.dtype, device=full_mask.device)], dim=-1)
        out = model(inputs_embeds=feed, attention_mask=full_mask, position_ids=mw._position_ids(full_mask, 1),
                    past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
        past = out.past_key_values
        last_hidden = out.hidden_states[-1][:, -1, :]
        prev = latf
    set_relay_mask(past, full_mask)
    return past, rows, chk


def last_keys(past):
    return past.layers[-1].keys if hasattr(past, "layers") else past.key_cache[-1]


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
    RA.BOX = RA.BOX_PLAIN                      # same protocol as runs/guess: always give a best answer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = RA.Runner(a.model, thinking=False, temperature=1e-3, max_new=64, device=dev)
    E = R.model.get_input_embeddings().weight
    En = F.normalize(E.float(), dim=-1)
    print(f"model={a.model} dev={dev} dtype={E.dtype} tied={R.model.config.tie_word_embeddings} "
          f"vocab={E.shape[0]} d={E.shape[1]} mean_emb_norm={E.float().norm(dim=1).mean().item():.2f}", flush=True)
    allrows = {}
    for ds in a.datasets.split(","):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][: a.n]
        rows_ds, res = [], {"B0": [], "B": [], "S": []}
        for k, it in enumerate(items):
            q, db, golds = it["question"], it["database"], it["gold"]
            user = RA.p_agent1_read(q, db)
            past_b, rows, chk = latent_trace(R, user, a.m, snap=False, En=En)
            if k == 0:
                ref, _, _ = R.latent(user, a.m)          # the repo's own path must give the same cache
                d = (last_keys(ref).float() - last_keys(past_b).float()).abs().max().item()
                print(f"[sanity] lm_head(hidden_states[-1]) vs logits max|diff|={chk:.3g}; "
                      f"last-layer K max|diff| vs generate_latent_batch={d:.3g}; kv_tokens={_past_length(past_b)}", flush=True)
            past_s, rows_s, _ = latent_trace(R, user, a.m, snap=True, En=En)
            past_0, _, _ = R.latent(user, 0)
            for name, pst in (("B0", past_0), ("B", past_b), ("S", past_s)):
                text, _, _, _ = R.answer(RA.p_answer(q), past=pst)
                pred, em, f1, inc = RA.score(text, golds)
                res[name].append(dict(em=em, f1=f1, inc=inc, pred=pred))
            rows_ds.append(dict(item=k, q=q, gold=golds, rows=rows, snap_words="".join(r["top1"] for r in rows_s)))
            if k < 2:
                print(f"\n--- {ds} item {k}: {q!r}  gold={golds}", flush=True)
                print(f"{'step':>4} {'top1':>12} {'p1':>6} {'H':>6} {'cos_top1':>8} {'nn_cos':>7} {'nn_tok':>12} {'cos_prev':>8}  top5", flush=True)
                for r in rows:
                    print(f"{r['step']:>4} {r['top1']!r:>12} {r['p1']:>6} {r['entropy']:>6} {r['cos_top1']:>8} {r['nn_cos']:>7} "
                          f"{r['nn_tok']!r:>12} {str(r['cos_prev']):>8}  {r['top5'][:3]}", flush=True)
                print(f"  snapped text (greedy {a.m} tokens): {rows_ds[-1]['snap_words']!r}", flush=True)
                print(f"  answers  B0={res['B0'][-1]['pred']!r}  B{a.m}={res['B'][-1]['pred']!r}  S{a.m}(snap)={res['S'][-1]['pred']!r}", flush=True)
        flat = [r for it in rows_ds for r in it["rows"]]
        print(f"\n=== {ds}  n={len(items)}  m={a.m}  (means over all latent steps of all items)", flush=True)
        print(f"  p1 (top-1 word prob)      {mean([r['p1'] for r in flat]):.3f}", flush=True)
        print(f"  entropy (nats)            {mean([r['entropy'] for r in flat]):.2f}", flush=True)
        print(f"  cos(vector, top-1 word)   {mean([r['cos_top1'] for r in flat]):.3f}", flush=True)
        print(f"  cos(vector, nearest word) {mean([r['nn_cos'] for r in flat]):.3f}", flush=True)
        print(f"  cos(step i, step i-1)     {mean([r['cos_prev'] for r in flat]):.3f}", flush=True)
        print(f"  norm: raw last hidden {mean([r['norm_h'] for r in flat]):.0f} -> fed back {mean([r['norm_lat'] for r in flat]):.2f}", flush=True)
        for name, label in (("B0", "B0 (no latent step)"), ("B", f"B{a.m} (real latent relay)"), ("S", f"S{a.m} (latent snapped to words)")):
            rr = res[name]
            print(f"  {label:34s} EM {mean([x['em'] for x in rr]):.3f}  F1 {mean([x['f1'] for x in rr]):.3f}  gold-in-output {mean([x['inc'] for x in rr]):.3f}", flush=True)
        agree = mean([float(res['B'][i]['pred'].strip().lower() == res['S'][i]['pred'].strip().lower()) for i in range(len(items))])
        print(f"  same answer B{a.m} vs S{a.m}: {agree:.3f}", flush=True)
        allrows[ds] = dict(items=rows_ds, res=res)
    json.dump(allrows, open(os.path.join(a.out, "lens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
