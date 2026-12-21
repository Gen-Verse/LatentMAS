"""
Is "align the first latent thought into the input space" the same as "decode it to a word and embed that word"?   (Agent 1, observational, tiny n)

For the first latent thought h_1 (last-layer hidden state at the last prompt position) we build several candidate input vectors:
  align    : LatentMAS as in the repo:  normalize(h Wa) * mean-embedding-norm     (Wa ~ I for tied-embedding Qwen3-0.6B)
  snap     : E[argmax lm_head(h)]                       decode -> word -> embed   (what a text agent feeds back; the reference)
  snap_rs  : the same row, rescaled to the mean embedding norm (isolates direction from norm)
  soft     : sum_v p_v E[v]                             expected embedding under the LM-head distribution
  rand     : E[random word]                             floor: a meaningless but perfectly on-manifold vector

Part A  geometry   cos(align, snap), relative L2 gap, rank of the decoded word among nearest neighbours of align; along the first K latent steps.
Part B  function   feed each candidate as the NEXT input (prompt KV copied per candidate) and compare: next hidden state, next-token distribution,
                   the K/V entry the candidate writes into every layer's cache.
Part C  end-to-end Agent 1 runs m=1 with the candidate as its single latent step, Agent 2 (question only) receives the cache; compare Agent 2's first-token
                   distribution and its answer across candidates (B0 = no latent step at all).
"""
import argparse, copy, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_asym as RA
import torch
import torch.nn.functional as F
from models import set_relay_mask


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def kl(p_logits, q_logits):
    lp, lq = p_logits.float().log_softmax(-1), q_logits.float().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum().item()


def kv_at(past, layer, pos=-1):
    try:
        k, v = past.layers[layer].keys, past.layers[layer].values
    except AttributeError:
        k, v = past.key_cache[layer], past.value_cache[layer]
    return k[0, :, pos, :].float().flatten(), v[0, :, pos, :].float().flatten()


@torch.no_grad()
def prompt_state(R, user):
    _, ids, mask = R.encode(user)
    mw = R.mw
    out = R.model(input_ids=ids, attention_mask=mask, position_ids=mw._position_ids(mask, ids.shape[1]), use_cache=True,
                  output_hidden_states=True, return_dict=True, logits_to_keep=1)
    return out.past_key_values, out.hidden_states[-1][:, -1, :], mask


@torch.no_grad()
def feed(R, past, fed, full_mask):
    """one latent/text step with `fed` ([D]) as inputs_embeds; returns (hidden, logits, past, full_mask)"""
    mw = R.mw
    full_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=full_mask.dtype, device=full_mask.device)], dim=-1)
    out = R.model(inputs_embeds=fed.to(R.model.dtype)[None, None, :], attention_mask=full_mask, position_ids=mw._position_ids(full_mask, 1),
                  past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
    return out.hidden_states[-1][:, -1, :], out.logits[0, -1].float(), out.past_key_values, full_mask


@torch.no_grad()
def candidates(R, h, Ef, tgt, gen):
    """all candidate input vectors for hidden state h ([1,D]); returns dict name -> fp32 [D], plus info"""
    logits = R.model.lm_head(h).float()[0]
    p = logits.softmax(-1)
    t1 = int(p.argmax())
    snap = Ef[t1]
    rnd = int(torch.randint(0, Ef.shape[0], (1,), generator=gen).item())
    soft = p @ Ef
    c = {
        "align": R.mw._apply_latent_realignment(h, R.model).float()[0],
        "snap": snap,
        "snap_rs": snap / snap.norm() * tgt,
        "soft": soft,
        "rand": Ef[rnd],
    }
    return c, t1, p


# ------------------------------------------------------------------ Part A
@torch.no_grad()
def part_a(R, user, K, Ef, Efn, tgt):
    """follow the repo's latent chain for K steps; at every step compare align(h_k) with E[decoded word]."""
    past, h, mask = prompt_state(R, user)
    full_mask = mask
    rows = []
    for k in range(K):
        logits = R.model.lm_head(h).float()[0]
        p = logits.softmax(-1)
        t = int(p.argmax())
        a = R.mw._apply_latent_realignment(h, R.model).float()[0]
        e = Ef[t]
        an = a / a.norm()
        cos_nn = Efn @ an                                          # cos(a, E[v]) for every word v
        rank = int((cos_nn > cos_nn[t]).sum().item()) + 1          # 1 = the decoded word is the nearest embedding to a
        dots = Ef @ a
        rank_dot = int((dots > dots[t]).sum().item()) + 1
        hn = h.float()[0]
        rows.append(dict(
            step=k + 1, tok=R.tok.decode([t]), p=p[t].item(), h_norm=hn.norm().item(), a_norm=a.norm().item(), e_norm=e.norm().item(),
            cos_ae=F.cosine_similarity(a, e, dim=0).item(), cos_he=F.cosine_similarity(hn, e, dim=0).item(),
            rel_gap=((a - e).norm() / e.norm()).item(), rel_gap_rs=((a - e / e.norm() * tgt).norm() / tgt).item(),
            rank=rank, rank_dot=rank_dot, nn_cos=cos_nn.max().item(), nn_tok=R.tok.decode([int(cos_nn.argmax())]),
            cos_rand=F.cosine_similarity(a, Ef[int(torch.randint(0, Ef.shape[0], (1,)))], dim=0).item(),
            roundtrip=float(int((Ef @ e).argmax()) == t),                      # does the embedding of the word decode back to itself?
        ))
        h, _, past, full_mask = feed(R, past, a, full_mask)
    return rows


# ------------------------------------------------------------------ Part B
@torch.no_grad()
def part_b(R, user, Ef, tgt, gen, n_layers):
    past0, h, mask = prompt_state(R, user)
    cands, t1, p = candidates(R, h, Ef, tgt, gen)
    res = {}
    for name, fed in cands.items():
        past = copy.deepcopy(past0)
        h2, lg, past, _ = feed(R, past, fed, mask)
        res[name] = dict(h2=h2[0].float(), lg=lg, K=[kv_at(past, l)[0] for l in range(n_layers)], V=[kv_at(past, l)[1] for l in range(n_layers)])
    ref = res["snap"]
    out = {}
    for name, r in res.items():
        kc = [F.cosine_similarity(r["K"][l], ref["K"][l], dim=0).item() for l in range(n_layers)]
        vc = [F.cosine_similarity(r["V"][l], ref["V"][l], dim=0).item() for l in range(n_layers)]
        out[name] = dict(cos_fed=F.cosine_similarity(cands[name], cands["snap"], dim=0).item(),
                         cos_h2=F.cosine_similarity(r["h2"], ref["h2"], dim=0).item(),
                         top1=float(int(r["lg"].argmax()) == int(ref["lg"].argmax())),
                         kl=kl(ref["lg"], r["lg"]), kl_rev=kl(r["lg"], ref["lg"]), K=kc, V=vc)
    # align vs soft (both continuous)
    out["_align_vs_soft"] = dict(kl=kl(res["soft"]["lg"], res["align"]["lg"]), top1=float(int(res["soft"]["lg"].argmax()) == int(res["align"]["lg"].argmax())),
                                 cos_h2=F.cosine_similarity(res["soft"]["h2"], res["align"]["h2"], dim=0).item())
    out["_tok1"] = R.tok.decode([t1])
    out["_tok2"] = {n: R.tok.decode([int(r["lg"].argmax())]) for n, r in res.items()}
    return out


# ------------------------------------------------------------------ Part C
@torch.no_grad()
def build_past(R, user, mode, m, Ef, tgt, gen):
    """Agent-1 cache after m latent steps; the FIRST fed vector is `mode` (align|snap|snap_rs|soft|rand|none), later steps use the repo's alignment."""
    past, h, mask = prompt_state(R, user)
    full_mask = mask
    for i in range(m):
        if i == 0 and mode != "align":
            cands, _, _ = candidates(R, h, Ef, tgt, gen)
            fed = cands[mode]
        else:
            fed = R.mw._apply_latent_realignment(h, R.model)[0]
        h, _, past, full_mask = feed(R, past, fed, full_mask)
    set_relay_mask(past, full_mask)
    return past


@torch.no_grad()
def a2_first_logits(R, user, past):
    _, ids, mask = R.encode(user)
    past = copy.deepcopy(past)
    full = torch.cat([R.mw._past_attention_mask(past, mask), mask], dim=-1)
    out = R.model(input_ids=ids, attention_mask=full, position_ids=R.mw._position_ids(full, ids.shape[1]), past_key_values=past, use_cache=True,
                  return_dict=True, logits_to_keep=1)
    return out.logits[0, -1].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--datasets", default="reg_lookup,squad")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--K", type=int, default=6, help="latent steps followed in part A")
    ap.add_argument("--m_e2e", type=int, default=1, help="latent steps in part C (first one is the candidate)")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "align"))
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    RA.BOX = RA.BOX_PLAIN
    R = RA.Runner(a.model, thinking=False, temperature=1e-3, max_new=a.max_new_tokens, device=dev)
    cfg = R.model.config
    Ef = R.model.get_input_embeddings().weight.float()
    Efn = Ef / Ef.norm(dim=1, keepdim=True).clamp_min(1e-9)
    tgt = Ef.norm(dim=1).mean()
    wa = R.mw._ensure_latent_realign_matrix(R.model, torch.device(dev), R.mw.args)[0]
    print(f"model={a.model} dtype={R.model.dtype} tied={cfg.tie_word_embeddings} mean_emb_norm={tgt.item():.3f} "
          f"|Wa - I|_max={(wa - torch.eye(wa.shape[0], device=wa.device)).abs().max().item():.2e} layers={cfg.num_hidden_layers}", flush=True)
    gen = torch.Generator().manual_seed(0)
    allres = {}
    for ds in a.datasets.split(","):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][: a.n]
        A, B, C = [], [], []
        for k, it in enumerate(items):
            user = RA.p_agent1_read(it["question"], it["database"])
            A.append(part_a(R, user, a.K, Ef, Efn, tgt))
            B.append(part_b(R, user, Ef, tgt, gen, cfg.num_hidden_layers))
            r0 = A[-1][0]
            print(f"\n--- {ds} #{k}: {it['question']!r}   gold={it['gold']}", flush=True)
            print(f"    step1: decoded word {r0['tok']!r} (P={r0['p']:.2f})  nearest word to align(h) = {r0['nn_tok']!r} (cos {r0['nn_cos']:.3f})  "
                  f"cos(align, E[word])={r0['cos_ae']:.3f}  rank of word among NNs of align = {r0['rank']}", flush=True)
            print(f"    next-token argmax after feeding each candidate: " + "  ".join(f"{n}={t!r}" for n, t in B[-1]["_tok2"].items()), flush=True)
            # Part C
            q_user = RA.p_answer(it["question"])
            if k == 0:   # sanity: my 'align' builder must reproduce the repo's generate_latent_batch exactly
                mine, ref = build_past(R, user, "align", a.m_e2e, Ef, tgt, gen), R.latent(user, a.m_e2e)[0]
                same = all(torch.equal(kv_at(mine, l)[0], kv_at(ref, l)[0]) and torch.equal(kv_at(mine, l)[1], kv_at(ref, l)[1]) for l in range(cfg.num_hidden_layers))
                print(f"    sanity: custom align builder == repo generate_latent_batch (all layers, last KV entry): {same}", flush=True)
                del mine, ref
            rec = {}
            for mode in ["none", "align", "snap", "snap_rs", "soft", "rand"]:
                past = build_past(R, user, mode, 0 if mode == "none" else a.m_e2e, Ef, tgt, gen)
                lg = a2_first_logits(R, q_user, past)
                text, *_ = R.answer(q_user, past=past)
                pred, em, f1, inc = RA.score(text, it["gold"])
                rec[mode] = dict(lg=lg, text=text, pred=pred, em=em, f1=f1, inc=inc)
                del past
                torch.cuda.empty_cache()
            C.append(rec)
            print("    Agent-2 outputs:  " + "  ".join(f"{m}={' '.join(r['text'].split())[:40]!r}" for m, r in rec.items()), flush=True)
        allres[ds] = dict(A=A, B=[{k: v for k, v in b.items()} for b in B],
                          C=[{m: {k: v for k, v in r.items() if k != "lg"} for m, r in c.items()} for c in C])

        # -------- summaries
        print(f"\n\n================ {ds}  n={len(items)} ================", flush=True)
        print("PART A  geometry along the latent chain (cosine/rank of the DECODED word vs the aligned vector)", flush=True)
        print(f"{'step':>4} {'P(word)':>8} {'|h|':>7} {'|align|':>8} {'|E[w]|':>7} {'cos(a,E[w])':>12} {'cos(h,E[w])':>12} {'cos(a,E[rand])':>15} "
              f"{'|a-E|/|E|':>10} {'rank=1':>7} {'med rank':>9} {'nn cos':>7} {'E[w]->w':>8}", flush=True)
        for s in range(a.K):
            rs = [A[j][s] for j in range(len(items))]
            ranks = sorted(r["rank"] for r in rs)
            print(f"{s+1:4d} {mean([r['p'] for r in rs]):8.3f} {mean([r['h_norm'] for r in rs]):7.1f} {mean([r['a_norm'] for r in rs]):8.3f} "
                  f"{mean([r['e_norm'] for r in rs]):7.3f} {mean([r['cos_ae'] for r in rs]):12.3f} {mean([r['cos_he'] for r in rs]):12.3f} "
                  f"{mean([r['cos_rand'] for r in rs]):15.3f} {mean([r['rel_gap'] for r in rs]):10.2f} {mean([float(r['rank'] == 1) for r in rs]):7.2f} "
                  f"{ranks[len(ranks)//2]:9d} {mean([r['nn_cos'] for r in rs]):7.3f} {mean([r['roundtrip'] for r in rs]):8.2f}", flush=True)
        print("\nPART B  effect of the candidate on the NEXT step, compared with `snap` (= decode -> embed)", flush=True)
        print(f"{'cand':8} {'cos(fed,snap)':>14} {'cos(h2)':>8} {'top-1 same':>11} {'KL(snap||X)':>12} {'K cos L0':>9} {'K cos mean':>11} {'K cos min':>10} {'V cos mean':>11} {'V cos min':>10}", flush=True)
        for n in ["align", "snap_rs", "soft", "rand"]:
            rs = [B[j][n] for j in range(len(items))]
            Kc = [mean([r["K"][l] for r in rs]) for l in range(cfg.num_hidden_layers)]
            Vc = [mean([r["V"][l] for r in rs]) for l in range(cfg.num_hidden_layers)]
            print(f"{n:8} {mean([r['cos_fed'] for r in rs]):14.3f} {mean([r['cos_h2'] for r in rs]):8.3f} {mean([r['top1'] for r in rs]):11.2f} "
                  f"{mean([r['kl'] for r in rs]):12.3f} {Kc[0]:9.3f} {mean(Kc):11.3f} {min(Kc):10.3f} {mean(Vc):11.3f} {min(Vc):10.3f}", flush=True)
        print(f"align vs soft: KL={mean([b['_align_vs_soft']['kl'] for b in B]):.3f}  top-1 same={mean([b['_align_vs_soft']['top1'] for b in B]):.2f}  "
              f"cos(h2)={mean([b['_align_vs_soft']['cos_h2'] for b in B]):.3f}", flush=True)
        print("per-layer mean cos of the K entry (candidate vs snap), layers 0,3,7,...:", flush=True)
        for n in ["align", "soft", "rand"]:
            Kc = [mean([B[j][n]["K"][l] for j in range(len(items))]) for l in range(cfg.num_hidden_layers)]
            print(f"  {n:6s} " + " ".join(f"{Kc[l]:.2f}" for l in range(0, cfg.num_hidden_layers, 3)), flush=True)
        print("\nPART C  Agent 2 (question only) with Agent 1's cache after m=%d latent step(s)" % a.m_e2e, flush=True)
        print(f"{'Agent-1 step':13} {'EM':>5} {'F1':>5} {'inc':>5} | {'KL(snap||X)':>12} {'top-1 = snap':>13} {'output = snap':>14} {'output = align':>15}", flush=True)
        for mode in ["none", "align", "snap", "snap_rs", "soft", "rand"]:
            rs = [c[mode] for c in C]
            print(f"{mode:13} {mean([r['em'] for r in rs]):5.2f} {mean([r['f1'] for r in rs]):5.2f} {mean([r['inc'] for r in rs]):5.2f} | ", end="", flush=True)
            kl_v = mean([kl(c["snap"]["lg"], c[mode]["lg"]) for c in C])
            t1 = mean([float(int(c[mode]["lg"].argmax()) == int(c["snap"]["lg"].argmax())) for c in C])
            os_ = mean([float(c[mode]["text"].strip() == c["snap"]["text"].strip()) for c in C])
            oa = mean([float(c[mode]["text"].strip() == c["align"]["text"].strip()) for c in C])
            print(f"{kl_v:12.4f} {t1:13.2f} {os_:14.2f} {oa:15.2f}", flush=True)
        # pairwise KL between candidates at agent 2
        names = ["none", "align", "snap", "soft", "rand"]
        print("pairwise mean KL(row||col) of Agent-2's first-token distribution:", flush=True)
        print("        " + " ".join(f"{n:>8}" for n in names), flush=True)
        for r_ in names:
            print(f"{r_:8}" + " ".join(f"{mean([kl(c[r_]['lg'], c[c_]['lg']) for c in C]):8.4f}" for c_ in names), flush=True)
    json.dump(allres, open(os.path.join(a.out, "align.json"), "w"), ensure_ascii=False, default=float)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
