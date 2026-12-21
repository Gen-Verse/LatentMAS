"""follow-up of the 4B pilot: (A) E0 equivalence at the logit level, (B) which single planner-latent positions does the judger need?"""
import sys, os, json, copy, itertools, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import kv_attn_probe as K
from models import _past_length, set_relay_mask
for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8", errors="replace")
P = K.Probe("Qwen/Qwen3-4B", "nf4", thinking=False)
items = list(itertools.islice(K.load_task("gsm8k", "test"), 12))
m, RESP = 40, 40
out = {}

# ---------------- (A) equivalence, question 0, critic view
q = items[0]["question"]
past, seg, s = P.build(q, m)
T1, T3 = seg["Z_P"][1], _past_length(past)
_, ids_r, mk = P.encode("critic", q)
base = torch.zeros(T3, dtype=torch.long, device=P.device); base[:T1] = 1
resp = P.greedy(past, ids_r, base, T1, RESP)
lp_mine, _ = P.resp_logprobs(past, ids_r, resp, base, T1)
cp = copy.deepcopy(past); cp.crop(T1)
ids = torch.cat([ids_r, torch.tensor([resp], device=P.device)], 1)
with torch.no_grad():
    o = P.model(input_ids=ids, attention_mask=torch.ones((1, T1 + ids.shape[1]), dtype=torch.long, device=P.device), past_key_values=cp, use_cache=True,
                return_dict=True, logits_to_keep=len(resp) + 1)
lp_plain = o.logits[0].float()[:-1].log_softmax(-1)
kl, flip = K.kl_and_flip(lp_mine, lp_plain)
print(f"(A) logits: mine (full cache + mask, explicit RoPE) vs plain HF forward on the cropped cache:  KL={kl:.2e}  argmax-flip={flip*100:.1f}%  max|dlogp|={(lp_mine-lp_plain).abs().max().item():.3f}", flush=True)
cp2 = copy.deepcopy(past); cp2.crop(T1); set_relay_mask(cp2, torch.ones((1, T1), dtype=torch.long, device=P.device))
txt, _ = P.mw.generate_text_batch(ids_r, mk, max_new_tokens=RESP, temperature=1e-4, top_p=1.0, past_key_values=cp2)
rep_ids = P.tok(txt[0], add_special_tokens=False)["input_ids"]
d = next((i for i, (a, b) in enumerate(zip(rep_ids, resp)) if a != b), None)
print(f"    repo text : {txt[0][:100]!r}\n    mine      : {P.tok.decode(resp)[:100]!r}", flush=True)
if d is not None:
    pre = torch.cat([ids_r, torch.tensor([resp[:d]], device=P.device)], 1) if d > 0 else ids_r
    o2 = P.fwd(past, pre, base, T1, keep=1)
    lg = o2.logits[0, -1].float(); top = lg.topk(3)
    print(f"    first divergence at response token {d}: mine={P.tok.decode([resp[d]])!r} repo={P.tok.decode([rep_ids[d]])!r}; my top-3 logits "
          f"{[(P.tok.decode([int(i)]), round(float(v),2)) for v, i in zip(top.values, top.indices)]}  gap top1-top2={float(top.values[0]-top.values[1]):.3f}", flush=True)
else:
    print("    texts identical", flush=True)

# ---------------- (B) judger: which planner-latent positions matter?
res = {}
for qi in (0, 3, 7, 8, 1, 2):
    q = items[qi]["question"]
    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    _, ids_r, _ = P.encode("judger", q)
    base = torch.ones(T3, dtype=torch.long, device=P.device)
    resp = P.greedy(past, ids_r, base, T3, RESP)
    lp_full, _ = P.resp_logprobs(past, ids_r, resp, base, T3)
    za, zb = seg["Z_P"]
    vis = base.clone(); vis[za:zb] = 0
    gtxt = P.tok.decode(P.greedy(past, ids_r, vis, T3, RESP))
    kl_all = K.kl_and_flip(lp_full, P.resp_logprobs(past, ids_r, resp, vis, T3)[0])[0]
    d = []
    for j in range(za, zb):
        vis = base.clone(); vis[j] = 0
        d.append(K.kl_and_flip(lp_full, P.resp_logprobs(past, ids_r, resp, vis, T3)[0])[0])
    d = np.array(d)
    res[qi] = dict(kl_cut_all_Z_P=kl_all, delta=d.tolist())
    print(f"(B) q{qi}: cut all Z_P KL={kl_all:.3f} | sum of single-position Delta_j={d.sum():.3f} max={d.max():.3f} at j={int(d.argmax())+1}  "
          f"top-3 j={[int(i)+1 for i in np.argsort(d)[::-1][:3]]}  top-3 share={np.sort(d)[::-1][:3].sum()/max(1e-12,d.sum())*100:.0f}%", flush=True)
    print(f"      judger response  full: {P.tok.decode(resp)[:90]!r}\n      judger response  Z_P cut: {gtxt[:90]!r}", flush=True)
    del past; torch.cuda.empty_cache()
json.dump(res, open(os.path.join(HERE, "runs", "attn", "pilot_4b", "followup.json"), "w"))
print("DONE", flush=True)
