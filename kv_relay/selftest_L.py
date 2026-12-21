"""self-test for the latent-only settings: (1) answer_pos(offset=m) == HF generate path (L<m>); (2) Lp differs from L only through positions; (3) mask makes the prompt invisible."""
import json, sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_asym as RA
from models import set_relay_mask
RA.BOX = RA.BOX_PLAIN
R = RA.Runner("Qwen/Qwen3-0.6B", False, 1e-3, 24, "cuda")
items = [json.loads(l) for l in open(os.path.join(RA.HERE, "data", "eq_linear_n20.jsonl"))][:4]
ok = 0
for it in items:
    m = 10
    past, n1, _ = R.latent(RA.p_agent1_read(it["question"], it["database"]), m)
    full = torch.cat([torch.zeros((1, n1), dtype=torch.long, device="cuda"), torch.ones((1, m), dtype=torch.long, device="cuda")], dim=-1)
    import copy
    p1, p2 = copy.deepcopy(past), copy.deepcopy(past)
    set_relay_mask(p1, full); set_relay_mask(p2, full)
    a, *_ = R.answer(RA.p_answer(it["question"]), past=p1)
    b, *_ = RA.answer_pos(R, RA.p_answer(it["question"]), p2, m)          # positions restart at m, like HF generate
    c, *_ = RA.answer_pos(R, RA.p_answer(it["question"]), copy.deepcopy(p2), n1 + m)   # original positions
    ok += a == b
    print(f"{it['question']:12s} gold={it['gold'][0]:>3s}  HF={a!r:28s} custom(offset=m)={b!r:28s} custom(offset=T+m)={c!r}")
print("custom loop == HF generate:", ok, "/", len(items))
