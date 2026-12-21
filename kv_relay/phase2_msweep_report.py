"""Hình + bảng cho quét m (gsm8k, Judger, Qwen3-4B nf4): m=0 và m=40 lấy từ kv_phase2.py, các m khác từ kv_phase2_msweep.py."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(os.path.join(HERE, "runs/phase2/gsm8k_4b/records.jsonl"), encoding="utf-8")]
S = [json.loads(l) for l in open(os.path.join(HERE, "runs/phase2/msweep_4b/records.jsonl"), encoding="utf-8")]
info = {0: [r["e2e"]["m0"] for r in R], 40: [r["e2e"]["full"] for r in R]}
for m in sorted({s["m"] for s in S}):
    d = {s["idx"]: s for s in S if s["m"] == m}
    info[m] = [d[i] for i in range(len(R))]
ms = sorted(info)
n = len(R)
os.makedirs(os.path.join(HERE, "runs/phase2/msweep_4b/figs"), exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
acc = [sum(x["ok"] for x in info[m]) / n * 100 for m in ms]
ax[0].plot(range(len(ms)), acc, "-o", color="#d62728", label="đúng")
ax[0].plot(range(len(ms)), [np.mean([x["boxed"] for x in info[m]]) * 100 for m in ms], "--s", color="#1f77b4", label="có \\boxed")
ax[0].plot(range(len(ms)), [np.mean([x["finished"] for x in info[m]]) * 100 for m in ms], ":^", color="#2ca02c", label="kết thúc < 384 token")
for i, a in enumerate(acc):
    ax[0].text(i, a + 3, f"{int(round(a * n / 100))}/{n}", ha="center")
ax[0].set_xticks(range(len(ms)))
ax[0].set_xticklabels([f"m={m}" for m in ms])
ax[0].set_ylim(0, 112)
ax[0].set_ylabel("% câu")
ax[0].set_title("Judger: độ chính xác theo số bước latent m (n=30)")
ax[0].legend(fontsize=8)
M = np.array([[1 if x["ok"] else 0 for x in info[m]] for m in ms])
ax[1].imshow(M, aspect="auto", cmap="RdYlGn", vmin=-0.3, vmax=1.3)
ax[1].set_yticks(range(len(ms)))
ax[1].set_yticklabels([f"m={m}" for m in ms])
ax[1].set_xlabel("câu hỏi")
ax[1].set_title("từng câu: xanh = đúng, đỏ = sai")
plt.tight_layout()
out = os.path.join(HERE, "runs/phase2/msweep_4b/figs/m_sweep.png")
plt.savefig(out, dpi=130)
print("saved", out)
