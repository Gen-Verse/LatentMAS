"""Tổng hợp + vẽ hình cho kv_phase2.py (đọc records.jsonl, có thể chạy khi job còn đang chạy: dùng những câu đã xong)."""
import json, os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "phase2", "gsm8k_4b")
FIG = os.path.join(RUN, "figs")
os.makedirs(FIG, exist_ok=True)
for s_ in (sys.stdout,):
    s_.reconfigure(encoding="utf-8", errors="replace")

recs = [json.loads(l) for l in open(os.path.join(RUN, "records.jsonl"), encoding="utf-8")]
p1_recs = [r for r in recs if {"solo", "m0", "full", "cutZ"} <= r.get("e2e", {}).keys()]
ok_recs = [r for r in p1_recs if "prune" in r]
print(f"{len(recs)} câu trong file, {len(p1_recs)} câu đủ P1, {len(ok_recs)} câu có KL, {sum('error' in r for r in recs)} câu lỗi")
n = len(p1_recs)
if n == 0:
    raise SystemExit("chưa có câu nào đầy đủ")

COND = [c for c in ("solo", "m0", "full", "cutZ", "cutZP") if c in p1_recs[0]["e2e"]] + [c for c in p1_recs[0]["e2e"] if c.startswith("keepZP")]
LAB = {"solo": "solo\n(không relay)", "m0": "m=0\n(chỉ prompt KV)", "full": "full\n(m=40)", "cutZ": "cắt mọi Z", "cutZP": "cắt Z_P"}
for c in COND:
    LAB.setdefault(c, c.replace("keepZP", "giữ top-") + " Z_P")

# ------------------------------------------------------------------ P1: độ chính xác đầu-cuối
config_path = os.path.join(RUN, "config.json")
if os.path.exists(config_path):
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    print("Cấu hình:", config)
print("\n=== P1. Độ chính xác đầu-cuối của Judger (greedy) ===")
print(f"{'điều kiện':10s} {'đúng':>8s} {'kết thúc':>9s} {'có boxed':>9s} {'distinct-bigram':>16s} {'độ dài TB':>10s}")
acc = {}
for c in COND:
    xs = [r["e2e"][c] for r in p1_recs]
    acc[c] = sum(x["ok"] for x in xs)
    print(f"{c:10s} {acc[c]:>4d}/{n:<3d} {np.mean([x['finished'] for x in xs])*100:8.0f}% {np.mean([x['boxed'] for x in xs])*100:8.0f}% {np.mean([x['distinct'] for x in xs]):16.2f} {np.mean([x['n'] for x in xs]):10.0f}")
print("\nSo cặp (đúng ở cột trái, đúng ở cột phải): số câu chỉ-trái-đúng / chỉ-phải-đúng")
for a, b in (("full", "solo"), ("full", "m0"), ("full", "cutZ"), ("full", "cutZP"), ("cutZP", "solo"), ("m0", "solo")) + tuple(("full", c) for c in COND if c.startswith("keepZP")):
    if a in COND and b in COND:
        l = sum(r["e2e"][a]["ok"] and not r["e2e"][b]["ok"] for r in p1_recs)
        rr = sum(r["e2e"][b]["ok"] and not r["e2e"][a]["ok"] for r in p1_recs)
        print(f"   {a:6s} vs {b:9s}: chỉ {a} đúng = {l:2d}   chỉ {b} đúng = {rr:2d}")

fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
cols = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
ax[0].bar(range(len(COND)), [acc[c] / n * 100 for c in COND], color=cols[: len(COND)])
for i, c in enumerate(COND):
    ax[0].text(i, acc[c] / n * 100 + 1.5, f"{acc[c]}/{n}", ha="center")
ax[0].set_xticks(range(len(COND)))
ax[0].set_xticklabels([LAB[c] for c in COND], fontsize=8)
ax[0].set_ylabel("% câu đúng")
ax[0].set_ylim(0, 110)
ax[0].set_title(f"Độ chính xác đầu-cuối của Judger (n={n})")
M = np.array([[1 if r["e2e"][c]["ok"] else 0 for c in COND] for r in p1_recs])
ax[1].imshow(M.T, aspect="auto", cmap="RdYlGn", vmin=-0.3, vmax=1.3)
ax[1].set_yticks(range(len(COND)))
ax[1].set_yticklabels([LAB[c].replace("\n", " ") for c in COND], fontsize=8)
ax[1].set_xlabel("câu hỏi (chỉ số trong gsm8k test)")
ax[1].set_xticks(range(0, n, max(1, n // 15)))
ax[1].set_title("từng câu: xanh = đúng, đỏ = sai")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "p1_accuracy.png"), dpi=130)
plt.close()

# kiểu hỏng: lặp/echo
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.boxplot([[r["e2e"][c]["distinct"] for r in p1_recs] for c in COND], tick_labels=[LAB[c].replace("\n", " ") for c in COND], showmeans=True)
ax.set_ylabel("tỉ lệ bigram khác nhau của câu trả lời (thấp = lặp)")
ax.set_title("Câu trả lời có bị lặp/hỏng không?")
plt.xticks(fontsize=7, rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "p1_degeneration.png"), dpi=130)
plt.close()

# ------------------------------------------------------------------ P2: đường cong cắt tỉa
if not ok_recs:
    print("Chưa có đủ token tham chiếu để đo KL.")
    raise SystemExit(0)
KS = sorted(int(k) for k in ok_recs[0]["prune"]["attn"].keys())
print("\n=== P2. Cắt k vị trí Z_P của Planner → KL(full || cắt) trung bình trên 40 token đầu, Judger (nats/token) ===")
print(f"{'k':>3s} " + " ".join(f"{s:>22s}" for s in ("attn top-k (TB / median)", "‖K‖ top-k", "‖V‖ top-k", "ngẫu nhiên")))
curve = {}
for s in ("attn", "knorm", "vnorm", "random"):
    curve[s] = {k: np.array([r["prune"][s][str(k)]["kl"] for r in ok_recs]) for k in KS}
for k in KS:
    print(f"{k:>3d} " + " ".join(f"{curve[s][k].mean():10.3f} / {np.median(curve[s][k]):7.3f}  " for s in curve))
print("tỉ lệ câu có KL > 0.1:  " + "  ".join(f"{s}@k=4: {np.mean(curve[s][4] > 0.1)*100:.0f}%" for s in curve))
print(f"top-4 theo attention ∩ top-4 theo ‖K‖: trung bình {np.mean([r['overlap_attn_knorm_top4'] for r in ok_recs]):.2f}/4 vị trí (ngẫu nhiên kỳ vọng 0.4)")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for s, col in (("attn", "#d62728"), ("knorm", "#1f77b4"), ("vnorm", "#2ca02c"), ("random", "#7f7f7f")):
    mu = np.array([curve[s][k].mean() for k in KS])
    md = np.array([np.median(curve[s][k]) for k in KS])
    ax[0].plot(KS, mu, "-o", color=col, label=f"{s} (trung bình)")
    ax[0].plot(KS, md, "--", color=col, alpha=0.6, label=f"{s} (median)")
ax[0].set_xscale("log")
ax[0].set_yscale("symlog", linthresh=0.01)
ax[0].set_ylim(bottom=0)
ax[0].set_xlabel("số vị trí Z_P bị cắt (k)")
ax[0].set_ylabel("KL(full ‖ cắt)")
ax[0].legend(fontsize=7)
ax[0].set_title("Đường cong cắt tỉa (Judger)")
for r in ok_recs:
    ax[1].plot(KS, [r["prune"]["attn"][str(k)]["kl"] for k in KS], color="#d62728", alpha=0.35)
ax[1].set_xscale("log")
ax[1].set_yscale("symlog", linthresh=0.01)
ax[1].set_ylim(bottom=0)
ax[1].set_xlabel("k (cắt top-k theo attention)")
ax[1].set_ylabel("KL")
ax[1].set_title("Từng câu (mỗi đường một câu)")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "p2_prune_curves.png"), dpi=130)
plt.close()

# ------------------------------------------------------------------ P3: chuẩn K/V theo vị trí
print("\n=== P3. Chuẩn K, V theo vị trí; vị trí quan trọng có phải điểm ngoại lai không? ===")
rows = []
for r in ok_recs:
    kn, vn = np.array(r["knorm"]), np.array(r["vnorm"])
    za, zb = r["lens"]["Z_P"]
    z = np.array(r["zprof_judger"])
    s = r["prefix"]
    kz = kn[za:zb]
    text_k = np.concatenate([kn[s:za], kn[zb:]])
    rows.append(dict(sp=float(np.corrcoef(np.argsort(np.argsort(z)), np.argsort(np.argsort(kz)))[0, 1]),
                     kz_mean=kz.mean(), k_text_mean=text_k.mean(), k_prefix=kn[:s].mean(), kz_max=kz.max(),
                     kz_top_attn=kz[np.argsort(z)[::-1][:4]].mean(), kz_all=kz.mean(), vz_mean=vn[za:zb].mean(), v_text=np.concatenate([vn[s:za], vn[zb:]]).mean()))
print(f"‖K‖ TB: prefix={np.mean([x['k_prefix'] for x in rows]):.2f}  text(P_*)={np.mean([x['k_text_mean'] for x in rows]):.2f}  latent Z_P={np.mean([x['kz_mean'] for x in rows]):.2f}  "
      f"| Z_P: 4 vị trí attention cao nhất={np.mean([x['kz_top_attn'] for x in rows]):.2f}  max={np.mean([x['kz_max'] for x in rows]):.2f}")
print(f"‖V‖ TB: text={np.mean([x['v_text'] for x in rows]):.2f}  latent Z_P={np.mean([x['vz_mean'] for x in rows]):.2f}")
print(f"Spearman(attention, ‖K‖) trên 40 vị trí Z_P: trung bình {np.mean([x['sp'] for x in rows]):+.2f}  (từng câu: min {min(x['sp'] for x in rows):+.2f}, max {max(x['sp'] for x in rows):+.2f})")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
KN = np.array([np.array(r["knorm"])[r["lens"]["Z_P"][0]:r["lens"]["Z_P"][1]] for r in ok_recs])
ZP = np.array([np.array(r["zprof_judger"]) for r in ok_recs])
ax[0].plot(np.arange(1, KN.shape[1] + 1), KN.mean(0), "-o", ms=3, color="#1f77b4", label="‖K‖ (TB các câu)")
ax[0].fill_between(np.arange(1, KN.shape[1] + 1), np.percentile(KN, 10, 0), np.percentile(KN, 90, 0), color="#1f77b4", alpha=0.2)
ax[0].set_xlabel("vị trí latent j của Planner")
ax[0].set_ylabel("‖K‖ (TB lớp, head)")
a2 = ax[0].twinx()
a2.plot(np.arange(1, ZP.shape[1] + 1), (ZP / ZP.sum(1, keepdims=True)).mean(0), "-s", ms=3, color="#d62728", label="attention của Judger")
a2.set_ylabel("tỉ lệ attention", color="#d62728")
ax[0].set_title("‖K‖ và attention theo vị trí latent")
ks_all, zs_all, big = [], [], []
for r, kz_, z_ in zip(ok_recs, KN, ZP):
    ks_all += list((kz_ - kz_.mean()) / (kz_.std() + 1e-9))
    zs_all += list(z_ / z_.sum())
ax[1].scatter(ks_all, zs_all, s=8, alpha=0.5)
ax[1].set_xlabel("‖K‖ (z-score trong câu)")
ax[1].set_ylabel("attention của Judger / tổng")
ax[1].set_title("Mỗi chấm = một vị trí latent của một câu")
ax[1].set_yscale("log")
kl_zp = np.array([r["prune"]["attn"][str(KS[-1])]["kl"] for r in ok_recs])
ax[2].hist(np.log10(np.maximum(kl_zp, 1e-4)), bins=14, color="#d62728", alpha=0.8)
ax[2].set_xlabel(f"log10 KL khi cắt {KS[-1]} vị trí (= toàn bộ Z_P)")
ax[2].set_ylabel("số câu")
ax[2].set_title("Phân bố KL khi cắt toàn bộ Z_P (mỗi câu một giá trị)")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "p3_knorm_attention.png"), dpi=130)
plt.close()

# ------------------------------------------------------------------ P4: chuyển mặt nạ
tr = [r["transfer"] for r in ok_recs if r.get("transfer") and "own" in r["transfer"]]
print("\n=== P4. Chuyển mặt nạ top-4: cắt 4 vị trí Z_P theo nguồn nào → KL trên Judger ===")
if tr:
    names = [k for k in ("own", "critic_same_q", "prev_question", "random") if any(k in t for t in tr)]
    for k in names:
        sub = [t for t in tr if k in t]
        v = np.array([t[k]["kl"] for t in sub])
        line = f"   {k:14s} KL TB={v.mean():7.3f}  median={np.median(v):7.4f}  flip%={np.mean([t[k]['flip'] for t in sub])*100:5.1f}  (n={len(v)})"
        if k == "prev_question":
            o = np.array([t["own"]["kl"] for t in sub])
            line += f"   | 'own' trên cùng các câu: TB={o.mean():.3f} median={np.median(o):.4f}"
        print(line)
    sp = [r["spearman_roles_same_q"] for r in ok_recs if r.get("spearman_roles_same_q") is not None]
    print(f"   Spearman(hồ sơ attention Judger, Critic) cùng câu: TB {np.mean(sp):+.2f}")
    j = [set(r["top_attn_judger"][:4]) for r in ok_recs]
    inter = [len(j[i] & j[i + 1]) for i in range(len(j) - 1)]
    print(f"   giao top-4 vị trí giữa hai câu liên tiếp: TB {np.mean(inter):.2f}/4 (ngẫu nhiên ~0.4)")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([[t[k]["kl"] for t in tr if k in t] for k in names], tick_labels=names, showmeans=True)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("KL khi cắt 4 vị trí")
    ax.set_title("Mặt nạ lấy từ đâu thì hiệu quả?")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "p4_mask_transfer.png"), dpi=130)
    plt.close()

# ------------------------------------------------------------------ bảng từng câu
print("\n=== Từng câu (✓ đúng, · sai):  gold | " + " ".join(f"{c:>9s}" for c in COND) + " | KL(cắt top-4 attn)  KL(rand-4) ===")
for r in p1_recs:
    prune = r.get("prune")
    kl = f"{prune['attn']['4']['kl']:7.3f}  {prune['random']['4']['kl']:7.3f}" if prune else "n/a"
    print(f"q{r['idx']:<3d} {str(r['gold']):>6s} | " + " ".join(f"{'✓' if r['e2e'][c]['ok'] else '·':>9s}" for c in COND)
          + f" | {kl}")
print(f"\nhình lưu ở {FIG}")
