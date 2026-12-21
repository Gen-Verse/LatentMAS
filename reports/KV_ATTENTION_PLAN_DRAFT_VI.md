# Bản thảo kế hoạch: Receiver dùng phần nào của KV cache latent?

*Bản thảo v0.1 — rút gọn từ `KV_ATTENTION_EXPERIMENTS_VI.md` (v0.2 có thêm ví dụ minh hoạ). Ví dụ số bên dưới chỉ để hiểu cách đọc, không phải kết quả.*

## 1. Bối cảnh và câu hỏi

Trong LatentMAS, sau khi mỗi agent chạy xong, KV cache có thêm các vị trí của prompt và của m bước latent. Các hướng nén hiện có (prune toàn cục, cắt theo vùng, huấn luyện bộ chuyển đổi) chưa trả lời được: **cache chứa gì, và receiver dùng phần nào?**

Quan sát xuất phát: (i) tăng m không chắc tăng hiệu năng; (ii) latent đầu sau prefill còn phân biệt được, latent về sau ngày càng giống nhau.

- **Q1.** KV của các bước latent mã hoá thông tin gì?
- **Q2.** Receiver dùng phần nào của nó, và phần đó có đổi theo role và theo câu hỏi không?

Hướng phát triển nếu giả thuyết đúng: nén KV thích ứng theo role, thay vì một chiến lược nén cố định cho mọi agent.

## 2. Định nghĩa

Cache sau pipeline Planner → Critic → Refiner → Judger (sequential):
`[P_Planner | z_1..z_m | P_Critic | z'_1..z'_m | P_Refiner | …]`

| Ký hiệu | Định nghĩa |
|---|---|
| **KV cache, vị trí** | Mỗi token/bước latent để lại ở mỗi layer một cặp vector K, V. Một **vị trí** là một ô trong cache. Token sau dùng query so với K để lấy trọng số attention rồi đọc V. |
| **S, R** | Sender (gửi cache) và receiver (nhận). Ví dụ S = Planner, R = Critic |
| **P_S** | Các vị trí text của prompt của S |
| **z_j, Z_S, m** | z_j là vị trí của bước latent thứ j của S (j = 1..m); Z_S = {z_1..z_m}; m = `--latent_steps` |
| **Role** | Đoạn chỉ dẫn trong prompt của agent. "Đổi role" = giữ cache của S, đổi prompt của R |
| **KL (nats)** | Độ khác nhau giữa hai phân phối token kế tiếp. 0 = giống hệt; ~0.01 gần như không đổi; ≥0.3 đổi rõ |

Ba thước đo độ quan trọng của z_j đối với R:

| | Cách tính | Trả lời |
|---|---|---|
| **A_j** (attention) | Trọng số attention trung bình của các token của R lên z_j | R **nhìn** vào đâu? (quan sát) |
| **Δ_j** (knockout) | Che riêng z_j (giữ RoPE và prefix); Δ_j = KL(p_đủ ‖ p_bỏ z_j) ở token đầu tiên R sinh ra | R có **cần** z_j không? (nhân quả) |
| **S_j** (swap) | Thay K, V của z_j bằng của z_j từ câu hỏi khác; S_j = KL(p_đủ ‖ p_thay) | R cần **nội dung** của z_j hay chỉ cần có một ô ở đó? |

Đọc cặp (Δ, S): Δ lớn, S nhỏ → ô cấu trúc (giống attention sink); cả hai lớn → nội dung được dùng; cả hai nhỏ → dư thừa. Attention **không** đồng nghĩa với quan trọng (ví dụ: z_1 nhận 9% attention nhưng bỏ nó chỉ làm KL 0.02; z_17 nhận 1% nhưng bỏ nó làm KL 0.35), nên kết luận dựa vào Δ và S.

Các thước đo kèm theo: **top-k mask** (chỉ giữ k vị trí quan trọng nhất); **Spearman ρ**, **Jaccard top-k** (độ giống nhau giữa hai xếp hạng/tập); **Gini** (mức dồn vào ít vị trí); **prior theo vị trí của role** = độ quan trọng trung bình từng vị trí qua nhiều câu, **R²_prior** = phần phương sai mà prior giải thích; **probe** = mô hình tuyến tính nhỏ đọc một biến đã biết (ví dụ hệ số a trong f(x)=a·x+b) từ K/V tại z_j (đọc được ≠ receiver dùng); **attention sink** = token nhận attention lớn bất kể nội dung, che nó làm model hỏng.

## 3. Giả thuyết

| | Giả thuyết | Ủng hộ nếu | Bác bỏ nếu |
|---|---|---|---|
| **H0** | Receiver có dùng latent của sender | Bỏ Z_S làm KL tăng rõ hơn bỏ m token ngẫu nhiên của P_S | Bỏ Z_S ≈ không đổi |
| **H1** | Chỉ ít vị trí thực sự cần | 25% vị trí đầu theo Δ chiếm ≥70% tổng Δ; giữ top-25% cho KL ≤ 0.05 | Δ phẳng; top-k ≈ random-k |
| **H2** | Vị trí cần phụ thuộc **role** | ρ giữa các role < ρ giữa hai cách diễn đạt của cùng role | ρ giữa role ≈ ρ nhiễu |
| **H3** | Vị trí cần phụ thuộc **câu hỏi** | R²_prior < 0.5; mask từ câu khác kém mask riêng | Prior đủ giải thích; mask cố định ≈ mask riêng |
| **H4** | Latent về sau lặp lại | Độ giống nhau giữa các bước tăng; probe/Δ không tăng theo j | Probe/Δ vẫn tăng ở bước muộn |

**Quyết định:** nén thích ứng theo role/câu chỉ đáng làm khi H1 đúng **và** (H2 hoặc H3) đúng. H1 đúng mà H2, H3 sai → một mask cố định là đủ. H0 hoặc H1 sai → dừng hướng này ở model đó. Các ngưỡng là đề xuất, chỉnh được.

## 4. Thí nghiệm

| # | Mục đích | Cách làm | Cách đọc |
|---|---|---|---|
| **E0** | Dụng cụ | `kv_relay/kv_attn_probe.py`: (a) che vị trí giữ RoPE, (b) thay K/V vị trí j bằng của câu khác, (c) ghi attention của R theo layer/head | Mask toàn 1 cho output giống hệt repo; swap chính nó = không đổi |
| **E1** | H0 (cổng) | Mỗi cạnh P→C, P→R, C→R, tất cả→J: bỏ {P_S, Z_S, cả hai, m token ngẫu nhiên của P_S} | Bỏ Z_S gây KL 0.01 còn bỏ P_S gây 1.2 → receiver gần như chỉ đọc prompt, dừng |
| **E2** | H1 (quan sát) | A_j theo j, layer, head; khối lượng lên Z vs P_S vs prefix; Gini; chuẩn K, V theo j | Tìm sink phụ và hồ sơ tập trung |
| **E3** | H1 (nhân quả) | Leave-one-out Δ_j (m lượt), theo khối 5 và theo dải layer; Spearman(A, Δ); đường cong prune k ∈ {1,2,4,8,16,40} theo top-attn, top-Δ, last-k, first-k, stride, random | top-Δ giữ 10 vị trí cho KL 0.03, random-10 cho 0.4 → thưa và chọn được |
| **E4** | H2, H3 (trọng tâm) | (i) cùng cache S, nhiều receiver (critic, refiner, judger, trung tính, bị xáo, 2 cách diễn đạt của critic) → ρ role vs ρ nhiễu. (ii) cùng role, nhiều câu → R²_prior. (iii) chuyển mask ở cùng k, chấm bằng KL tới cache đủ | Mask từ (cùng role, câu khác) ≈ oracle → H3 sai; mask từ (role khác, cùng câu) xa oracle → H2 đúng; tất cả ≈ last-k → không có lợi ích thích ứng |
| **E5** | Q1, H4 | (a) swap nội dung S_j; (b) probe ridge đọc a, b, x, tên hàm của `eq_linear` từ V/K tại (layer, bước j), so với probe ở token cuối P_S; (c) độ giống nhau giữa các bước, hạng hiệu dụng theo layer | Probe không tăng theo j → H4 đúng |
| **E6** | Độ nhạy | Lặp E2–E4 theo m ∈ {10, 20, 40, 80}, kiểu feed latent (align/snap/soft), loại task, cỡ model | Xu hướng |

Thứ tự: E0 → E1 (cổng) → E2+E3 → E4 → E5 → E6; pilot n = 20 trước.

## 5. Cấu hình

```jsonc
{
  "model": "Qwen/Qwen3-0.6B", "dtype": "auto",
  "attn_impl": "eager",                      // lấy attention; chạy accuracy dùng sdpa
  "pipeline": {"prompt": "sequential", "agents": ["planner","critic","refiner","judger"], "think": false},
  "latent": {"steps_m": 40, "feed": "align", "sweep_m": [10,20,40,80], "sweep_feed": ["align","snap","soft"]},
  "tasks": {"gsm8k": 50, "eq_linear": 300, "reg_lookup": 50, "arc_easy": 50},
  "receivers": ["critic","refiner","judger","neutral","role_shuffled","critic_paraphrase1","critic_paraphrase2"],
  "knockout": {"unit": ["position","block5","layer_band"], "layer_bands": [[0,9],[10,19],[20,27]], "keep_prefix_tokens": "system+sink"},
  "prune_rules": ["top_attn","top_delta","last_k","first_k","stride","random","role_prior","oracle"],
  "k_grid": [1,2,4,8,16,40],
  "metrics": ["kl_next_token","top1_flip","accuracy","spearman","jaccard_topk","gini","prior_R2"],
  "seeds": [0,1,2], "temperature": 1e-3, "max_new_tokens": 256, "out": "kv_relay/runs/attn/<exp>/"
}
```

## 6. Điểm cần kiểm soát

1. **Vị trí vs nội dung:** quan trọng vì chỉ số j (kiểu sink) hay vì nội dung → dùng cặp Δ/S và phân rã prior/phần dư.
2. **Câu hỏi bị lặp bằng text** trong prompt Critic/Refiner (`prompts.py`) → đo cả vùng P_S, không chỉ Z_S.
3. **Hai nguồn query:** token prompt của R và các latent của chính R → ghi riêng.
4. **Giữ RoPE và prefix khi che:** che các token đầu làm model hỏng (đã thấy ở thí nghiệm latent-only Lps).
5. **Role-control và mức nhiễu:** có role trung tính, role bị xáo, và hai cách diễn đạt của cùng role làm mốc cho H2.

## 7. Rủi ro và chi phí

- **Rủi ro chính:** Qwen3-0.6B có thể cho H0 âm (sweep m trước đó trên 0.6B không thấy lợi ích từ latent) → khi đó phải lên model lớn hơn (server).
- Cỡ mẫu nhỏ (n ≈ 20–100) nên kết quả mang tính quan sát, không thống kê.
- Chi phí E3 ≈ 4 s mỗi (câu, receiver) ở m = 40 → ~20 phút cho 100 câu × 3 receiver trên GTX 1650. Eager attention chỉ giữ ma trận [query của R × toàn cache], vừa 4 GB.

## 8. Liên quan (kết quả tìm kiếm, chưa đọc toàn văn)

KVComm (2510.03346): chọn *layer* theo attention của receiver, chưa xét từng vị trí. Do Latent Tokens Think? (2512.21711): latent của Coconut giống placeholder. Label Words are Anchors (2305.14160) và attention knockout (2407.07011): tiền lệ phương pháp cho E2–E3.

## 9. Câu hỏi mở (mặc định in đậm)

1. Model: **0.6B cục bộ cho E0–E3**, lên server (≥4B) nếu E1 âm?
2. Task chính: **gsm8k + `eq_linear`**; thêm trắc nghiệm?
3. Đo "dùng thông tin": **KL token kế tiếp + accuracy cuối** hay chỉ accuracy?
4. **Chỉ sequential** hay cả hierarchical?
5. Prompt role "trung tính" và "bị xáo": tôi tự viết, được chứ?
