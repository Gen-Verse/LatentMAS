# Receiver dùng phần nào của KV cache? — Kế hoạch thí nghiệm (v0.2)

Liên quan: `KV_RELAY_PLAN_VI.md` (giai đoạn 2→3). Mục tiêu: hiểu *trước khi* nén/prune: (Q1) KV latent mã hoá gì? (Q2) receiver dùng phần nào, dùng thế nào?

> Mọi con số trong ví dụ là **minh hoạ để hiểu cách đọc**, không phải kết quả thật.

---

## 1. Khái niệm và ký hiệu

### 1.1 KV cache và "vị trí"
Mỗi token (hoặc mỗi bước latent) được model xử lý sẽ để lại, ở **mỗi layer**, một cặp vector **K** (key) và **V** (value). Một token đến sau tạo **query** q; nó so q với mọi K đã lưu để tính **attention** (trọng số cộng lại bằng 1), rồi đọc ra tổng có trọng số của các V.
- "Thông tin nằm trong cache" = thông tin chứa trong K, V.
- "Receiver dùng thông tin" = query của receiver chú ý vào vị trí đó **và** việc đọc V ở đó làm output đổi.

**Vị trí (position)** = một ô trong cache, ứng với một token hoặc một bước latent.

### 1.2 Cache của LatentMAS (pipeline sequential: Planner → Critic → Refiner → Judger)

```
Sau Planner : [ P_Planner | z_1 z_2 ... z_m ]
Critic nhận : [ P_Planner | z_1 ... z_m | P_Critic | z'_1 ... z'_m ]
Refiner nhận: [ P_Planner | Z_Planner | P_Critic | Z_Critic | P_Refiner | Z_Refiner ] ...
```

| Ký hiệu | Nghĩa |
|---|---|
| **S** (sender), **R** (receiver) | Agent gửi / agent nhận cache. Ví dụ S = Planner, R = Critic |
| **P_S** | Các vị trí *text* của prompt của S (system prompt + câu hỏi + chỉ dẫn role). Dài vài chục đến vài trăm token |
| **z_j** (j = 1..m) | Vị trí của **bước latent thứ j** của S. Đầu vào của nó là hidden state đã align của bước trước. K, V của nó được tính như một token bình thường |
| **Z_S** | Tập {z_1, …, z_m} |
| **m** | Số bước latent (`--latent_steps`). Ở đây m = 40 |
| **L, H** | Số layer, số head attention |
| **Role** | Đoạn chỉ dẫn trong prompt của agent (Planner, Critic, Refiner, Judger). "Đổi role" = giữ nguyên cache của S, chỉ đổi prompt của R |

**Ví dụ xuyên suốt.** Câu hỏi: *"Tom có 3 hộp, mỗi hộp 12 quả táo, cho đi 10 quả. Còn bao nhiêu?"*. Planner đọc prompt (~110 token = P_Planner), chạy 40 bước latent (z_1…z_40). Critic nhận cache gồm 150 vị trí, thêm prompt của mình (~90 token), rồi muốn viết phản hồi. Câu hỏi của bài: trong 40 vị trí z_j đó, Critic thật sự dựa vào những vị trí nào?

### 1.3 Ba cách đo "độ quan trọng của z_j" (mỗi cách trả lời một câu hỏi khác nhau)

| Ký hiệu | Tên | Cách tính | Trả lời câu hỏi |
|---|---|---|---|
| **A_j** | Attention | Trung bình trọng số attention của các token của R (prompt P_R và các latent của R) lên vị trí z_j, trung bình qua head (và layer hoặc theo từng layer) | R **nhìn** vào đâu? *(quan sát)* |
| **Δ_j** | Knockout | Che riêng z_j (mask attention = 0, các vị trí khác giữ nguyên, **RoPE giữ nguyên**). Chạy R, so phân phối token đầu tiên R sinh ra với khi dùng đủ cache: Δ_j = KL(p_full ‖ p_bỏ-z_j) | R có **cần** z_j không? *(nhân quả)* |
| **S_j** | Swap | Thay K, V của z_j bằng K, V của z_j từ **câu hỏi khác** (cùng j). S_j = KL(p_full ‖ p_swap_j) | R cần **nội dung** của z_j, hay chỉ cần "có một ô ở đó"? |

- **KL (nats)** đo hai phân phối token kế tiếp khác nhau bao nhiêu. 0 = giống hệt; ~0.01 gần như không đổi; ≥0.3 đổi rõ.
- Đọc cặp (Δ_j, S_j): Δ lớn và S nhỏ → z_j được dùng như *ô cấu trúc* (kiểu attention sink), không vì nội dung. Cả hai lớn → nội dung của z_j được dùng. Cả hai nhỏ → z_j dư thừa.
- **Attention ≠ quan trọng**: một vị trí có thể được nhìn nhiều mà bỏ đi không sao. Vì vậy A_j chỉ để quan sát; kết luận dựa vào Δ_j và S_j.

*Ví dụ minh hoạ (m=40):* A = vị trí 1 nhận 9% attention, vị trí 17 nhận 1%. Nhưng Δ_1 = 0.02 (bỏ z_1 gần như không đổi) còn Δ_17 = 0.35 (bỏ z_17 đổi rõ). Khi đó attention đánh lừa.

### 1.4 Vector độ quan trọng, mask, và các thước đo kèm theo

- **v(R, q)** = (v_1, …, v_m) với v là A hoặc Δ hoặc S, cho receiver R và câu hỏi q.
- **Top-k mask**: chỉ giữ k vị trí có v lớn nhất, che phần còn lại. Dùng để thử "prune".
- **Spearman ρ**: hai vector có xếp hạng các vị trí giống nhau không (1 = giống, 0 = không liên quan).
- **Jaccard top-k**: hai tập top-k giao nhau bao nhiêu (1 = trùng hẳn).
- **Gini**: mức tập trung của v (0 = phẳng, 1 = dồn hết vào một vị trí).
- **Prior theo vị trí của role**: prior_j(R) = trung bình của v_j(R, q) trên nhiều câu q. **Phần dư**(q) = v_j(R, q) − prior_j(R).
  - **R²_prior** = tỉ lệ phương sai của v được giải thích bởi prior.
  - *Ví dụ:* Critic luôn quan tâm z_1 và z_2 dù câu hỏi nào → R²_prior cao, mask cố định theo role là đủ. Nếu vị trí quan trọng đổi theo câu hỏi → R²_prior thấp, cần mask thích ứng theo từng câu.
- **Attention sink**: token (thường là token đầu) nhận attention lớn bất kể nội dung; che nó làm model hỏng (đã thấy ở thí nghiệm Lps). Một z_j nào đó cũng có thể thành sink phụ.
- **Probe**: mô hình tuyến tính nhỏ đọc một biến đã biết (ví dụ hệ số a trong f(x)=a·x+b) từ K/V tại z_j. Probe đọc được = thông tin *có thể giải mã* ở đó; **không** chứng minh receiver dùng nó.

---

## 2. Quan sát xuất phát

1. Tăng m không chắc tăng hiệu năng (paper và bản reproduce của bạn; sweep m trên Qwen3-0.6B của tôi cũng không thấy tăng).
2. Latent đầu sau prefill còn phân biệt được, về sau ngày càng giống nhau và khó diễn giải khi chiếu về không gian từ.
3. Các hướng nén hiện có: prune/nén toàn cục, hoặc chia vùng (kế thừa vs mới sinh) rồi cắt từng vùng, hoặc huấn luyện bộ chuyển đổi. Chưa có phép đo xem receiver *dùng gì*.

---

## 3. Giả thuyết

**Ý chính:** receiver chỉ cần một tập con vị trí của Z_S, và tập đó thay đổi theo role và theo câu hỏi.
Tách thành các giả thuyết kiểm chứng được:

| | Giả thuyết (nói đơn giản) | Ủng hộ nếu | Bác bỏ nếu |
|---|---|---|---|
| **H0** | Receiver có dùng latent của sender | Bỏ cả Z_S làm KL tăng rõ hơn bỏ m token ngẫu nhiên của P_S | Bỏ Z_S ≈ không đổi → các giả thuyết sau vô nghĩa ở model này, chuyển sang model lớn hơn |
| **H1** | Chỉ ít vị trí thực sự cần (thưa) | 25% vị trí đầu theo Δ chiếm ≥ 70% tổng Δ; giữ top-25% cho KL ≤ 0.05 | Δ phẳng (Gini thấp); top-k không hơn random-k |
| **H2** | Vị trí cần thiết phụ thuộc **role** | ρ giữa các role *thấp hơn* ρ giữa hai cách diễn đạt của cùng một role | ρ giữa role ≈ ρ nhiễu |
| **H3** | Vị trí cần thiết phụ thuộc **câu hỏi** | R²_prior < 0.5; mask lấy từ câu khác kém mask riêng của câu | Prior theo vị trí đủ giải thích; mask cố định ≈ mask riêng |
| **H4** | Latent về sau lặp lại, ít thêm thông tin | Độ giống nhau giữa các bước tăng; probe/Δ không tăng theo j | Probe/Δ vẫn tăng ở các bước muộn |

**Logic quyết định:** prune thích ứng theo role/câu chỉ đáng làm khi **H1 đúng** *và* (**H2 hoặc H3** đúng). Nếu H1 đúng mà cả H2, H3 sai → một mask cố định là đủ (đơn giản hơn nhiều). Nếu H1 sai → prune không giúp được.

Ngưỡng (70%, 0.05, 0.5…) là đề xuất, chỉnh được.

---

## 4. Điểm cần kiểm soát

1. **Vị trí vs nội dung:** vị trí quan trọng vì chỉ số j (kiểu sink) hay vì nội dung? → tách bằng Δ vs S, và bằng phân rã prior/phần dư.
2. **Câu hỏi lặp lại bằng text** trong prompt Critic/Refiner (`prompts.py`) → thông tin từ Z_S có thể trùng với P_R. Nên đo cả vùng P_S, không chỉ Z_S.
3. **Hai nguồn query:** token prompt của R và các latent của chính R đều attend vào Z_S → ghi riêng.
4. **Giữ RoPE và giữ prefix khi che:** che mất các token đầu/sink làm model hỏng (bài học từ Lps) → luôn giữ prefix, chỉ che đúng vị trí cần.
5. **Role-control:** ngoài critic/refiner/judger cần role *trung tính* (một chỉ dẫn chung) và role *bị xáo* (prompt của role khác), để biết hiệu ứng do role hay do độ dài prompt.
6. **Mức nhiễu:** hai cách diễn đạt khác nhau của cùng một role cho ra ρ thế nào → làm mốc so sánh cho H2.

---

## 5. Thí nghiệm

### E0 — Dụng cụ
`kv_relay/kv_attn_probe.py` (ngoài repo, dùng `ModelWrapper`, cùng kiểu `run_asym.py`) với ba thao tác: (a) che vị trí, giữ RoPE; (b) thay K/V vị trí j bằng của câu khác; (c) ghi attention của R lên từng vị trí, theo layer/head.
Kiểm tra: mask toàn 1 cho output giống hệt repo (từng bit); swap với chính nó không đổi.

### E1 — Cắt theo vùng (cổng, trả lời H0)
Với từng cạnh (Planner→Critic, Planner→Refiner, Critic→Refiner, tất cả→Judger) bỏ lần lượt: P_S, Z_S, cả hai, và m token ngẫu nhiên của P_S (đối chứng). Đo ΔKL và accuracy cuối.
*Đọc:* bỏ Z_S gây KL 0.01 còn bỏ P_S gây KL 1.2 → receiver gần như chỉ đọc prompt, các thí nghiệm theo vị trí z_j không có gì để đo ở model này.

### E2 — Hồ sơ attention (H1, quan sát)
A_j theo j, theo layer/head; khối lượng attention lên Z vs P_S vs prefix; Gini; chuẩn của K, V theo j để tìm sink phụ.

### E3 — Vị trí quan trọng (H1, nhân quả)
Leave-one-out Δ_j (m lượt), theo khối 5, theo dải layer; Spearman(A, Δ). **Đường cong prune**: giữ k ∈ {1,2,4,8,16,40} vị trí theo các luật top-attn, top-Δ, last-k, first-k, stride, random → KL và accuracy.
*Đọc:* nếu top-Δ giữ 10 vị trí cho KL 0.03 còn random-10 cho KL 0.4 → thưa và có thể chọn được.

### E4 — Đổi role / đổi câu hỏi (H2, H3, trọng tâm)
- (i) **Đổi role:** cùng cache của S, nhiều receiver (critic, refiner, judger, trung tính, bị xáo, 2 cách diễn đạt của critic) → ρ giữa role vs ρ nhiễu.
- (ii) **Đổi câu:** cùng role, nhiều câu → R²_prior.
- (iii) **Chuyển mask** (cùng k, ví dụ 10/40), chấm bằng KL tới full:

| Mask lấy từ | Ví dụ KL | Ý nghĩa nếu giống nhau |
|---|---|---|
| (cùng role, cùng câu) — oracle | 0.02 | cận dưới |
| (cùng role, câu khác) | 0.03 | gần oracle → mask theo role là đủ (H3 sai) |
| (role khác, cùng câu) | 0.25 | xa oracle → phụ thuộc role (H2 đúng) |
| prior của role | 0.03 | |
| last-k | 0.30 | đường cơ sở cố định |

### E5 — Mã hoá gì (Q1, H4)
- (a) **Swap nội dung** S_j.
- (b) **Probe ridge** từ V/K (layer ℓ, bước j) đọc a, b, x, tên hàm của `eq_linear` (300 câu); so với probe ở token cuối của P_S.
- (c) Độ giống nhau giữa các bước và hạng hiệu dụng theo layer (đo "lặp lại").

### E6 — Trục nhạy (sau cùng)
Lặp E2–E4 theo m ∈ {10, 20, 40, 80}; kiểu feed latent (align / snap / soft); loại task; cỡ model.

**Thứ tự:** E0 → E1 (cổng) → E2+E3 → E4 → E5 → E6. Pilot n = 20 trước.

---

## 6. Cấu hình (JSON, chú thích bằng `//` chỉ để đọc)

```jsonc
{
  "model": "Qwen/Qwen3-0.6B", "dtype": "auto",
  "attn_impl": "eager",                      // cần để lấy attention; chạy accuracy dùng sdpa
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

## 7. Chi phí ước tính (Qwen3-0.6B, GTX 1650)
- E3: m lượt × prompt receiver ~150 token trên cache ~1k token → khoảng 4 s mỗi (câu, receiver) ở m = 40 → ~20 phút cho 100 câu × 3 receiver.
- E5(b): chỉ cần một lượt chạy sender và trích K/V cho 300 câu.
- Eager attention chỉ giữ ma trận [query của R × toàn cache], không phải [T × T] → vừa 4 GB.

## 8. Tài liệu liên quan (kết quả tìm kiếm, chưa đọc toàn văn)
- **KVComm** (arXiv 2510.03346): chọn *layer* để truyền theo attention của receiver; chưa xét từng vị trí.
- **Q-KVComm** (2512.17914): nén thích ứng khi truyền KV giữa agent. **KVCOMM** (2510.12872): tái dùng cache để prefill nhanh, bài toán khác.
- **Do Latent Tokens Think?** (2512.21711): latent của Coconut giống placeholder → gần H0, H4.
- Một bài 2026 (kết quả tìm kiếm) báo cáo ảnh hưởng nhân quả không đồng đều giữa các bước latent → gần H1, H4; cần đọc kỹ trước khi trích.
- **Label Words are Anchors** (2305.14160), attention knockout (2407.07011): tiền lệ phương pháp cho E2–E3.
- Từ kiến thức của tôi, chưa tra lại: StreamingLLM (attention sink), H2O (heavy hitters), SnapKV (chọn KV theo attention của cửa sổ quan sát), activation patching, logit lens/Patchscopes.

## 9. Câu hỏi mở (mặc định in đậm nếu không trả lời)
1. Model: **Qwen3-0.6B cục bộ cho E0–E3**, lên server (≥4B) nếu E1 âm?
2. Task chính: **gsm8k + `eq_linear`**; thêm bài trắc nghiệm?
3. "Receiver dùng thông tin" đo bằng: **KL token kế tiếp (E3) + accuracy cuối (E4)** hay chỉ accuracy?
4. **Chỉ sequential** hay cả hierarchical?
5. Prompt cho role "trung tính" và "bị xáo" tôi tự viết, được chứ?
