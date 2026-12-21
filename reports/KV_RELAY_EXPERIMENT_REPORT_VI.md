# Báo cáo thí nghiệm: latent thoughts, align và KV cache relay trong LatentMAS

Ngày: 2026-12-16; cập nhật 2026-12-18 với các đối chiếu BF16/NF4 và kiểm toán điểm, chi phí relay ở mục 11. Phạm vi: align so với decode+embed, KV relay trên benchmark thông thường và bất đối xứng, giả thuyết receiver chú ý chọn lọc vào cache.
Mọi số liệu **chỉ để quan sát log**, mẫu nhỏ (n = 6–30), không phải nghiên cứu thống kê; chỗ nào có sign test thì chỉ để thấy mức bất đối xứng.

---

## 0. Tóm tắt

| # | Câu hỏi | Kết luận ngắn (trong phạm vi mẫu nhỏ, mô hình nhỏ) |
|---|---|---|
| X1 | Align latent đầu sang input space có giống decode ra từ rồi embed từ đó không? | **Không.** cos(align, embedding của từ decode) chỉ ≈ 0.25–0.27. Cho vector `align` vào, token kế tiếp trùng với cách decode+embed chỉ 0–38%; cho vector xác suất trung bình (`soft`) thì 88–100%. Về paper: paper chỉ đưa `W_a` như nghiệm đóng của một bài toán bình phương tối thiểu, không khẳng định vector align = embedding của từ decode. |
| X2 | Agent 1 chuyển thông tin ẩn (db, phương trình) sang Agent 2 qua KV, quét m bước latent: m có giúp không? | **Không thấy m giúp.** KV của *prompt* của Agent 1 đã đủ chuyển thông tin (B0 ≈ A); thêm latent không tăng độ chính xác, m lớn (80) làm giảm. Chỉ giữ latent, bỏ phần prompt (Lps): EM = 0. **Xác nhận ở 4B với 16 item × 3 bộ** (mục 11.4.5): B0 ≈ B10 ≈ B40 (0,94–1,00), B80 còn 0,69–0,75 ở hai bộ, Lps40 = 0. |
| X3 | Receiver có chú ý chọn lọc vào một số position của latent sender không (theo role, theo câu hỏi)? | **Có chọn lọc, nhưng theo hướng có hại.** Giai đoạn 2 (Qwen3-4B nf4, gsm8k, 30 câu, mục 11): Judger với relay đầy đủ (m = 40) đúng **18/30**, trong khi bỏ latent (m = 0) đúng **28/30**, không relay (solo) 26/30; không có câu nào latent cứu. Hại tăng theo m (28, 26, 21, 18, 7 ở m = 0, 10, 20, 40, 80). Ở các câu bị ảnh hưởng, **1 vị trí** latent chiếm 57% hiệu ứng, **riêng cho từng câu hỏi**, **dùng chung giữa các role** (Critic và Judger chọn gần cùng vị trí, Spearman trung vị 0,88), và **không phải điểm ngoại lai về chuẩn K/V**. |
| Tổng | Kênh nào thật sự mang thông tin trong KV relay? | Với các bộ bất đối xứng đã thử, prompt KV (B0) đủ truyền phần lớn dữ kiện và Lps40 đạt 0/48. Trên GSM8K, thêm 40 bước latent giảm số câu đúng cả trên 0.6B BF16/NF4 và 4B NF4. Chưa đo thinking và model lớn BF16, xem 11.4.8–11.4.11. |

---

## 1. Bối cảnh và động cơ

LatentMAS cho các agent trao đổi thông tin bằng **latent thoughts** thay vì văn bản. Agent không phải agent cuối chạy m bước suy luận trong không gian ẩn rồi chuyển toàn bộ **KV cache** cho agent sau. Bạn muốn biết ba điều theo từng giai đoạn của kế hoạch:

1. Codebase có tái hiện được paper không. Phiên trước đã vá các lỗi cản trở tái lập. Kết quả benchmark trong paper vẫn cần chạy lại.
2. KV cache relay có thực sự chuyển thông tin không, và hiệu quả như thế nào (nhóm thí nghiệm X1, X2).
3. Nếu muốn nén KV cache thì nên nén phần nào (X3, làm trước khi nén).

Động cơ của X3, theo ghi chú nghiên cứu bạn đưa ra:

- Các phương pháp nén/prune KV cache hiện có là prune toàn cục, chia vùng (kế thừa so với mới sinh) rồi cắt từng vùng, hoặc huấn luyện bộ chuyển đổi. Chưa phương pháp nào đo xem **receiver thực sự dùng gì**.
- Quan sát trước đó: latent thoughts đầu chuỗi còn phân biệt được, các latent về sau ngày càng giống nhau.
- Giả thuyết: mỗi role (critic, refiner, judger) chỉ cần một **tập con** position của latent trước, và tập đó đổi theo role và theo câu hỏi. Nếu đúng, có thể làm prune thích ứng theo role.
- Hai câu hỏi cần trả lời: (Q1) KV latent mã hoá thông tin gì; (Q2) receiver dùng phần nào, dùng thế nào.

Động cơ của X1: paper nói matrix align `W_a` là nghiệm đóng (Eq. 32–35), nhưng khi decode latent ra chữ rồi so với text agent thì khác nhau nhiều. Bạn muốn kiểm tra trực tiếp: vector align có tương đương việc "decode ra token rồi embed token đó" không.

Động cơ của X2: tách bạch "thông tin có trong KV của prompt" với "thông tin do latent bước mới mang", bằng cách giấu thông tin chỉ ở Agent 1 (Agent 2 chỉ thấy câu hỏi) và quét m.

---

## 2. Khái niệm

### 2.1 Agent, role, pipeline
Pipeline sequential của repo: **Planner → Critic → Refiner → Judger**. Mỗi agent có prompt riêng (role) và prompt đều chép lại câu hỏi. Agent không cuối **không sinh chữ**: nó chạy m bước latent rồi trao cache cho agent sau. Judger (agent cuối) sinh câu trả lời bằng văn bản.

### 2.2 Bước latent (latent step) và align
Một bước latent là một lần forward của model, nhưng thay vì lấy token tiếp theo từ LM head, ta lấy **hidden state cuối cùng h** của vị trí cuối, biến nó thành một vector đầu vào rồi cho vào bước kế tiếp. Bước biến đổi gọi là **realignment**:

```
a = chuẩn hoá( h · W_a )  rồi co về chuẩn trung bình của embedding
```

- `W_a` tính từ ma trận embedding vào (`W_in`) và ra (`W_out`) theo công thức đóng của paper.
- Model **tied-embedding** (Qwen3-0.6B/1.7B/4B): `W_in = W_out` nên `W_a ≈ I` (đo được |W_a − I|max ≈ 5.6e-6 ở 4B), nghĩa là align chỉ còn là **co chuẩn**. Model **untied** (8B/14B/32B) thì `W_a` mới thực sự khác I.
- Mỗi bước latent để lại một cặp K, V ở mọi layer, tức một **position** mới trong cache.

### 2.3 KV cache, position, attention, RoPE
- Mỗi token (hoặc bước latent) ở **mỗi layer** lưu một cặp vector **K** (key) và **V** (value). Token đến sau tạo **query**, so với mọi K để ra **attention** (trọng số cộng lại bằng 1) rồi đọc tổng có trọng số của V.
- **Position** = một ô trong cache. **RoPE**: mã hoá vị trí bằng phép quay trong K và Q; khi "che" một position ta chỉ mask attention và **giữ nguyên chỉ số RoPE** của các position còn lại (nếu không, vị trí tương đối bị lệch).
- **Attention sink**: các token đầu chuỗi (prefix/system) nhận rất nhiều attention bất kể nội dung; che chúng làm model hỏng (đã thấy ở thí nghiệm X2, mục 6.2).

### 2.4 Cache của LatentMAS và các vùng

```
Sau Planner : [ P_P | z_1 ... z_m ]
Critic nhận : [ P_P | Z_P | P_C | Z_C ]
Refiner nhận: [ P_P | Z_P | P_C | Z_C | P_R | Z_R ]
Judger nhận : tất cả các vùng trên
```

`P_*` là các position **văn bản** của prompt của agent đó; `Z_*` là m position **latent** của agent đó. Chỉ riêng phần prefix (system, khoảng 24 token) luôn được giữ khi che.

### 2.5 KV relay và các "setting" của X2
Agent 1 (giữ thông tin ẩn: bảng đăng ký hoặc các hàm tuyến tính) và Agent 2 (chỉ thấy câu hỏi). Các setting:

| Setting | Agent 2 nhận gì |
|---|---|
| **A** | Câu hỏi + toàn bộ thông tin ẩn (cận trên, oracle) |
| **C** | Chỉ câu hỏi (không thông tin; cận dưới) |
| **D** | Văn bản do Agent 1 viết lại (text relay) |
| **B0** | KV của prompt của Agent 1, **không** thêm bước latent |
| **B_m** | KV của prompt + m bước latent của Agent 1 |
| **E40** | Như B40 nhưng KV lấy từ **một câu khác** (kiểm tra "KV có đặc thù cho câu hỏi không") |
| **L_m / Lp_m** | Chỉ giữ latent, che hết prompt (L: vị trí đánh lại từ đầu, giống `--latent_only` của repo; Lp: giữ chỉ số vị trí gốc). Cả hai làm model hỏng vì mất attention sink |
| **Lps_m** | Chỉ giữ latent **nhưng giữ prefix hệ thống** (chuẩn đúng để đo "latent một mình") |
| **LE/LpE/LpsE** | Như trên nhưng latent lấy từ câu khác |

### 2.6 Các ứng viên vector đưa vào bước kế tiếp (X1)
| Tên | Định nghĩa |
|---|---|
| **align** | Cách của repo: chuẩn hoá(h·W_a) co về chuẩn embedding trung bình |
| **snap** | E[argmax(LM head(h))]: decode ra từ rồi lấy embedding từ đó (cách text agent làm) — **tham chiếu** |
| **snap_rs** | `snap` co về cùng chuẩn với align (tách riêng ảnh hưởng của hướng so với chuẩn) |
| **soft** | Σ_v p_v E[v]: embedding kỳ vọng theo phân phối LM head |
| **rand** | Embedding của một từ ngẫu nhiên (sàn so sánh: vector vô nghĩa nhưng nằm đúng phân phối embedding) |

### 2.7 Ba cách đo độ quan trọng của một position z_j (X3)

| Ký hiệu | Cách tính | Trả lời câu hỏi |
|---|---|---|
| **A_j** (attention) | Trung bình trọng số attention của các token của receiver lên z_j | Receiver **nhìn** vào đâu? (quan sát) |
| **Δ_j** (knockout) | Che riêng z_j (mask, giữ RoPE), Δ_j = KL(p_đủ ‖ p_bỏ-z_j) | Receiver **cần** z_j không? (nhân quả) |
| **S_j** (swap) | Thay K/V của z_j bằng của z_j ở câu hỏi khác | Receiver cần **nội dung** hay chỉ cần "có một ô"? (**chưa chạy**) |

Attention không bằng quan trọng: một vị trí có thể được nhìn nhiều mà bỏ đi không sao, nên kết luận dựa vào Δ_j (và S_j), còn A_j chỉ quan sát.

### 2.8 Phép đo "cắt vùng" (E1)
Receiver đọc prompt của mình rồi viết một câu trả lời `resp` (greedy, 40 token) **với cache đầy đủ**. Mỗi lần cắt một vùng, ta **teacher-force** đúng câu `resp` đó và tính:

- **KL(p_đủ ‖ p_cắt)** theo từng token (đơn vị nats) rồi lấy trung bình: 0 = giống hệt; ≲0.01 coi như không đổi; ≥ 0.3 đổi rõ.
- **flip** = tỉ lệ token mà argmax đổi.
- **Đối chứng ngẫu nhiên**: cắt một tập ngẫu nhiên cùng kích thước, lấy từ các position còn thấy được ngoài prefix.

**Lưu ý quan trọng:** KL tính so với câu trả lời có cache đầy đủ nên **chỉ cho biết có đổi, không cho biết đổi tốt hay xấu**.

### 2.9 Các thước đo tổng hợp
- **Spearman ρ**: hai vector độ quan trọng có xếp hạng giống nhau không (1 = giống).
- **Gini**: mức tập trung (0 = phẳng, 1 = dồn vào một vị trí).
- **top-k share**: tỉ lệ tổng Δ nằm ở k vị trí lớn nhất.
- **EM / F1 / inc**: khớp chính xác / F1 / "câu trả lời có chứa đáp án".
- **Centred cosine** (E5c): cosine giữa các K/V sau khi trừ trung bình theo vị trí, để loại thành phần chung.

### 2.10 Lượng tử hoá nf4
Qwen3-4B (bf16 khoảng 8 GB) không vừa GPU 4 GB, nên chạy ở dạng nf4 của bitsandbytes (trọng số 4 bit, tính toán bf16): 2.65 GiB, đỉnh 3.34 GiB. Matrix `W_a` được tính trên CPU. Số liệu vì thế có thêm nhiễu lượng tử so với bản bf16.

---

## 3. Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| S, R | Agent gửi (sender) và nhận (receiver). Ví dụ S = Planner, R = Critic |
| P_S, P_P, P_C, P_R | Các position văn bản của prompt: của S, Planner, Critic, Refiner |
| z_j, Z_S | Position của bước latent thứ j; tập {z_1…z_m} của S (Z_P, Z_C, Z_R) |
| m | Số bước latent (`--latent_steps`) |
| h | Hidden state cuối của bước latent |
| W_a | Matrix realignment; `a = chuẩn hoá(h W_a)` |
| W_in, W_out | Matrix embedding vào, LM head (ra) |
| K, V | Key, value trong KV cache |
| A_j, Δ_j, S_j | Attention, knockout, swap của position j |
| KL | KL(p_đủ ‖ p_cắt), nats/token |
| H0…H4 | Các giả thuyết ở mục 4.3 |
| E0…E6 | Các thí nghiệm trong kế hoạch (mục 4.3) |

---

## 4. Lý do và thiết kế của từng thí nghiệm

### 4.1 X1: align so với decode+embed
**Câu hỏi của bạn:** nếu align latent thought đầu tiên sang input space, có giống với việc decode latent đó ra token rồi embed token đó không?
**Cách làm:** lấy hidden state đầu tiên h₁ của Qwen3-0.6B (cuối prompt), tạo các ứng viên align/snap/snap_rs/soft/rand (mục 2.6), rồi đo ba phần:
- **A, hình học:** cosine giữa `align` và embedding từ decode; từ đó có là hàng xóm gần nhất của `align` không.
- **B, chức năng:** cho từng ứng viên vào làm đầu vào của bước kế tiếp, so token kế tiếp, hidden state kế tiếp, và cặp K/V mà ứng viên ghi vào cache.
- **C, đầu-cuối:** Agent 1 chạy m = 1 với ứng viên đó, Agent 2 (chỉ thấy câu hỏi) nhận cache, so câu trả lời.

**Dữ liệu:** 3 bộ × 8 câu (reg_lookup, squad, hotpot).

### 4.2 X2: quét m cho KV relay
**Câu hỏi của bạn:** Agent 1 truyền thông tin ẩn về db hoặc phương trình cho Agent 2 qua KV với số bước latent m quét trong một phạm vi; xem kết quả sau khi Agent 2 trả lời.
**Cách làm:** Agent 2 chỉ thấy câu hỏi; thông tin chỉ có ở prompt của Agent 1. Quét m ∈ {0, 5, 10, 20, 40, 80} và các setting ở mục 2.5. Trả lời greedy, prompt buộc "luôn đoán".
**Dữ liệu:**
- Qwen3-0.6B: `reg_lookup_n20` (bảng 30 dòng, tra 1 ô) và `eq_linear_n20` (3 hàm tuyến tính, tính g(4)), n = 20 mỗi bộ.
- Qwen3-4B nf4: thang 7 mức khó (L1…L7), n = 6 mỗi mức, m ∈ {0, 10, 40, 80}.

### 4.3 X3: giả thuyết "receiver chỉ chú ý một số position"

| Giả thuyết | Nói đơn giản | Ủng hộ nếu | Bác bỏ nếu |
|---|---|---|---|
| **H0** | Receiver có dùng latent của sender | Bỏ Z_S gây KL lớn hơn bỏ m token ngẫu nhiên | Bỏ Z_S ≈ không đổi |
| **H1** | Chỉ ít vị trí thực sự cần (thưa) | 25% vị trí đầu theo Δ chiếm ≥ 70% tổng Δ; top-k hơn random-k | Δ phẳng; top-k ≈ random-k |
| **H2** | Vị trí cần phụ thuộc **role** | ρ giữa các role thấp hơn ρ giữa hai cách diễn đạt của cùng role | ρ giữa role ≈ ρ nhiễu |
| **H3** | Vị trí cần phụ thuộc **câu hỏi** | R²_prior < 0.5; mask từ câu khác kém mask riêng | Prior theo vị trí đủ giải thích |
| **H4** | Latent về sau lặp lại, ít thêm thông tin | Độ giống nhau giữa các bước tăng; probe/Δ không tăng theo j | Probe/Δ vẫn tăng ở bước muộn |

**Logic quyết định:** prune thích ứng theo role/câu hỏi chỉ đáng làm khi H1 đúng **và** (H2 hoặc H3) đúng. Nếu H1 đúng mà H2, H3 sai thì một mask cố định là đủ. Nếu H1 sai thì prune không giúp.

**Các thí nghiệm của kế hoạch:**

| # | Mục đích | Nội dung |
|---|---|---|
| E0 | Dụng cụ | Che vị trí giữ RoPE; swap K/V; ghi attention. Kiểm tra mask toàn 1 cho đầu ra giống đường chạy gốc của repo |
| E1 | H0 (cổng) | Mỗi receiver, cắt từng vùng (P, Z, cả hai) so với cắt ngẫu nhiên cùng cỡ |
| E2 | H1 (quan sát) | Hồ sơ attention theo vùng, theo j, theo dải layer; Gini |
| E3 | H1 (nhân quả) | Leave-one-out Δ_j; Spearman(A, Δ); đường cong prune k ∈ {1,2,4,8,16,40} |
| E4 | H2, H3 (trọng tâm) | Đổi role (critic/refiner/judger/trung tính/xáo/diễn đạt lại); đổi câu; chuyển mask giữa role và câu |
| E5 | Q1, H4 | (a) swap nội dung S_j; (b) probe ridge đọc a, b, x từ K/V; (c) độ giống nhau giữa các bước |
| E6 | Độ nhạy | Lặp E2–E4 theo m, kiểu feed, task, cỡ model |

**Thứ tự:** E0 → E1 (cổng) → E2+E3 → E4 → E5 → E6.

---

## 5. Thiết lập chung

| Mục | Giá trị |
|---|---|
| Phần cứng | GTX 1650 4 GB, RAM 16 GB, Windows 11 |
| Môi trường | torch 2.5.1+cu121, transformers 4.57.1, accelerate 1.7.0, bitsandbytes 0.45.5 (venv `.latentmas_test`) |
| Model | Qwen3-0.6B (bf16) cho X1, X2; Qwen3-4B nf4 cho X2 (thang khó) và X3 |
| Template | Không-thinking (khác mặc định của repo); decode greedy |
| Repo | `LatentMAS` nhánh `main` (đã vá, chưa push); các công cụ thí nghiệm nằm **ngoài repo** trong `kv_relay/` |
| X3 pilot | gsm8k test, n = 12, m = 40, attention eager, receiver viết 40 token |

---

## 6. Kết quả

### 6.1 X1: align so với decode+embed (Qwen3-0.6B, n = 8 mỗi bộ, bước latent đầu)

**Phần A, hình học.**

| Bộ | cos(align, E[từ decode]) | Từ decode là hàng xóm gần nhất của align | Khoảng cách tương đối ‖a−E‖/‖E‖ | cos(align, từ ngẫu nhiên) |
|---|---|---|---|---|
| reg_lookup | 0.270 | 100% | 1.39 | −0.008 |
| squad | 0.252 | 88% | 1.37 | −0.001 |
| hotpot | 0.255 | 88% | 1.38 | −0.014 |

Trong không gian 1024 chiều, cos ≈ 0.26 là tương quan yếu nhưng rõ so với ≈ 0 của từ ngẫu nhiên. Từ decode **vẫn là** hàng xóm gần nhất của vector align, nhưng khoảng cách còn lớn (‖a−E‖ ≈ 1.4‖E‖).

**Phần B, hiệu quả khi dùng làm đầu vào bước sau (so với `snap`).**

| Ứng viên | Token kế tiếp trùng `snap` (reg / squad / hotpot) | KL(snap‖X) (reg / squad / hotpot) | cos của V ghi vào cache (trung bình) |
|---|---|---|---|
| align | 0.38 / 0.00 / 0.25 | 3.31 / 4.86 / 5.38 | 0.27–0.34 |
| snap_rs | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 | 1.00 |
| soft | 1.00 / 0.88 / 1.00 | 0.00 / 0.13 / 0.00 | 0.96–1.00 |
| rand | 0.00 / 0.00 / 0.00 | 12.5 / 13.3 / 12.1 | 0.14–0.17 |

- `snap_rs` ≡ `snap`: **chuẩn vector không phải nguyên nhân**; khác biệt nằm ở **hướng**.
- `soft` gần như đồng nhất với `snap`; `align` thì không.
- K của `align` gần với `snap` (cos ≈ 0.88–0.90), V thì xa (≈ 0.3): hai vector đi qua các layer đầu giống nhau nhưng nội dung V khác.

**Phần C, đầu-cuối (m = 1).** EM của Agent 2 giống nhau ở mọi ứng viên (reg 0.62; squad 0.38; hotpot 0.25). Với m = 1 thì phép đo này không phân biệt được các ứng viên.

**Đối chiếu paper.** Paper chứng minh `W_a = (1/β)(W_outᵀW_out + λI)⁻¹W_outᵀW_in` (Eq. 32–35) là nghiệm của bài toán bình phương tối thiểu có chính quy hoá, và chỉ có một định lý về `W_a` (Thm A.1, chặn Wasserstein) với **giả thiết** e = Σσ_xW_in,x và h = βΣσ_xW_out,x. Paper không khẳng định vector align bằng embedding của token decode; Fig. 7 (ablation) chỉ báo cải thiện 2.3–5.3% trên 3 bộ không nêu tên. Với model tied như Qwen3-0.6B/1.7B/4B thì `W_a ≈ I/β` nên align chỉ là phép co chuẩn.

### 6.2 X2: KV relay, quét m

#### Qwen3-0.6B, n = 20 mỗi bộ (EM)

| Setting | eq_linear | reg_lookup |
|---|---|---|
| A (oracle) | 0.85 | 0.65 |
| C (không thông tin) | 0.00 | 0.00 |
| D (text relay) | 1.00 | 0.60 |
| B0 (KV prompt, không latent) | 0.70 | 0.75 |
| B5 / B10 | 0.70 / 0.70 | 0.70 / 0.75 |
| B20 | 0.75 | 0.65 |
| B40 | 0.75 | 0.60 |
| B80 | 0.60 | 0.45 |
| E40 (KV của câu khác) | 0.00 | 0.05 |
| L_m, Lp_m (che prompt) | 0.00 (mọi m) | 0.00 (mọi m) |
| Lps_m (che prompt, giữ prefix) | 0.00 (mọi m) | 0.00 (mọi m) |
| LpsE40 | 0.00 | 0.00 |

- **B0 đã bằng chứng minh KV của prompt chuyển thông tin.** E40 ≈ 0 chứng tỏ thông tin đặc thù từng câu.
- **m không giúp.** eq 0.70 → 0.75 (m = 20–40) → 0.60 (m = 80); reg 0.75 → 0.45 (m = 80). Ở reg m = 80 có 6 mục đúng→sai: 3 mục là trôi định dạng sang câu dài, 3 mục sai nội dung.
- **L/Lp phá hỏng Agent 2** (câu trả lời rỗng hoặc vô nghĩa như `**작`): che prompt làm mất attention sink. Vì vậy dùng Lps (giữ prefix) mới là phép đo hợp lệ. Chưa đối chiếu với đường code `--latent_only` thật của repo (repo cắt cache và đánh lại vị trí).
- **Lps: EM = 0 ở mọi m, và Lps với latent của câu khác (LpsE40) cho cùng kiểu kết quả** → latent không mang thông tin dùng được ở model 0.6B (câu trả lời kiểu "red" chung, không theo câu).

#### Qwen3-4B nf4, n = 6 mỗi mức (EM)

| Mức | A | C | D | B0 | B10 | B40 | B80 | E40 | Lps40 |
|---|---|---|---|---|---|---|---|---|---|
| L1 reg_lookup_r5 | 1.00 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| L2 reg_lookup_n30_8 | 1.00 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 0.83 | 0 | 0 |
| L3 eq_linear_n8 | 1.00 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| L4 eq_compose_n8 | 1.00 | 0 | 1.00 | 1.00 | 1.00 | 0.83 | 0.67 | 0 | 0 |
| L5 reg_2hop | 0.00 | 0 | 0.83 | 0.17 | 0.17 | 0.50 | 0.17 | 0.17 | 0 |
| L6 squad | 0.67 | 0 | 0.33 | 0.50 | 0.50 | 0.50 | 0.33 | 0 | 0 |
| L7 hotpot | 0.50 | 0.17 | 0.33 | 0.50 | 0.50 | 0.33 | 0.33 | 0.17 | 0.17 |

- B0 ≈ A ở hầu hết mức: **KV prompt đủ chuyển thông tin; latent không thêm gì**. m lớn có xu hướng làm giảm (L2, L4, L6, L7 ở B80).
- **L5 (reg_2hop)**: B40 = 0.50 cao hơn B0 = 0.17, nhưng độ dài trả lời tăng mạnh (a2_gen 7 → 85 token), tức Agent 2 chuyển sang suy luận từng bước; cải thiện này là **phong cách trả lời**, không phải thông tin mới (ghi chú trước đây của tôi, phân tích theo mẫu 6 câu).
- Lps40 ≈ 0 ở mọi mức; E40 ≈ 0 ở L1–L4 và L6, còn L5 (0.17) và L7 (0.17) ở mức chance. Riêng L7, Lps0 và Lps40 cũng 0.17 (mức chance của task này).

### 6.3 X3: pilot attention và knockout (Qwen3-4B nf4, gsm8k, n = 12, m = 40)

#### E0: kiểm tra dụng cụ
- Teacher-forced top-1 trùng với câu greedy: critic 0.987, refiner 0.992, judger 0.990.
- So lần forward của tôi (cache đầy đủ + mask, RoPE tường minh) với forward HF thông thường trên cache đã cắt: **KL = 4.4e-3 nats/token, lệch argmax 5.1% (2/40), max|Δlogp| = 2.39** → khớp trong nhiễu bf16/nf4.
- Câu văn bản của tôi và của repo khác nhau ở token thứ 3 của câu đầu tiên: top-3 logit là `' ['` 36.5, `'  \n'` 36.25 (cách nhau 0.25) → điểm hoà số học, không phải lỗi. Smoke test ở chế độ thinking thì hai câu trùng nhau.
- **Chưa làm:** phép thử swap với chính nó (do E5a chưa cài).

#### E1: cắt theo vùng (KL trung bình / trung vị; số câu có KL > 0.1; đối chứng ngẫu nhiên cùng cỡ)

| Receiver | Vùng cắt | Cỡ | KL TB | KL trung vị | Số câu > 0.1 | Ngẫu nhiên TB (trung vị) |
|---|---|---|---|---|---|---|
| Critic | P_P (prompt Planner) | 133 | 0.748 | 0.861 | 12/12 | (*) |
| Critic | **Z_P** | 40 | 0.190 | 0.054 | 4/12 | 0.108 (0.108) |
| Critic | tất cả | 173 | 0.916 | 0.925 | 12/12 | — |
| Refiner | P_P | 133 | 0.379 | 0.323 | 12/12 | (*) |
| Refiner | **Z_P** | 40 | 0.838 | 0.012 | 2/12 | 0.107 (0.029) |
| Refiner | P_C | 198 | 1.435 | 0.774 | 12/12 | (*) |
| Refiner | **Z_C** | 40 | 0.061 | 0.034 | 1/12 | 0.226 (0.087) |
| Refiner | tất cả Z (80) | 80 | 0.897 | 0.058 | 5/12 | 0.399 (0.136) |
| Refiner | tất cả | 412 | 2.311 | 0.924 | 12/12 | — |
| Judger | P_P | 133 | 0.201 | 0.177 | 7/12 | (*) |
| Judger | **Z_P** | 40 | **2.526** | 0.770 | 7/12 | 0.014 (0.014) |
| Judger | P_C | 198 | 0.042 | 0.029 | 1/12 | (*) |
| Judger | Z_C | 40 | 0.135 | 0.019 | 4/12 | 0.023 (0.010) |
| Judger | P_R | 184 | 0.069 | 0.027 | 3/12 | (*) |
| Judger | Z_R | 40 | 0.181 | 0.045 | 4/12 | 0.718 (0.009) |
| Judger | tất cả Z (120) | 120 | 2.876 | 0.773 | 7/12 | 0.037 (0.032) |
| Judger | tất cả | 636 | 3.484 | 1.707 | 12/12 | — |

(*) Đối chứng ngẫu nhiên của các vùng **lớn** (các vùng P_*) **không hợp lệ**: tập ứng viên (các position còn thấy được ngoài prefix) không đủ lớn so với vùng cần rút, nên mẫu ngẫu nhiên trùng hoặc gần trùng một vùng khác. Ví dụ ở critic, "ngẫu nhiên cỡ P_P" chỉ còn 40 position của Z_P để rút nên bằng đúng cắt Z_P (số liệu trong `records.json` trùng nhau); ở refiner và judger, "ngẫu nhiên cỡ tất cả P" thực chất là "tất cả Z". Chỉ so sánh với đối chứng ở các vùng Z (cỡ 40, 80, 120).

Đọc kết quả:
- **Critic, Refiner đọc chủ yếu phần văn bản.** Cắt Z_P không khác cắt 40 position ngẫu nhiên (critic 0.054 so với 0.108, refiner 0.012 so với 0.029); cắt P_P (critic) hoặc P_C (refiner) thì rõ rệt (12/12 câu > 0.1).
- **Judger: Z_P là vùng duy nhất vượt xa đối chứng** (trung bình 2.53 so với 0.014), nhưng hiệu ứng **không đều**: các câu 0, 3, 7, 8 có KL 5.8–7.6; các câu 4, 6, 10 có 0.55–2.2; 5 câu còn lại ≤ 0.02.
- **Hiệu ứng ở Judger là latent "gây hại", không phải "cung cấp thông tin"** (xem phần "Phân tích tiếp theo" bên dưới).
- Refiner có một giá trị ngoại lai (q8: cắt Z_P cho KL 9.75), nên trung bình (0.838) khác xa trung vị (0.012).

#### E2: hồ sơ attention (trung bình qua layer/head/token truy vấn)

| Receiver | self | prefix | P_P | Z_P | P_C | Z_C | P_R | Z_R |
|---|---|---|---|---|---|---|---|---|
| Critic | 39.3% | 43.4% | 14.9% | **2.3%** | — | — | — | — |
| Refiner | 34.2% | 40.1% | 9.1% | **1.0%** | 14.1% | 1.5% | — | — |
| Judger | 33.3% | 39.1% | 6.7% | **1.0%** | 6.8% | 0.6% | 10.1% | 2.4% |

Phân bố attention **bên trong** Z_P (40 vị trí):

| Receiver | Gini | Chia ba (đầu / giữa / cuối) | 5 vị trí đầu bảng (j) |
|---|---|---|---|
| Critic | 0.343 | 43% / 28% / 29% | 2, 13, 3, 12, 5 |
| Refiner | 0.401 | 44% / 29% / 27% | 3, 13, 2, 12, 14 |
| Judger | 0.491 | 41% / 28% / 31% | 3, 34, 13, 7, 40 |

- Latent của Planner chỉ nhận 1–2% attention; phần lớn dành cho prefix và token của chính receiver.
- Trong Z_P, một phần ba đầu nhận 41–44%, các vị trí 2, 3, 12, 13 lặp lại giữa các receiver (gợi ý attention theo vị trí, có thể theo cấu trúc, chưa phân biệt được với "nội dung").
- Gini theo dải layer (L0–11 / L12–23 / L24–35): critic 0.15 / 0.34 / 0.25; refiner 0.22 / 0.38 / 0.30; judger 0.35 / 0.40 / 0.29 → dải giữa tập trung nhất.
- **Chưa làm:** chuẩn K/V theo từng position (để tìm sink phụ).

#### E3: leave-one-out (mini)

*Critic, 4 câu đầu:*

| Câu | Σ Δ_j | max Δ_j (vị trí) | Gini | Top-10 chiếm | Spearman(A, Δ) |
|---|---|---|---|---|---|
| q0 | 0.499 | 0.119 (j=40) | 0.550 | 66% | +0.115 |
| q1 | 0.165 | 0.012 (j=6) | 0.338 | 47% | +0.182 |
| q2 | 0.031 | 0.003 (j=38) | 0.451 | 59% | +0.129 |
| q3 | 0.164 | 0.012 (j=31) | 0.231 | 39% | +0.324 |

Δ_j nhỏ và trải đều; attention là chỉ báo yếu của độ quan trọng (ρ từ +0.12 đến +0.32). Trung bình theo vị trí có đỉnh ở j = 5, 34, 40.

*Judger, 6 câu (`attn_followup.py` phần B):*

| Câu | KL khi cắt hết Z_P | Σ Δ_j đơn lẻ | Vị trí chính (j) | Top-3 chiếm | Câu trả lời với cache đầy đủ | Khi cắt Z_P |
|---|---|---|---|---|---|---|
| q0 | 6.75 | 2.38 | 40, 34, 28 | 93% | "The question is: Janet's ducks lay   eggs…" (lặp lại đề) | "To solve the problem, we need to determine…" |
| q3 | 7.57 | 7.12 | **31**, 7, 26 | 99% (z_31 một mình 98%) | "\n\n\n…The question is::…" | "To solve the problem, we can break it down…" |
| q7 | 6.35 | 1.91 | 25, 12, 6 | 78% | " is a helpful assistant and now output…" | "To solve the problem, we need to calculate…" |
| q8 | 5.83 | 3.34 | 5, 7, 30 | 60% | "\n\n step-by step by step by step…" | "To solve the problem, we need to calculate…" |
| q1 | 0.005 | 0.050 | 17, 28, 27 | 13% | bình thường | bình thường (giống) |
| q2 | 0.004 | 0.069 | 40, 14, 18 | 16% | bình thường | bình thường (giống) |

("Top-3 chiếm" tính trên **tổng các Δ_j đơn lẻ**; tổng này không bằng KL khi cắt hết vì các vị trí tương tác phi tuyến.)

Ở 4 câu đầu, câu trả lời của Judger với **cache đầy đủ bị hỏng** (lặp đề, dòng trống, "step by step by step", chép lại chỉ dẫn hệ thống), còn khi cắt Z_P thì trả lời bình thường. KL lớn vì vậy nghĩa là "latent làm hỏng Judger", không phải "latent cung cấp thông tin". Ở q4, q6, q10 (KL 2.2, 0.99, 0.55) câu trả lời với cache đầy đủ bắt đầu bình thường; tôi chưa kiểm tra cụ thể nguyên nhân.

#### E5c-lite: độ giống nhau giữa các bước latent của Planner (K/V đã trừ trung bình, tại layer 9/18/27)

| | K (L9 / L18 / L27) | V (L9 / L18 / L27) |
|---|---|---|
| Cặp kề nhau, một phần ba đầu | 0.48 / 0.52 / 0.54 | 0.42 / 0.45 / 0.41 |
| Cặp kề nhau, một phần ba cuối | −0.01 / −0.01 / 0.07 | −0.09 / −0.14 / −0.09 |
| Đầu so với cuối | −0.14 / −0.15 / −0.16 | −0.12 / −0.11 / −0.12 |
| Trung bình ngoài đường chéo | −0.02 | −0.01 |

→ Không thấy tín hiệu "latent muộn lặp lại nhau" trong K/V đã trừ trung bình (khác với quan sát trước đó trên hidden state ở không gian từ ở model 0.6B). Phép đo này là một dạng gần đúng; chưa đo hạng hiệu dụng.

---

## 7. Thống kê các thí nghiệm

| Mã | Thí nghiệm | Model | Mẫu | Trạng thái | Kết quả chính |
|---|---|---|---|---|---|
| X1-A | Hình học align và từ decode | 0.6B | 3 bộ × 8 | Xong | cos ≈ 0.26; từ decode là hàng xóm gần nhất 88–100% |
| X1-B | Token kế tiếp với từng ứng viên | 0.6B | 3 bộ × 8 | Xong | align trùng snap 0–38%; soft 88–100%; snap_rs ≡ snap |
| X1-C | Đầu-cuối m = 1 | 0.6B | 3 bộ × 8 | Xong | Không phân biệt được |
| X2-a | Quét m, db và phương trình | 0.6B | 2 bộ × 20 | Xong | B0 đã đủ; m không giúp; Lps EM = 0 |
| X2-b | Latent-only (L, Lp, Lps) | 0.6B | 2 bộ × 20 | Xong | L/Lp hỏng (mất sink); Lps = 0 |
| X2-c | Thang khó 7 mức | 4B nf4 | 7 × 6 | Xong | B0 ≈ A; m lớn làm giảm hoặc đổi phong cách |
| E0 | Dụng cụ attention | 4B nf4 | 12 | Một phần | KL 4.4e-3 so với repo (nhiễu); chưa swap |
| E1 | Cắt theo vùng | 4B nf4 | 12 | Xong | Critic/Refiner ≈ ngẫu nhiên; Judger: Z_P gây hỏng |
| E2 | Hồ sơ attention | 4B nf4 | 12 (+30 ở P3) | Xong | Z_P 1–2%; chuẩn K/V đã đo ở P3 |
| E3 | Leave-one-out | 4B nf4 | 4 (critic), 6 (judger) | Một phần | Critic trải đều; Judger 1–3 vị trí; đường cong prune xấp xỉ bằng P2 (30 câu) |
| E4 (= P4) | Đổi role, đổi câu, chuyển mask top-4 | 4B nf4 | 30 | Xong (rút gọn) | Critic → Judger chuyển được (KL 0,90 so với 1,17); câu trước → câu sau thì không (0,15) |
| E5a | Swap nội dung S_j | — | — | **Chưa** | — |
| E5b | Probe ridge | — | — | **Chưa** | — |
| E5c | Độ giống nhau giữa bước | 4B nf4 | 12 | Xong (lite) | Không thấy "muộn lặp lại" trong K/V |
| E6 | Quét m, feed, task, model | 4B nf4 | 30 (gsm8k), 3 × 16 (bất đối xứng) | Một phần | Quét m xong (mục 11.4.6, 11.4.5); chưa thử feed khác, template thinking, model khác |
| P1 | Độ chính xác đầu-cuối của Judger, 6 điều kiện | 4B nf4 | 30 | Xong | full 18/30; m0 28/30; solo 26/30; cutZ 26/30; cutZP 20/30; keepZP8 17/30 |
| P2 | Đường cong cắt tỉa (attention, ‖K‖, ‖V‖, ngẫu nhiên) | 4B nf4 | 30 | Xong | Chỉ attention tìm được vị trí; k = 1 chiếm 57% hiệu ứng ở câu bị ảnh hưởng |
| P3 | Chuẩn K, V theo vị trí | 4B nf4 | 30 | Xong | Không có ngoại lai; Spearman(attention, ‖K‖) = −0,45 |
| Q1 | Bất đối xứng, nhiều item (A, C, D, B0, B10, B40, B80, E40, Lps40) | 4B nf4 | 3 × 16 | Xong | B0 ≈ B10 ≈ B40 ≈ A; B80 giảm; Lps40 = 0; E40 ≈ 0 |
| M | Quét m cho relay đầy đủ (gsm8k) | 4B nf4 | 30 × 5 giá trị m | Xong | 28 / 26 / 21 / 18 / 7 ở m = 0 / 10 / 20 / 40 / 80 |
| P1/M đối chiếu dtype | P1 và quét m trên cùng checkpoint GSM8K | 0.6B BF16 / NF4 | 30 câu mỗi cấu hình | Xong | full trừ m0: BF16 -3, NF4 -5 câu đúng (11.4.8) |
| Đối chiếu gần paper | Pipeline repo, thinking bật | 0.6B BF16 local; 4B BF16 server dự kiến | Pilot 2 câu, seed 1; 30 câu mỗi job | 5/6 job n=30 hoàn thành; TextMAS OOM sau 5 câu | Baseline/Judger riêng/m10 20/30, prompt KV 1/30, m40 16/30 (mục 11.4.12) |
| Q1-public | SQuAD và HotpotQA tách riêng, latent relay trước TextMAS | 4B NF4 | 8 câu mỗi bộ | Xong | SQuAD B0/B10/B40 4/8, D 3/8; HotpotQA B0/B10 4/8, B40/D 3/8 (mục 11.4.13) |
| Q1-public-48 | Quét m nhỏ trên hai benchmark công khai, text relay | 4B NF4 | 48 câu mỗi bộ | Đang chạy local | B0/B2/B5/B10/B20 trước, D sau (mục 11.4.14) |
| P1–P4 đối chiếu giả thuyết | Phân tích bổ sung trên log cùng câu hỏi | 4B NF4, 0.6B BF16/NF4 | 30 câu mỗi cấu hình | Xong | KL > 0,5 ở 13/30, 3/28, 0/30. Các lỗi trên 0.6B không được phát hiện bằng ngưỡng KL này (11.4.10) |
| Kiểm toán điểm và chi phí | Chấm lại theo parser của repo và tiêu chí có boxed/kết thúc; so câu bị hại qua dtype và thời gian relay bất đối xứng | Cùng log ở trên | 30 câu mỗi cấu hình; 3 × 16 item bất đối xứng | Xong | Giảm accuracy ở m40 giữ sau khi chấm chặt. B0 và D cùng 47/48, thời gian ghi trong log của B0 thấp hơn D ở cả ba bộ (11.4.11) |

---

## 8. Đối chiếu giả thuyết

| | Bằng chứng (pilot mục 6.3 và giai đoạn 2 mục 11) | Đánh giá |
|---|---|---|
| **H0** (receiver dùng latent) | Cắt Z_P đổi mạnh đầu ra Judger ở 13/30 câu 4B NF4. Full m40 trừ m0 giảm 10 câu đúng ở 4B NF4, 3 ở 0.6B BF16, 5 ở 0.6B NF4. Pipeline thinking 0.6B BF16 n=30: m10 20/30 so prompt KV 1/30, Judger riêng 20/30; boxed hoàn chỉnh 18/30, 1/30, 20/30 tương ứng. | Latent ảnh hưởng đến đầu ra Judger. Hiệu ứng tổng hợp phụ thuộc thiết lập. Trong pipeline thinking, m10 khôi phục phần lớn accuracy mất do prompt relay; chưa cho thấy lợi ích so Judger riêng (11.4.8–11.4.12) |
| **H1** (thưa) | 4B NF4: 13/30 câu KL > 0,5, cắt top-1 tạo 57% hiệu ứng và top-4 tạo 70%. 0.6B BF16: 3/28 câu đạt ngưỡng, top-1 88% và top-4 97% trên 3 câu. 0.6B NF4: 0/30 đạt ngưỡng. | Có bằng chứng tập trung hiệu ứng KL ở 4B và một số câu BF16. Chưa xác nhận được vị trí gây lỗi đáp án bằng accuracy (11.4.10) |
| **H2** (theo role) | Spearman trung vị giữa Critic và Judger trên 4B NF4, 0.6B BF16 và 0.6B NF4 lần lượt 0,88; 0,84; 0,80. Mask của Critic có hiệu ứng KL gần mask Judger trên cả ba cấu hình (11.4.10). | Chưa ủng hộ ở mức vị trí trong các role đã đo |
| **H3** (theo câu hỏi) | Mask của câu trước tạo KL 0,148/0,0014/0,0062, so với mask Judger cùng câu 1,057/0,0876/0,0103 trên các tập so khớp (n = 29/25/29). | Có bằng chứng mask phụ thuộc câu hỏi. Hiệu quả đầu-cuối chưa được đo, đặc biệt với 0.6B NF4 có KL nhỏ |
| **H4** (muộn lặp lại) | K/V đã trừ trung bình: muộn không giống nhau (cos ≈ 0) (pilot). | **Không thấy** trong K/V |
| H5 mới (vị trí hại là điểm ngoại lai / sink phụ) | Chuẩn K top-4 theo attention thấp hơn trung bình Z_P ở cả ba cấu hình. Spearman(attention, ‖K‖) là −0,45/−0,71/−0,59. Chuẩn V của top-4 lại cao hơn trung bình Z_P ở 0.6B (11.4.10). | Chưa thấy ngoại lai chuẩn K lớn; cần đánh giá ý nghĩa chuẩn V và nội dung trên 0.6B |
| Q1 (mã hoá gì) | 4B NF4, 48 item bất đối xứng synthetic: B0 = D = 47/48, B40 = 46/48, Lps40 = 0/48. B40 không cứu item nào khi B0 sai (11.4.11). | Prompt KV đủ truyền dữ kiện trong phần lớn item đã thử. Đang mở rộng riêng SQuAD/HotpotQA (11.4.13). Chưa có probe E5b để xác định latent mã hoá gì |
| H6 (relay KV ảnh hưởng đến chế độ thinking) | Pipeline 0.6B BF16, seed 1, n=30: Judger riêng 20/30, prompt KV m0 1/30, m10 20/30. Số câu đóng `</think>` ngay lần lượt 0/30, 30/30, 0/30. Hai nhãn Original Plan/Feedback lần lượt 0/30, 30/30, 28/30. | Latent m10 khôi phục reasoning và accuracy so với prompt KV m0 trong thiết lập đã chạy. Cần ablation template để xác định nguyên nhân; chờ m40 và các baseline |

Trong thiết lập probe non-thinking, latent giảm accuracy khi m tăng. Pipeline thinking (11.4.12, 0.6B BF16, n=30) cho thấy m10 cải thiện 19 câu so với prompt KV m0, không có câu chuyển từ đúng sang sai. So với Judger riêng, m10 sửa 4 câu và làm sai 4 câu, cùng đạt 20/30. H0 cần được kiểm tra theo cả accuracy và thay đổi hành vi thinking. Kết quả cho thấy hiệu ứng phụ thuộc thiết lập; chưa đo đủ m40, baseline, TextMAS hay nhiều seed.

---

## 9. Hạn chế và lưu ý

**Cập nhật 18/12/2026:** Các mục 11.4.8–11.4.11 đã bổ sung 0.6B BF16/NF4 với cùng 30 câu, kiểm tra chấm chặt và phân tích chi phí. Các nhận xét cũ về một model ở dưới mô tả phạm vi thí nghiệm ban đầu. Vẫn thiếu đối chiếu thinking, 4B BF16 và benchmark ở quy mô paper. Thời gian bất đối xứng lấy tại cùng máy, chưa đo chi phí truyền cache giữa thiết bị.

1. **Mẫu nhỏ** (n = 6–30), một task cho X3 và giai đoạn 2 (gsm8k), một model (Qwen3-4B nf4) cho phần đầu-cuối. Chỉ có sign test thô, không có khoảng tin cậy hay nhiều seed (greedy nên seed không đổi kết quả, nhưng tập câu hỏi thì có).
2. **Lượng tử nf4** cho Qwen3-4B và **template không-thinking** (khác mặc định của repo). Chưa biết việc Judger bị hỏng phụ thuộc bao nhiêu vào hai điều này và vào m = 40. Smoke test chế độ thinking với m = 10 cho câu trả lời bình thường (chưa chạy đầy đủ).
3. **KL so với câu trả lời có cache đầy đủ** không phân biệt "latent giúp" với "latent hại", và dự báo kém thiệt hại về đáp án (mục 11.4.2). **Accuracy cuối** đã đo ở giai đoạn 2 cho gsm8k (30 câu) và các bộ bất đối xứng, nhưng chỉ ở một thiết lập.
4. **Đối chứng ngẫu nhiên** chỉ hợp lệ ở các vùng cỡ 40 (mục 6.3, E1).
5. Nguyên nhân latent gây hỏng **chưa rõ**. Giả thuyết "vector có chuẩn bất thường kiểu attention sink" đã bị bác ở P3 (mục 11.4.3). Còn lại: hướng của key (căn thẳng hàng với query), nội dung của latent, hoặc ảnh hưởng của lượng tử nf4 và template non-thinking lên các vector ngoài phân phối. Chưa có thí nghiệm tách các khả năng này.
6. Các số trong **các run cũ** (`runs/guess` v.v.) được chấm bằng `_norm` cũ (chưa gỡ `\text{}`); chỉ các run sweep trong báo cáo này dùng bản đã sửa.
7. Nhận xét ở X2 về model 0.6B không tự suy ra cho model lớn hơn; ở 4B, thang khó vẫn cho kết luận tương tự (B0 ≈ A) nhưng n = 6.
8. Chưa đối chiếu L/Lp với đường code `--latent_only` thật của repo.
9. Một tiến trình pilot bị dừng khi phiên Claude kết thúc, nên chạy lại bằng `--resume`: hai câu đầu nằm ở `pilot_4b_part1.log`, mười câu còn lại ở `pilot_4b.log`; `records.json` có đủ 12 câu.
10. **Thiết lập khác paper.** Paper và repo mặc định dùng model lớn hơn, bf16 và (với Qwen3) có thể ở chế độ thinking; ở đây là nf4, non-thinking, câu trả lời giới hạn 384 token, prompt Judger của repo. Kết quả "latent làm giảm" **chưa mâu thuẫn trực tiếp** với paper cho đến khi chạy lại ở thiết lập gần paper (mục 11.5, việc 1 và 2).
11. Ở giai đoạn 2, 12 câu đầu trùng với pilot và cho KL giống đến 3 chữ số, nên hai lần chạy nhất quán; nhưng chỉ có một lần chạy cho mỗi điều kiện đầu-cuối.

---

## 10. Danh sách việc đề xuất ban đầu và trạng thái sau giai đoạn 2

| Việc đề xuất ở bản đầu | Trạng thái | Ở đâu |
|---|---|---|
| 1. Accuracy cuối của Judger (đầy đủ / cắt Z_P / cắt vị trí "độc") | **Xong** (m = 40; cắt vị trí độc chưa đo đầu-cuối, chỉ có KL) | 11.4.1 |
| 2. Chuẩn K/V theo vị trí | **Xong** | 11.4.3 |
| 3. Template thinking và m khác | m khác: **xong** (10, 20, 40, 80); thinking: **chưa** | 11.4.6, 11.5 |
| 4. E4: đổi role, đổi câu, chuyển mask | **Xong bản rút gọn** (Critic → Judger, câu trước → câu sau); chưa có role "trung tính/xáo/diễn đạt lại" và R²_prior | 11.4.4 |
| 5. E5a, E5b (swap nội dung, probe ridge) | **Chưa** | 11.5 |
| 6. Đường cong prune | **Xong bản KL** (attention, ‖K‖, ‖V‖, ngẫu nhiên); chưa có last-k, first-k, stride, và chưa đo bằng accuracy | 11.4.2 |
| 7. Phân tích `W_a` ở model untied | **Chưa** | 11.5 |

Câu hỏi mở còn lại ở `KV_ATTENTION_EXPERIMENTS_VI.md` mục 9 (model/server, task, thước đo, sequential/hierarchical, prompt role). Kế hoạch mới nằm ở mục 11.5.

---

## 11. Giai đoạn 2: thí nghiệm bổ sung, kết quả và kế hoạch tiếp theo

### 11.1 Vì sao cần giai đoạn 2

Pilot ở mục 6.3 để lại bốn khoảng trống (mục 9, các điểm 1, 3, 5 và mục 10):

1. Mới có **KL**, chưa có **độ chính xác đầu-cuối**; KL không phân biệt latent giúp hay hại.
2. **n quá nhỏ** (12 câu, và chỉ 2 câu trong notebook) nên chưa biết hiện tượng "Judger bị hỏng bởi Z_P" phổ biến cỡ nào.
3. Chưa kiểm tra **cơ chế**: vị trí gây hỏng có phải điểm ngoại lai về chuẩn K/V không? Chưa có đường cong cắt tỉa.
4. Chưa làm **E4** (mặt nạ có chuyển được giữa role và giữa câu hỏi không), tức phần trọng tâm của giả thuyết H2/H3.

### 11.2 Thiết kế

Tất cả P1–P4 nằm trong một script, [kv_phase2.py](kv_relay/kv_phase2.py), dùng lại `Probe` của pilot (cùng pipeline, cùng cách cắt = che attention, giữ nguyên RoPE). Tổng hợp và vẽ hình bằng [phase2_report.py](kv_relay/phase2_report.py). Receiver là **Judger** (nơi pilot thấy hiệu ứng lớn nhất).

| Mã | Câu hỏi | Điều kiện / phép đo | Mẫu |
|---|---|---|---|
| **P1** | Latent giúp, vô ích hay hại về **đáp án cuối**? | Judger trả lời greedy tối đa 384 token trong 6 điều kiện: `solo` (không cache), `m0` (chỉ KV của prompt, 0 bước latent), `full` (m = 40), `cutZ` (che mọi latent), `cutZP` (che latent của Planner), `keepZP8` (chỉ giữ 8 latent của Planner được chú ý nhiều nhất). Chấm bằng đúng hàm của repo (`\boxed{}` cuối, nếu không thì số cuối). Ghi thêm: có kết thúc không, có `\boxed` không, tỉ lệ bigram khác nhau (thấp = lặp/echo) | 30 câu gsm8k (12 câu đầu trùng pilot, dùng để đối chiếu) |
| **P2** | Hiệu ứng tập trung ở vài vị trí không, và proxy nào tìm ra chúng? | Cắt k vị trí Z_P, k ∈ {1, 2, 4, 8, 16, 40}, chọn theo: attention cao nhất, ‖K‖ lớn nhất, ‖V‖ lớn nhất, ngẫu nhiên (3 lần). Đo KL trên 40 token đầu của câu trả lời `full` | như trên |
| **P3** | Vị trí quan trọng có phải điểm ngoại lai (kiểu attention sink) không? | ‖K‖, ‖V‖ ở từng slot của cache (trung bình lớp và head); Spearman(attention, ‖K‖); giao của top-4 theo attention và theo ‖K‖ | như trên |
| **P4** (= E4 rút gọn) | Mặt nạ có chuyển được giữa role và giữa câu hỏi không? | Cắt 4 vị trí lấy từ: attention của chính Judger / attention của **Critic** trên cùng câu / attention của Judger ở **câu trước** / ngẫu nhiên. Đo KL trên Judger | như trên |
| **Q1** | Với tác vụ bất đối xứng, B0 so với B40, B80, Lps40 khi tăng số item thì sao? | `run_asym.py`, Qwen3-4B nf4, non-thinking, terse, greedy; settings A, C, D, B0, B10, B40, B80, E40, Lps40 | 3 bộ × 16 item (`eq_linear_n20`, `eq_compose_n20`, `reg_lookup_n20`) |

Cấu hình: Qwen3-4B nf4, m = 40, `--resp_len 40`, `--max_new 384`, seed 0. Lệnh chạy: [run_phase2.sh](kv_relay/run_phase2.sh) (P1–P4 trước, Q1 sau). Ước tính 2–3 giờ cho P1–P4 và khoảng 1 giờ cho Q1. Kết quả ghi vào `kv_relay/runs/phase2/{gsm8k_4b, asym_4b}`; script có thể chạy lại bằng cách resume.

Một lưu ý khi đọc P1: ở gsm8k, prompt của cả bốn agent đều **chứa câu hỏi**, nên `solo` và `m0` khác nhau rất ít về thông tin. Mọi thông tin thêm chỉ đến từ latent. Vì vậy `full` so với `m0` là phép so sánh sạch nhất cho câu hỏi "latent có giúp không".

### 11.3 Tiêu chí đọc kết quả (viết trước khi thấy số liệu)

| Quan sát | Diễn giải |
|---|---|
| `full` > `m0` và `full` > `cutZ` rõ ràng | Latent giúp ở m = 40 |
| `full` ≈ `m0` ≈ `cutZ` | Latent vô ích trong thiết lập này |
| `full` < `m0` hoặc `cutZP` > `full` | Latent hại (phù hợp với hiện tượng Judger lặp lại câu hỏi) |
| `keepZP8` ≈ `cutZP` ≠ `full` | Hiệu ứng nằm ở vài vị trí, và giữ 8 vị trí được chú ý nhiều không đủ để khôi phục `full` |
| P2: cắt top-k theo attention ≫ ngẫu nhiên ở k nhỏ | Ảnh hưởng tập trung vào vài vị trí và attention định vị được chúng |
| P2: attention ≈ ‖K‖ ≈ ngẫu nhiên | Không có proxy rẻ nào tìm được vị trí quan trọng; cần Δ_j (tốn kém) |
| P3: vị trí quan trọng có ‖K‖ lệch rõ so với phần còn lại | Cơ chế kiểu sink/ngoại lai |
| P3: không lệch | Giải thích phải là về nội dung (ví dụ latent kéo Judger sang "chép lại câu hỏi") |
| P4: `own` ≈ `critic_same_q` ≫ `prev_question` ≈ ngẫu nhiên | Mặt nạ theo **câu hỏi**, không theo role (H3 đúng, H2 sai ở mức position) |
| Q1: B40 ≈ B0 ≥ Lps40 trên cả ba bộ | Latent không thêm thông tin; kênh mang tin là KV của text |

### 11.4 Kết quả

Phần P1–P4 đã chạy xong (30 câu gsm8k, Qwen3-4B nf4, m = 40, non-thinking, greedy). Số liệu thô: `kv_relay/runs/phase2/gsm8k_4b/records.jsonl`; bảng tóm tắt: `summary.txt`; hình: `figs/`. Đối chiếu: KL khi cắt toàn bộ Z_P của 12 câu đầu **trùng pilot đến 3 chữ số** (ví dụ câu 0: 6,748; câu 3: 7,571), nên hai lần chạy nhất quán.

#### 11.4.1 P1: độ chính xác đầu-cuối của Judger

| Điều kiện | Đúng | Kết thúc trong 384 token | Có `\boxed` | Bigram khác nhau (cao = ít lặp) |
|---|---|---|---|---|
| solo (không relay) | 26/30 | 90% | 93% | 0,81 |
| m0 (chỉ KV của prompt) | **28/30** | 100% | 100% | 0,81 |
| **full (m = 40)** | **18/30** | 70% | 67% | 0,70 |
| cắt mọi latent (cutZ) | 26/30 | 90% | 90% | 0,80 |
| cắt Z_P (cutZP) | 20/30 | 87% | 70% | 0,77 |
| giữ top-8 Z_P (keepZP8) | 17/30 | 73% | 77% | 0,71 |

![độ chính xác đầu-cuối](kv_relay/runs/phase2/gsm8k_4b/figs/p1_accuracy.png)

So sánh theo cặp (số câu chỉ bên này đúng : chỉ bên kia đúng; sign test hai phía chỉ để thấy mức bất đối xứng, không phải kiểm định chặt chẽ):

| Cặp | Kết quả | p |
|---|---|---|
| full : m0 | **0 : 10** | 0,002 |
| full : solo | 1 : 9 | 0,022 |
| full : cutZ | 1 : 9 | 0,022 |
| full : cutZP | 4 : 6 | 0,75 |
| cutZP : solo | 1 : 7 | 0,07 |
| m0 : solo | 2 : 0 | 0,5 |

Đọc kết quả:

1. **Latent làm giảm độ chính xác ở thiết lập này.** Không có câu nào relay đầy đủ đúng mà m0 sai; có 10 câu ngược lại (câu 0, 3, 6, 8, 11, 13, 16, 19, 20, 21).
2. **KV của prompt thì vô hại.** m0 ≥ solo (28 so với 26, hai câu hơn thuộc về nhiễu). Phần "text" của relay không làm hỏng gì, và ở gsm8k cũng không thêm thông tin vì prompt của cả bốn agent đều có câu hỏi.
3. **Hỏng chủ yếu là lặp hoặc trượt khỏi bài, ít khi là chép lại câu hỏi.** Trong 12 câu `full` sai, 9 câu không kết thúc trong 384 token và không có `\boxed`; 6 câu có tỉ lệ bigram khác nhau dưới 0,6. Chỉ 2/30 câu trả lời `full` bắt đầu bằng "The question is…" (các điều kiện khác: 0 hoặc 1). Nhận định ở bản trước, "Judger chép lại câu hỏi", chỉ đúng cho một phần nhỏ trường hợp.
4. **Latent của Critic và Refiner cũng gây hại, không chỉ Z_P.** Chỉ cắt Z_P (cutZP) vẫn cho 20/30 và 70% có `\boxed`, trong khi cắt mọi latent đạt 26/30 và sạch như solo.
5. **Giữ 8 vị trí được chú ý nhiều nhất không cứu được** (keepZP8 17/30, ngang `full`): phần gây hại nằm đúng ở các vị trí được chú ý nhiều.

#### 11.4.2 P2: đường cong cắt tỉa (KL trên 40 token đầu, Judger)

| k vị trí Z_P bị cắt | attention top-k: TB / median | ‖K‖ top-k | ‖V‖ top-k | ngẫu nhiên |
|---|---|---|---|---|
| 1 | **0,882** / 0,010 | 0,003 / 0,001 | 0,002 / 0,001 | 0,050 / 0,001 |
| 2 | 1,119 / 0,013 | 0,006 / 0,002 | 0,002 / 0,001 | 0,052 / 0,002 |
| 4 | 1,174 / 0,012 | 0,050 / 0,002 | 0,002 / 0,001 | 0,075 / 0,002 |
| 8 | 1,541 / 0,015 | 0,062 / 0,002 | 0,003 / 0,002 | 0,343 / 0,004 |
| 16 | 1,577 / 0,015 | 0,718 / 0,006 | 0,144 / 0,003 | 0,594 / 0,006 |
| 40 (toàn bộ Z_P) | 1,628 / 0,017 | = | = | = |

![đường cong cắt tỉa](kv_relay/runs/phase2/gsm8k_4b/figs/p2_prune_curves.png)

1. **Phân bố hai đỉnh.** 13/30 câu có KL(cắt toàn bộ Z_P) lớn hơn 0,5; 17 câu còn lại gần 0 (median 0,017). Z_P hoặc không ảnh hưởng gì, hoặc ảnh hưởng rất lớn.
2. **Ở các câu có ảnh hưởng, nó tập trung vào vài vị trí.** Trong 13 câu đó, cắt đúng **1** vị trí được chú ý nhiều nhất đã tạo ra trung bình 57% hiệu ứng của việc cắt toàn bộ Z_P; **4** vị trí tạo ra 70%. Các đường của từng câu (hình phải) gần như phẳng từ k = 1.
3. **Chỉ attention tìm được các vị trí này.** Cắt k = 1 theo attention cho KL trung bình 0,88, so với 0,003 theo ‖K‖, 0,002 theo ‖V‖ và 0,05 khi chọn ngẫu nhiên.
4. **KL trên 40 token đầu dự báo kém thiệt hại về đáp án.** Trong 13 câu có KL > 0,5, chỉ 6 câu là "full sai, m0 đúng"; ngược lại 4 trong 10 câu bị hại có KL ≤ 0,5 (ví dụ câu 11 chỉ có KL 0,016). Có hai nguyên nhân: nhiều câu đổi phong cách nhưng vẫn ra đáp án đúng, và có những câu hỏng muộn (sau token thứ 40). Vì vậy **P1 mới là phép đo đáng tin; KL chỉ là chẩn đoán phụ**.

#### 11.4.3 P3: chuẩn K, V theo vị trí

| | ‖K‖ | ‖V‖ |
|---|---|---|
| prefix (system) | 27,48 | |
| text (P_P, P_C, P_R) | 28,94 | 11,03 |
| latent Z_P (trung bình) | 27,84 | 10,99 |
| 4 latent Z_P được chú ý nhiều nhất | **27,32** | |

Spearman(attention, ‖K‖) trên 40 vị trí Z_P: trung bình **−0,45** (từng câu từ −0,86 đến +0,19). Giao của top-4 theo attention và theo ‖K‖: 0,33/4 (ngẫu nhiên kỳ vọng 0,4).

![chuẩn K và attention](kv_relay/runs/phase2/gsm8k_4b/figs/p3_knorm_attention.png)

**Giả thuyết "vị trí gây hại là điểm ngoại lai kiểu attention sink" không được ủng hộ.** Vị trí được chú ý nhiều có chuẩn K nhỏ hơn mức trung bình, không lớn hơn, và chuẩn V không khác. Cơ chế nghiêng về **hướng** của key (căn thẳng hàng với query của Judger) hơn là độ lớn. Điều này giải thích vì sao chỉ attention, chứ không phải chuẩn, tìm được vị trí.

#### 11.4.4 P4: mặt nạ có chuyển được không (cắt 4 vị trí, KL trên Judger)

| Nguồn của 4 vị trí | KL trung bình | median | n |
|---|---|---|---|
| attention của chính Judger (own) | 1,174 | 0,012 | 30 |
| attention của **Critic**, cùng câu | **0,897** | 0,011 | 30 |
| attention của Judger ở **câu trước** | 0,148 | 0,002 | 29 |
| (own, trên cùng 29 câu đó) | (1,057) | (0,011) | |
| ngẫu nhiên | 0,075 | 0,002 | 30 |

![chuyển mặt nạ](kv_relay/runs/phase2/gsm8k_4b/figs/p4_mask_transfer.png)

- **Chuyển được giữa role.** Hồ sơ attention của Judger và Critic trên cùng câu có Spearman trung bình +0,84 (median 0,88), và mặt nạ lấy từ Critic cắt đúng các vị trí gây hại (0,90, gần với 1,17).
- **Không chuyển được giữa các câu hỏi.** Mặt nạ của câu trước chỉ cho 0,148, bằng 14% mức của mặt nạ đúng, và gần mức ngẫu nhiên. Giao top-4 giữa hai câu liên tiếp là 0,59/4 (ngẫu nhiên 0,4). Vị trí được chú ý nhiều nhất thay đổi theo câu hỏi, chỉ hơi nghiêng về các vị trí đầu (vị trí 3 đến 5 chiếm 9/30 câu).
- **Phù hợp với giả thuyết H3 (theo câu hỏi), và trái với H2 ở mức vị trí (theo role).** Lưu ý: chuyển được giữa role một phần vì Judger và Critic đọc cùng một cache Z_P, nên cùng "thấy" các key nổi bật.

#### 11.4.5 Q1: tác vụ bất đối xứng với nhiều item hơn (Qwen3-4B nf4)

3 bộ × 16 item, non-thinking, greedy, câu trả lời ngắn (`--terse`). Số liệu: `kv_relay/runs/phase2/asym_4b/records.jsonl`, log `asym_4b.log`. Ô là EM (khớp chính xác).

| Setting | `eq_linear` (3 hàm, tính g(5)) | `eq_compose` (h(g(5))) | `reg_lookup` (registry 30 dòng) | KV đã relay (dòng `reg_lookup`) |
|---|---|---|---|---|
| A (Agent 2 thấy cả database) | 1,00 | 1,00 | 1,00 | 0 |
| C (không có thông tin) | 0,00 | 0,00 | 0,00 | 0 |
| D (Agent 1 viết ghi chú text) | 1,00 | 0,94 | 1,00 | 0 (prefill 99 token) |
| **B0** (KV của prompt, 0 latent) | 1,00 | 1,00 | 0,94 | 939 token (132 MiB) |
| B10 | 1,00 | 0,94 | 0,94 | 949 token |
| B40 | 1,00 | 0,94 | 0,94 | 979 token |
| **B80** | 0,94 | **0,69** | **0,75** | 1019 token (143 MiB) |
| E40 (KV của item khác) | 0,00 | 0,00 | 0,12 | 979 token |
| Lps40 (chỉ giữ 40 latent) | 0,00 | 0,00 | 0,00 | 64 token |

1. **KV relay chuyển được thông tin bất đối xứng.** B0 gần bằng A và D (có một item sai ở `reg_lookup`); C bằng 0, nên thông tin thật sự đến từ Agent 1.
2. **Kênh mang thông tin là KV của prompt (text), không phải latent.** B0 ≈ B10 ≈ B40 trên cả ba bộ: thêm 10 hoặc 40 bước latent không cải thiện gì. Lps40 (chỉ giữ latent, không giữ prompt) bằng 0 trên cả 48 item, tức là 40 latent một mình không chứa câu trả lời mà Agent 2 dùng được.
3. **Thông tin là của đúng item đó.** E40 (cache lấy từ item khác) gần 0, nên không phải kiểu "có cache nào đó là đủ".
4. **m lớn làm hại.** B80 giảm còn 0,69 ở `eq_compose` và 0,75 ở `reg_lookup` (giống chiều hướng ở gsm8k: nhiều latent thì tệ hơn). `eq_linear` gần như không bị ảnh hưởng (0,94).
5. **Chi phí:** với `reg_lookup`, relay text (D) chỉ cần prefill 99 token cho Agent 2 và đạt 1,00, trong khi relay KV cần 939 đến 1019 token (132 đến 143 MiB) mà đạt 0,94 hoặc thấp hơn. Ở các task này relay text đạt cùng độ chính xác với bộ nhớ nhỏ hơn nhiều; lợi thế của relay KV (nếu có) nằm ở thời gian sinh của Agent 1, mà báo cáo này chưa đo đầy đủ.

#### 11.4.6 Quét m cho relay đầy đủ (gsm8k, 30 câu, cùng các câu như 11.4.1)

m = 0 và m = 40 lấy từ 11.4.1; m = 10, 20, 80 chạy bằng [kv_phase2_msweep.py](kv_relay/kv_phase2_msweep.py) (dữ liệu `kv_relay/runs/phase2/msweep_4b/records.jsonl`, hình bằng [phase2_msweep_report.py](kv_relay/phase2_msweep_report.py)).

| m | Đúng | Kết thúc | Có `\boxed` | Bigram khác nhau | Độ dài TB (token) | So với m = 0: chỉ m đúng : chỉ m = 0 đúng (p) |
|---|---|---|---|---|---|---|
| 0 | **28/30** | 100% | 100% | 0,81 | 238 | |
| 10 | 26/30 | 93% | 93% | 0,78 | 248 | 1 : 3 (0,63) |
| 20 | 21/30 | 87% | 83% | 0,78 | 240 | 0 : 7 (0,016) |
| 40 | 18/30 | 70% | 67% | 0,70 | 262 | 0 : 10 (0,002) |
| 80 | **7/30** | 37% | 33% | 0,55 | 332 | 0 : 21 (< 0,001) |

![quét m](kv_relay/runs/phase2/msweep_4b/figs/m_sweep.png)

1. **Càng nhiều bước latent, càng tệ**, giảm đều từ 28 xuống 7 trên 30 câu.
2. **Không có m nào tăng tổng số câu đúng.** Câu 7 đúng ở m = 10 và sai ở m = 0, 20, 40, 80 và ở solo. Ở m = 20, 40 và 80, không có câu nào đúng khi m = 0 sai.
3. **Hỏng ngày càng nghiêng về lặp và không kết thúc**: ở m = 80 chỉ 37% câu kết thúc trong 384 token, và độ dài trung bình tăng lên 332.
4. **Các câu hỏng lồng nhau:** 10/10 câu bị hại ở m = 40 cũng bị hại ở m = 80; nhưng chỉ 4/10 câu hại ở m = 40 bị hại ở m = 20, và chỉ 2 câu bị hại ở cả bốn mức. Hợp của các câu bị hại ở ít nhất một m là 24/30. Tức là câu nào cũng có thể bị hỏng nếu m đủ lớn; m càng lớn thì ngưỡng "hỏng" càng thấp.
5. **Điểm bắt đầu hại nằm ở khoảng m = 10 đến 20.** Chưa thử m < 10 (1, 2, 5), nên chưa biết có vùng "an toàn và có ích" nhỏ hơn hay không.

Cùng chiều với ở X2 (mục 11.4.5): B80 tệ hơn B40 ở cả hai tác vụ, và B10 ≈ B0.

#### 11.4.7 Kết luận tạm cho gsm8k (cập nhật sau quét m)

1. Ở Qwen3-4B nf4, non-thinking, **số câu đúng giảm khi tăng m** (28, 26, 21, 18, 7 trên 30 câu ở m = 0, 10, 20, 40, 80). Riêng ở m = 10 có câu 7 đúng khi `m0` sai, trong khi ba câu có chiều ngược lại.
2. Phần hại ở m = 40 tập trung vào **rất ít vị trí latent** (1 vị trí chiếm hơn một nửa hiệu ứng ở các câu bị ảnh hưởng), **riêng cho từng câu hỏi**, **dùng chung giữa các role**, và **không phải điểm ngoại lai về chuẩn** (11.4.2 đến 11.4.4).
3. Nén theo kiểu "bỏ có chọn lọc" có vẻ hấp dẫn (bỏ vài vị trí), nhưng quét m cho thấy một cách đơn giản hơn: **dùng ít bước latent hơn** (m ≤ 10) đã gần bằng m = 0.
4. **Chưa biết** hiện tượng này có xuất hiện khi dùng bf16, template thinking, hay model khác không (xem 11.5).

#### 11.4.8 Đối chiếu BF16 và NF4 trên Qwen3-0.6B

Thiết kế dùng cùng checkpoint, cùng 30 câu đầu GSM8K test, non-thinking, greedy, giới hạn 384 token và cùng prompt. P1 so `solo`, `m0`, `full` (m = 40) và `cutZ` cùng các nhánh chẩn đoán hiện có. Lần quét thêm chạy m = 10, 20, 40, 80. So sánh theo câu và đối chiếu m = 40 giữa hai script.

Đã thêm tùy chọn `--model` và `--quant` cho `kv_phase2_msweep.py`, đồng thời giữ `--out` riêng cho từng cấu hình. Các lượt chạy sẽ ghi vào `gsm8k_0p6b_bf16`, `gsm8k_0p6b_nf4`, `msweep_0p6b_bf16` và `msweep_0p6b_nf4` dưới `kv_relay/runs/phase2/`.

Đã chạy xong P1–P4 và quét m cho BF16/NF4. [Bảng đối chiếu](kv_relay/runs/phase2/precision_comparison/summary.md).

Ở lượt đầu, câu `q2` dừng dưới 4 token ở điều kiện `full`. Probe cũ dừng cả P1 ở câu đó. Bản sửa đầu còn lỗi biến `order` khi bỏ chẩn đoán KL. Đã lưu hai lượt thử trong `gsm8k_0p6b_bf16/initial_attempt` và `short_reference_retry`, giữ hai câu đã chấm đủ, rồi tiếp tục từ `q2`. Bản sửa chấm đủ P1, dùng attention của prompt để chọn `keepZP8` nếu câu trả lời quá ngắn, bỏ các phép đo KL cần đáp án tham chiếu đủ dài. Báo cáo ghi riêng số mẫu P1 và số mẫu có KL.

Lượt BF16 có tạm ngắt sử dụng GPU. Đã lưu 7 mẫu hoàn chỉnh và tiếp tục từ mẫu kế tiếp. [Nhật ký chuỗi tiếp tục](kv_relay/runs/phase2/precision_sequence_after_binding.log).

<!-- precision-results-start -->
Qwen3-0.6B, GSM8K test, n = 30 câu giống nhau, non-thinking, greedy, tối đa 384 token.

| Điều kiện P1 | BF16 đúng | NF4 đúng | BF16 kết thúc | NF4 kết thúc |
|---|---:|---:|---:|---:|
| solo | 14/30 | 12/30 | 27/30 | 25/30 |
| m0 | 15/30 | 12/30 | 28/30 | 29/30 |
| full | 12/30 | 7/30 | 29/30 | 30/30 |
| cutZ | 15/30 | 11/30 | 29/30 | 30/30 |
| cutZP | 13/30 | 6/30 | 30/30 | 30/30 |
| keepZP8 | 8/30 | 5/30 | 29/30 | 30/30 |

| Cặp P1, chỉ trái đúng : chỉ phải đúng | BF16 | NF4 |
|---|---:|---:|
| full : m0 | 2 : 5 | 2 : 7 |
| full : cutZ | 2 : 5 | 0 : 4 |
| full : solo | 2 : 4 | 1 : 6 |
| m0 : solo | 4 : 3 | 3 : 3 |

| m | BF16 đúng | NF4 đúng | BF16 chỉ m đúng : chỉ m0 đúng | NF4 chỉ m đúng : chỉ m0 đúng |
|---:|---:|---:|---:|---:|
| 0 | 15/30 | 12/30 | 0 : 0 | 0 : 0 |
| 10 | 14/30 | 10/30 | 3 : 4 | 4 : 6 |
| 20 | 13/30 | 7/30 | 2 : 4 | 1 : 6 |
| 40 | 12/30 | 7/30 | 2 : 5 | 2 : 7 |
| 80 | 9/30 | 8/30 | 3 : 9 | 2 : 6 |

- BF16: full trừ m0 = -3 câu đúng. P1 và lượt quét m = 40 khớp dự đoán ở 30/30 câu. Có KL cho 28/30 câu.

- NF4: full trừ m0 = -5 câu đúng. P1 và lượt quét m = 40 khớp dự đoán ở 30/30 câu. Có KL cho 30/30 câu.

**Diễn giải.** Mức giảm ở m = 40 lặp lại với cả hai dạng trọng số trên 0.6B. NF4 không phải điều kiện cần để thấy mức giảm trong thiết lập này.

Các số dùng để quan sát log. Phạm vi là checkpoint 0.6B và thiết lập probe trên đây. Cần dữ liệu riêng để đánh giá thinking, ngân sách token dài hơn và Qwen3-4B BF16.
<!-- precision-results-end -->

#### 11.4.9 Chuẩn bị đối chiếu bằng pipeline repo

Đã lưu [cấu hình chạy thử](kv_relay/runs/phase2/paper_like_server/config.json) và [hướng dẫn dùng launcher](kv_relay/runs/phase2/paper_like_server/README_VI.md). `launch.py --list` đã sinh 6 job baseline/TextMAS, 9 job LatentMAS với m = 0, 10, 40 và 3 job m0 giữ prompt KV qua `--relay_kv_at_m0`, tách thư mục kết quả. Cấu hình dự kiến dùng Qwen3-4B BF16, thinking bật, GSM8K test, 30 câu mỗi job và tối đa 2048 token sinh. Có thể dùng cùng cấu hình với 0.6B BF16 để đối chiếu probe cục bộ. Chờ người dùng chọn máy. Chưa khởi chạy job hoặc xác nhận kết quả gần paper.

#### 11.4.10 Đối chiếu bổ sung H0–H5 của LatentMAS

Đọc lại record P1–P4 và quét m của 4B NF4, 0.6B BF16 và 0.6B NF4, xác minh cùng câu hỏi và đáp án. Cả ba có đủ 30 câu đầu-cuối. Phân tích KL trên 30, 28 và 30 câu có chẩn đoán.

- Ở m = 40, full giảm lần lượt 10, 3 và 5 câu đúng so với m0. NF4 trên 0.6B không giảm đều khi m tăng (7 ở m = 40, 8 ở m = 80).
- Trong các câu full sai, số câu không kết thúc trong giới hạn 384 token lần lượt 9/12, 1/18 và 0/23. Kiểu lỗi khác nhau giữa model.
- 0.6B BF16 và NF4 có 5 và 7 câu full sai, m0 đúng. Tất cả đều có KL khi cắt toàn bộ Z_P ≤ 0,5. Ngưỡng KL này bỏ sót lỗi đầu-cuối trên 0.6B, nên chưa đủ để chọn vị trí nén.
- Chuyển mask và chuẩn K/V được đối chiếu bằng cùng tập câu phù hợp. Kết quả chi tiết, phạm vi giả thuyết và các bước chưa làm nằm ở [báo cáo riêng LatentMAS](kv_relay/LATENTMAS_PHASE2_FOLLOWUP_VI.md) và [số liệu máy đọc](kv_relay/runs/phase2/hypotheses_followup_20261218/analysis.json).

#### 11.4.11 Kiểm toán cách chấm, câu bị hại và chi phí relay

Phân tích bổ sung từ log thật bằng [phase2_score_cost_audit.py](kv_relay/phase2_score_cost_audit.py). Kiểm tra lại từng đáp án GSM8K bằng parser hiện hành, chỉ đếm đúng khi `\boxed` đóng đầy đủ và đã kết thúc sinh. Mỗi cấu hình có 30 câu.

| Điều kiện chấm chặt | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---|---:|---:|---:|
| m0 | 28/30 | 15/30 | 12/30 |
| full m40 | 16/30 | 12/30 | 7/30 |

Hiệu ứng giảm accuracy giữ nguyên ở hai cấu hình 0.6B và lớn hơn ở 4B NF4 khi bỏ fallback số cuối. Trong 30 câu 0.6B, 5 câu BF16 và 7 câu NF4 bị hại (m0 đúng, full sai); hai tập này không trùng. Có 8 câu m0 đúng ở cả hai dtype: m40 làm sai 0/8 ở BF16 và 4/8 ở NF4. Chưa đủ để kết luận NF4 là nguyên nhân của hiệu ứng ở 4B; tập câu dễ vốn đã khác giữa hai dtype.

Kiểm toán thời gian bất đối xứng (4B NF4, 16 item mỗi bộ). Thời gian là trung bình `t1+t2` có GPU synchronize, gồm tạo cache hoặc ghi chú và trả lời. Chưa đo di chuyển KV giữa thiết bị hoặc đóng gói dữ liệu.

| Dataset | D đúng / giây | B0 đúng / giây | B40 đúng / giây |
|---|---|---|---|
| eq_linear | 16/16 · 6,65 | 16/16 · 1,70 | 16/16 · 7,64 |
| eq_compose | 15/16 · 14,70 | 16/16 · 11,78 | 15/16 · 15,51 |
| reg_lookup | 16/16 · 8,69 | 15/16 · 6,61 | 15/16 · 10,64 |

B0 và D cùng 47/48, B40 46/48. B0 nhanh hơn D trên cả ba bộ, đổi lại relay giữ nhiều cache hơn. B40 chậm hơn D trên cả ba bộ. Đây là thời gian đo trong cùng máy và cùng runner; cần đo riêng truyền KV thực tế khi agents nằm trên các thiết bị khác nhau. [Bản ghi kiểm toán](kv_relay/runs/phase2/score_cost_audit_20261218/analysis.json), [bảng chấm từng câu](kv_relay/runs/phase2/score_cost_audit_20261218/gsm8k_per_condition.csv).

#### 11.4.12 Đối chiếu pipeline gần paper trên máy cục bộ

Ngày 18/12/2026, bắt đầu pilot trên GTX 1650 với Qwen3-0.6B BF16, GSM8K test, sequential, seed 1, sampling temperature 0,6 và top-p 0,95, tối đa 2048 token. Runner gọi `LatentMAS/launch.py` và dùng model/dataset trong cache. Sáu điều kiện được định nghĩa một lần để dùng trên local và server. Server dự kiến 4B BF16 và ba seed. Hai câu pilot trùng hai câu đầu trong quét m 0.6B BF16 trước đó.

| Điều kiện | Relay | Đúng / n | Thời gian repo (giây) | Token output cuối | Mở đầu bằng `</think>` |
|---|---|---:|---:|---:|---:|
| Baseline | — | 2/2 | 47,6 | 929 | 0/2 |
| TextMAS | Text | 2/2 | 103,3 | 394 | 0/2 |
| LatentMAS m=0 | Judger riêng | 2/2 | 51,6 | 1034 | 0/2 |
| Prompt KV m=0 | KV prompt | 1/2 | 11,0 | 195 | 2/2 |
| LatentMAS m=10 | KV prompt và latent | 2/2 | 51,0 | 960 | 0/2 |
| LatentMAS m=40 | KV prompt và latent | 2/2 | 53,3 | 692 | 0/2 |

Log baseline chứa thẻ `<think>` do model sinh, xác nhận thinking hoạt động ở điều kiện này. Ở prompt KV m=0, Judger đóng `</think>` ngay khi bắt đầu sinh trên 2/2 câu và chuyển sang kiểu trả lời "Original Plan/Feedback". Câu đầu sai phép tính. Thêm 10 hoặc 40 latent steps sửa câu này; cả hai điều kiện có 0/2 output đóng thinking ngay từ đầu. Đây là quan sát mới về khả năng thay đổi chế độ sinh của Judger khi relay KV. Cần đo độ phổ biến trên 30 câu và tách ảnh hưởng của template/thinking. Token output cuối là tổng số token được repo đếm lại từ chuỗi sinh của SingleAgent hoặc Judger; TextMAS vẫn phải sinh thêm ba agent trước.

Một giả thuyết cơ chế là prompt KV của ba agent đầu ảnh hưởng cách Judger xử lý thẻ thinking. Trong `methods/latent_mas.py`, `--think` thêm `<think>` cuối prompt của từng agent. Ở m=0, những prompt này chỉ được prefill rồi relay sang role tiếp theo; chúng không sinh đoạn thinking bằng text. Cần đối chiếu có/không có thẻ thinking ở sender trong khi giữ nguyên prompt của Judger, m và sampling. So với probe P1, pipeline hiện tại cũng đổi từ greedy sang sampling và nâng giới hạn sinh từ 384 lên 2048 token, nên chưa thể quy sự khác biệt cho một tham số riêng lẻ.

Môi trường ghi nhận torch 2.5.1+cu121, transformers 4.57.1, datasets 3.6.0, numpy 2.4.6 (khác điều kiện numpy<2 của requirements). Pilot có n=2 để kiểm tra pipeline và dự tính thời gian, chưa đủ kết luận về H0 hay tái lập paper. [Runner dùng chung](kv_relay/run_paperlike.py), [bảng kết quả pilot](kv_relay/runs/phase2/paper_like_local/pilot_results.tsv), [raw output local](kv_relay/runs/phase2/paper_like_local/), [hướng dẫn hai hệ thống](kv_relay/runs/phase2/paper_like_server/README_VI.md).

Đã bắt đầu sáu job n=30, seed 1 trên local, theo thứ tự prompt KV, latent m0, m10, m40, baseline, TextMAS. Ngoại suy từ pilot khoảng 3–26 phút mỗi job; n=2 có thể đánh giá thấp thời gian trên câu khó. Runner có thể đọc kết quả từng job khi có `DONE`. Server sẽ dùng cùng sáu điều kiện, ba seed và model phù hợp khi người dùng triển khai sau local.

**Kết quả n=30 (cập nhật theo job hoàn thành).** [Bảng kết quả tự cập nhật mỗi phút trong lúc runner hoạt động](kv_relay/runs/phase2/paper_like_local/full_seed1_results.md).

| Điều kiện | Đúng / n | Thời gian repo (giây) | Token output cuối | Mở đầu bằng `</think>` |
|---|---:|---:|---:|---:|
| Prompt KV m=0 | 1/30 | 253,8 | 4133 | 30/30 |
| LatentMAS m=0, Judger riêng | 20/30 | 1311,0 | 23993 | 0/30 |
| LatentMAS m=10 | 20/30 | 1471,5 | 22423 | 0/30 |
| LatentMAS m=40 | 16/30 | 1478,5 | 22210 | 0/30 |
| Baseline | 20/30 | 1752,4 | 32415 | 0/30 |
| TextMAS | OOM sau 5/30 | — | — | — |

Đã đối chiếu đúng thứ tự câu hỏi và gold của cả 30 câu với P1 BF16 non-thinking. Prompt KV m0 ở P1 đúng 15/30, pipeline thinking đúng 1/30 (14 câu từ đúng sang sai, 0 câu từ sai sang đúng). Cả 30 output Judger của pipeline bắt đầu bằng `</think>` và có cả cụm "Original Plan" lẫn "Feedback". Đây chính là hai nhãn định dạng trong prompt Critic (`LatentMAS/prompts.py`, dòng 28–29), trong khi prompt Judger yêu cầu giải bài và trả lời boxed. Kiểm tra lại log P1 trên 4B NF4, 0.6B BF16 và 0.6B NF4, cả bốn điều kiện solo/m0/full/cutZ đều có 0/30 output chứa đồng thời hai nhãn này (30 câu mỗi điều kiện). Cả 2/2 output của m10/m40 pilot thinking cũng có hai nhãn này, nhưng chúng vẫn sinh reasoning và sửa đúng câu đầu. Quan sát gợi ý thông tin role/định dạng trong KV prompt có thể lấn át hướng dẫn Judger, kể cả khi sender chưa sinh latent. Chưa xác định đóng góp của từng yếu tố template, sampling và giới hạn sinh vì các tham số cùng thay đổi. [Raw n=30 prompt KV](kv_relay/runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_prompt_kv/seed-1/preds.jsonl).

**Cập nhật 19/12/2026, n=30, seed 1.** So theo cặp trên cùng câu hỏi và gold, prompt KV làm sai 19 câu mà Judger riêng giải đúng và m10 khôi phục 19 câu so với prompt KV. So trực tiếp m10 với Judger riêng, 4 câu được cải thiện và 4 câu bị hại. Cả hai cùng 20/30. m10 vẫn lặp định dạng Critic ở 28/30 câu, nhưng 0/30 câu đóng thinking ngay. Điều này tách hai hiện tượng quan sát được: latent m10 khôi phục reasoning trong thiết lập thinking, còn nhiễu định dạng Critic vẫn tồn tại. Thời gian m10 cao hơn Judger riêng khoảng 12,2% trên cùng 30 câu. Đây là một seed trên 0.6B BF16, chưa đủ kết luận về hiệu quả thông tin latent trên model lớn.

Kiểm toán lại bằng parser của repo và yêu cầu có `\boxed{...}` đóng đủ ngoặc trên những câu đúng. Accuracy theo parser lần lượt là 20/30, 1/30, 20/30 cho Judger riêng, prompt KV và m10. Khi yêu cầu boxed hoàn chỉnh, ba kết quả là 20/30, 1/30, 18/30. Hai câu m10 được parser chấm đúng nhờ fallback khi thiếu boxed hoàn chỉnh. Do đó m10 khôi phục phần lớn accuracy đã mất từ prompt KV và còn kém Judger riêng 2 câu theo tiêu chí boxed. File predictions hiện lưu văn bản sinh, chưa có lý do dừng/EOS, nên chưa áp dụng tiêu chí kết thúc sinh như ở P1. [Kiểm toán từng mẫu](kv_relay/runs/phase2/paper_like_local/thinking_behavior_audit_seed1.json).

Job m40 đầu tiên bị CUDA OOM sau 6/30 câu, chưa có summary hoàn chỉnh. Lượt đầu được lưu trong thư mục `attempts` của m40. Đã khởi động lại m40, sau đó baseline và TextMAS, giữ nguyên seed, model, sampling, prompt, token budget. Tùy chọn `--release-cuda-cache` giải phóng các block CUDA không dùng giữa batch; cần ghi nhận khác biệt quản lý bộ nhớ khi so sánh thời gian. Runner có `--continue-on-error` để các job độc lập tiếp tục nếu một job lỗi. [Raw Judger riêng](kv_relay/runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_latent_m0/seed-1/preds.jsonl), [raw m10](kv_relay/runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_latent_m10/seed-1/preds.jsonl), [log lỗi m40](kv_relay/runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_latent_m40/attempts/).

**Cập nhật 20/12/2026.** m40 hoàn thành 16/30, baseline 20/30; khi yêu cầu boxed hoàn chỉnh lần lượt 12/30 và 19/30. m40 làm đúng thêm 2 câu và làm sai 6 câu so với Judger riêng. TextMAS gặp OOM sau 5/30 câu; còn thiếu kết quả hoàn chỉnh. Pilot H6 đã được hoãn vì chuỗi yêu cầu tất cả job chính có `DONE`. [Bảng local](kv_relay/runs/phase2/paper_like_local/full_seed1_results.md).

#### 11.4.13 Đối chiếu riêng SQuAD và HotpotQA trên asymmetric benchmark

Theo yêu cầu mới, lặp protocol Q1 trên hai benchmark công khai, với 8 câu đã có trong mỗi bộ (6 câu đầu từng dùng trong pilot). Qwen3-4B NF4, non-thinking, temperature 0,001, tối đa 160 token, prompt terse, seed 0. SQuAD dùng context validation giới hạn 220 từ. HotpotQA dùng hai đoạn chứa supporting facts và hai đoạn distractor, tối đa 450 từ. Trong mỗi bộ, tất cả setting dùng cùng câu hỏi và context; E40 truyền KV của mẫu khác. Chạy B0, B10, B40, B80, Lps40, E40, A, C ở SQuAD rồi HotpotQA; tiếp theo mới chạy D (text relay) trên từng bộ. Ghi riêng EM, F1, thời gian và KV token trung bình; không gộp với 48 mẫu synthetic trước đây. 

[Runner](kv_relay/run_public_asym.py), [bảng kết quả theo từng bộ](kv_relay/runs/phase2/asym_public_4b_nf4/summary.md), [raw outputs](kv_relay/runs/phase2/asym_public_4b_nf4/). Bảng tự cập nhật theo các record đã sinh.

**SQuAD — Qwen3-4B NF4, n=8 mỗi setting.**

| Setting | EM | F1 TB | Chứa đáp án | KV token TB | Giây TB |
|---|---:|---:|---:|---:|---:|
| A | 5/8 | 0,689 | 7/8 | 0 | 3,3 |
| C | 0/8 | 0,000 | 0/8 | 0 | 2,1 |
| B0 | 4/8 | 0,645 | 8/8 | 232 | 4,1 |
| B10 | 4/8 | 0,646 | 8/8 | 242 | 4,9 |
| B40 | 4/8 | 0,626 | 7/8 | 272 | 8,3 |
| B80 | 3/8 | 0,585 | 7/8 | 312 | 11,7 |
| Lps40 | 0/8 | 0,000 | 0/8 | 64 | 9,1 |
| E40 | 0/8 | 0,000 | 0/8 | 272 | 7,1 |
| D | 3/8 | 0,571 | 6/8 | 0 | 11,9 |

B10 và B40 giữ nguyên đúng/sai của từng câu so với B0 (0 cải thiện, 0 bị hại trên 8 cặp). B80 làm sai thêm 1 câu. B0 chứa chuỗi đáp án chuẩn ở 8/8; một số câu sinh giải thích dài nên EM thấp. Ví dụ câu về Luther, B0 chứa cụm `private conferences` trong một đoạn văn dài, EM=0. Khi giải thích hiệu quả cần đọc cùng EM, F1 và đầu ra. Lps40, E40 và C đều 0/8; đây là bằng chứng ban đầu cho vai trò prompt KV đúng mẫu. Đối chiếu lại pilot 4B NF4 cũ trên 6 câu trùng ID/question/gold, kết quả đúng/sai khớp 6/6 cho cả tám điều kiện đã chạy, dù thứ tự chạy setting đổi. Các điều kiện hoàn thành có 0 lỗi thực thi. [SQuAD riêng](kv_relay/runs/phase2/asym_public_4b_nf4/squad/summary.md).

**HotpotQA — Qwen3-4B NF4, n=8 mỗi setting.**

| Setting | EM | F1 TB | Chứa đáp án | KV token TB | Giây TB |
|---|---:|---:|---:|---:|---:|
| A | 4/8 | 0,729 | 5/8 | 0 | 3,5 |
| C | 1/8 | 0,250 | 1/8 | 0 | 1,3 |
| B0 | 4/8 | 0,729 | 5/8 | 559 | 4,5 |
| B10 | 4/8 | 0,729 | 5/8 | 569 | 5,3 |
| B40 | 3/8 | 0,667 | 4/8 | 599 | 7,8 |
| B80 | 3/8 | 0,667 | 4/8 | 639 | 12,1 |
| Lps40 | 1/8 | 0,188 | 1/8 | 64 | 8,3 |
| E40 | 1/8 | 0,237 | 1/8 | 599 | 7,8 |
| D | 3/8 | 0,667 | 4/8 | 0 | 10,5 |

B0 đạt cùng EM/F1 với A trong 8 câu. B10 giữ nguyên đúng/sai theo từng câu, B40 và B80 làm sai thêm một câu so với B0, không sửa đúng câu nào. Ở câu đầu, B0 trả `City of Newcastle`, B40/B80 trả `Newcastle` (EM=0, F1=0,5). C, E40 và Lps40 đều đúng duy nhất câu so sánh hai ban nhạc Spirit of the West/Big Pig, nên chưa có bằng chứng latent-only truyền được thêm thông tin so với hỏi trực tiếp ở mẫu này. [HotpotQA riêng](kv_relay/runs/phase2/asym_public_4b_nf4/hotpot/summary.md).

Text relay D hoàn thành sau cả hai nhóm KV, n=8 mỗi bộ. D có EM 3/8 ở cả hai benchmark; mỗi bộ kém B0 một câu và không sửa đúng câu nào mà B0 sai. Thời gian D/B0 lần lượt 11,9/4,1 s (SQuAD) và 10,5/4,5 s (HotpotQA). Tổng 144 lượt đánh giá, 0 lỗi thực thi. Đối chiếu sáu câu đầu trùng pilot cũ của cả hai bộ, EM theo từng câu khớp 6/6 ở tất cả tám điều kiện KV và đối chứng A/C. [Kiểm toán pilot](kv_relay/runs/phase2/asym_public_4b_nf4/pilot_comparison.json).

#### 11.4.14 Mở rộng SQuAD và HotpotQA lên 48 câu, quét m nhỏ

Theo yêu cầu mới, mỗi bộ có 48 mẫu riêng lấy từ dataset validation đã cache, dùng cùng seed chọn dữ liệu 7. Đã kiểm tra 48 ID khác nhau trong từng bộ và tám mẫu đầu trùng hoàn toàn với lượt 11.4.13. File dữ liệu mới `squad_n48.jsonl`, `hotpot_n48.jsonl` được giữ riêng. Model Qwen3-4B NF4, non-thinking, temperature 0,001, tối đa 160 token, terse, seed suy luận 0, giống thiết lập trước.

Chỉ chạy B0/B2/B5/B10/B20 và D. Mỗi setting dùng cùng 48 câu của benchmark tương ứng. Hai lượt KV chạy trước, sau đó D cho từng benchmark. Tổng kế hoạch 288 lượt đánh giá trên mỗi bộ, 576 lượt trên hai bộ. Mục đích kiểm tra liệu có vùng m nhỏ giúp accuracy/F1 tốt hơn B0 và đo chi phí so với text relay. A, C, E40, Lps40 và B40/B80 đã có kết quả pilot và không nằm trong ma trận mới.

[SQuAD 48](kv_relay/runs/phase2/asym_public_4b_nf4_n48/squad/summary.md), [HotpotQA 48](kv_relay/runs/phase2/asym_public_4b_nf4_n48/hotpot/summary.md), [bảng chung](kv_relay/runs/phase2/asym_public_4b_nf4_n48/summary.md). Đã khởi động local; bảng cập nhật từ từng mẫu hoàn thành.

### 11.5 Kế hoạch tiếp theo

**Câu hỏi trung tâm bây giờ:** hiện tượng "latent làm giảm độ chính xác, tăng theo m" là **thuộc tính của LatentMAS**, hay là **artefact của thiết lập của tôi** (nf4, non-thinking, model 4B, giới hạn 384 token)? Mọi việc dưới đây xếp theo mức độ trả lời câu hỏi đó. Vì nó liên quan trực tiếp đến giai đoạn 1 (tái hiện paper), việc 1 và 2 nên làm trước giai đoạn 3.

| Ưu tiên | Việc | Mục đích | Chi phí ước tính | Quyết định sau khi có kết quả |
|---|---|---|---|---|
| 1 | **Xong (11.4.8).** Chạy P1 (`solo`, `m0`, `full`, `cutZ`) và quét m = 10, 20, 40, 80 trên **Qwen3-0.6B BF16 và NF4**, cùng 30 câu | Đo độ nhạy với lượng tử hóa ở cùng checkpoint | Ước tính từ các câu đầu của mỗi job | Nếu hai chế độ khác nhau, ghi nhận độ nhạy với lượng tử hóa trên 0.6B. Nếu cùng giảm, NF4 không phải điều kiện cần cho hiện tượng trên 0.6B. Hai kết quả đều chưa xác định được nguyên nhân trên 4B |
| 1b | **Xong (11.4.10).** Đối chiếu thêm H0–H5 từ record P1–P4 của cả ba cấu hình | Kiểm tra mức tập trung KL, chuyển mask và chuẩn K/V khi đổi model/dtype | Phân tích CPU, không cần chạy model lại | KL trên 40 token đầu dự báo kém lỗi đáp án của 0.6B; cần đo accuracy ở việc 4 |
| 1c | **Xong (11.4.11).** Kiểm toán cách chấm và thời gian từ log | Tách ảnh hưởng của fallback đáp án, xem đổi dtype theo cặp và đối chiếu chi phí relay | Phân tích CPU | Hiệu ứng giảm giữ dưới chấm chặt. B0 có lợi về latency cục bộ so với D; đánh giá thêm truyền KV và benchmark khó |
| 2 | **5/6 job n=30, seed 1 local hoàn thành (11.4.12).** Pipeline repo qua `launch.py`, BF16, thinking bật, baseline/TextMAS/LatentMAS trên 30 câu GSM8K, m = 0, 10, 40 và đối chứng m0 chỉ relay prompt KV | Đối chiếu với P1 trong thiết lập gần paper và kiểm tra ảnh hưởng đến thinking | m40 đã chạy lại thành công. TextMAS OOM sau 5/30. Ma trận server 18 job đã xác minh qua `--list` | Hoàn tất đối chiếu trên server. Tái lập bảng paper cần benchmark đầy đủ và protocol tương ứng |
| 2b | Đối chiếu thẻ thinking của sender với cùng prompt Judger, m=0, sampling và 30 câu; tiếp đó mask riêng KV các token hướng dẫn định dạng của Critic | Kiểm tra H6: KV relay có thay đổi chế độ reasoning/role ở receiver và latent có khôi phục không | Đã chuẩn bị `prompt_kv_sender_omit` và `prompt_kv_sender_closed`; pilot n=2 bị hoãn do TextMAS OOM | Đo accuracy, độ dài output, tỷ lệ đóng thinking ngay và lặp lại định dạng Critic; đọc pilot trước khi chạy n=30 |
| 3 | Quét m nhỏ: **m ∈ {1, 2, 5}** trên 30 câu | Có vùng m nhỏ mà latent vô hại hoặc có ích không | khoảng 70 phút | Nếu không có: kết luận "latent không có ích" ở thiết lập này |
| 4 | Giảm thiểu bằng cắt tỉa, **đo bằng accuracy**: Judger m = 40 với (a) cắt top-1 và top-4 theo attention ở Z_P, (b) cắt top-4 ở mọi Z, (c) m = 10 kèm cắt top-1 | Xem "bỏ vài vị trí" có đưa độ chính xác về mức m = 0 (28/30) không | khoảng 40 phút | Nếu có: nén kiểu chọn vị trí khả thi và là hướng của giai đoạn 3. Nếu không: giảm m hoặc bỏ Z đơn giản hơn |
| 5 | **Pilot n=8 xong (11.4.13); đang mở rộng n=48 mỗi bộ (11.4.14).** `squad`, `hotpot`, B0/B2/B5/B10/B20 trước, D sau | Xem m nhỏ có tăng hiệu quả relay trên đọc hiểu/multi-hop; so riêng từng bộ | Local Qwen3-4B NF4, 576 lượt đánh giá; dữ liệu có sẵn | Đọc EM/F1, số câu đổi đúng/sai và chi phí so với text relay trên mỗi bộ |
| 6 | E5a (swap nội dung S_j) và E5b (probe ridge trên `eq_linear`) | Q1: latent **mã hoá** gì, kể cả khi Agent 2 không dùng | 1 đến 2 giờ | Chỉ làm nếu 1, 2 hoặc 5 cho thấy có thiết lập mà latent giúp |
| 7 | Phân tích `W_a` ở model untied (8B hoặc Pythia-160m) | Align khi `W_a ≠ I` (chỉ cần trọng số, ~2,4 GB tải) | 1 giờ + tải | Độc lập với các việc trên |

**Giai đoạn 3 (nén KV)** bắt đầu sau việc 1 đến 4. Các phương pháp dự kiến và thước đo:

| Phương pháp | Dựa trên bằng chứng nào | Thước đo |
|---|---|---|
| Giảm m (m ≤ 10) hoặc bỏ toàn bộ Z | Hại tăng theo m; m0 ≥ solo (11.4.6) | Accuracy đầu-cuối, KV (MiB) |
| Bỏ top-k vị trí theo attention | Vài vị trí chiếm phần lớn hại (11.4.2) | Accuracy, số vị trí bỏ, chi phí tìm vị trí |
| Giữ top-k vị trí (keep) | **Không** hiệu quả ở m = 40 (keepZP8 17/30), nên đặt sau | Accuracy |
| Lượng tử hoá K/V (8-bit, 4-bit) của phần prompt | Phần prompt KV là kênh mang thông tin (11.4.5) | Accuracy, KV (MiB), độ trễ |
| Tỉa token của P_* | Như trên | Accuracy, KV (MiB) |

Thước đo chung cho giai đoạn 3: độ chính xác đầu-cuối, kích thước KV (MiB), độ trễ, trên gsm8k và các bộ bất đối xứng. Lưu ý đã thấy ở 11.4.5: ở các task bất đối xứng nhỏ, relay text (D) rẻ hơn relay KV nhiều và đạt cùng độ chính xác, nên cần so cả với baseline D, không chỉ với relay KV chưa nén.

---

## Phụ lục: tệp và log

| Tệp | Nội dung |
|---|---|
| `kv_relay/probe_align_vs_snap.py`, `runs/align/align.log`, `align.json` | X1 |
| `kv_relay/run_asym.py`, `prep_asym_data.py`, `selftest_L.py` | Công cụ X2 (settings A/C/D/B/E/L/Lp/Lps) |
| `kv_relay/runs/sweep/{PLAN.md, main.log, sink.log, main/records.jsonl, sink/records.jsonl}` | X2, 0.6B |
| `kv_relay/runs/q4b/{PLAN.md, main.log, EXAMPLES.md}` | X2, thang khó 4B |
| `kv_relay/kv_attn_probe.py` | X3 pilot (E0, E1, E2, mini-E3, E5c) |
| `kv_relay/attn_followup.py` | X3: kiểm tra E0 ở mức logit; leave-one-out cho Judger |
| `kv_relay/runs/attn/pilot_4b.log`, `pilot_4b_part1.log`, `followup.log`, `pilot_4b/records.json`, `followup.json` | X3, dữ liệu thô |
| `KV_ATTENTION_EXPERIMENTS_VI.md`, `KV_ATTENTION_PLAN_DRAFT_VI.md`, `KV_RELAY_PLAN_VI.md` | Kế hoạch chi tiết, bản thảo, kế hoạch tổng |
| `kv_relay/kv_relay_experiments.ipynb` (+ `runs/notebook_full/kv_relay_experiments_executed.ipynb`) | Notebook chạy lại các thí nghiệm X1–X3 kèm hình |
| `kv_relay/kv_phase2.py`, `phase2_report.py`, `run_phase2.sh` | Giai đoạn 2: P1–P4 trên gsm8k (4B nf4) |
| `kv_relay/runs/phase2/gsm8k_4b/{records.jsonl, summary.txt, figs/}`, `gsm8k_4b.log` | Dữ liệu thô, bảng tóm tắt và hình P1–P4 |
| `kv_relay/kv_phase2_msweep.py`, `phase2_msweep_report.py`, `run_phase2b.sh`, `runs/phase2/msweep_4b/` | Quét m = 10, 20, 80 |
| `kv_relay/runs/phase2/asym_4b/records.jsonl`, `asym_4b.log`, `kv_relay/data/eq_compose_n20.jsonl` | Q1: tác vụ bất đối xứng, 3 × 16 item |

Chạy lại pilot X3 (trong venv `.latentmas_test`): `python kv_relay/kv_attn_probe.py --model Qwen/Qwen3-4B --quant nf4 --n 12 --m 40 --resp_len 40 --e3_n 4 --out kv_relay/runs/attn/pilot_4b` (đây là bộ tham số tôi suy ra từ kết quả: n = 12, 40 token trả lời, mini-E3 trên 4 câu; `--resume` mặc định bật). Lệnh gốc không được ghi lại trong log, các tham số còn lại dùng mặc định (gsm8k, thinking = 0, seed = 0).
