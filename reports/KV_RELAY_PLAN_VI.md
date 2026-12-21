# Kế hoạch triển khai: Reproduce LatentMAS → Phân tích KV-cache relay → Nén KV cache

> **Phiên bản:** v0.2 (khung + repo đã vá + probe quan sát) · **Ngày:** 2026-12-13 · **Trạng thái:** bản cố định để bổ sung dần
> **Quy ước:** mục có nhãn **[ĐỀ XUẤT]** là phần tôi thêm ngoài khung của bạn, có thể bỏ hoặc sửa. Mục **[TBD]** cần bạn quyết định. Mục **[ĐÃ KIỂM CHỨNG]** là kết quả chạy thật trong phần test repo (xem Phụ lục A).

---

## 0. Mục tiêu và câu hỏi nghiên cứu

**Mục tiêu tổng:** xác định KV-cache relay giữa các agent *có hiệu quả không, hiệu quả ở đâu và với chi phí nào*, rồi giảm chi phí đó bằng nén KV cache, trên một codebase đã được chứng minh là đúng.

| RQ | Câu hỏi | Giai đoạn |
|---|---|---|
| RQ0 | Codebase LatentMAS có tái hiện được số liệu của paper không, và lỗi (nếu có) nằm ở đâu? | 1 |
| RQ1 | Khi chỉ Agent 1 thấy dữ liệu, KV cache relay giữ lại bao nhiêu tri thức so với đưa nguyên văn (text)? | 2 |
| RQ2 | Relay hiệu quả theo nghĩa nào: độ chính xác, token, độ trễ, bộ nhớ, băng thông? | 2 |
| RQ3 | Hiệu quả thay đổi thế nào theo độ dài dữ liệu, loại câu hỏi, số latent step, độ dài chuỗi agent, cỡ model? | 2 |
| RQ4 | Nén KV cache được bao nhiêu mà giữ được chất lượng relay? Phương pháp nào tốt nhất? | 3 |

**Phạm vi v0.1:** training-free (đúng tinh thần paper), backend HuggingFace (không dùng vLLM), họ Qwen3, cùng một model cho mọi agent.
**Ngoài phạm vi (ghi lại để cân nhắc sau):** agent không đồng nhất (khác model), compressor có huấn luyện, backend vLLM.

---

## 1. Tổng quan giai đoạn và cổng chuyển giai đoạn

| Giai đoạn | Đầu ra chính | Cổng để sang giai đoạn sau |
|---|---|---|
| **1. Reproduce** | Bảng so sánh số liệu mình vs paper; danh sách lỗi và tác động của từng bản vá | Số liệu nằm trong dung sai (mục 1.6) **và** test batch-invariance đạt |
| **2. Phân tích relay** | Báo cáo hiệu quả relay trên benchmark bất đối xứng và benchmark thường | Có kết luận định lượng cho RQ1–RQ3 và chọn được cấu hình relay chuẩn để nén |
| **3. Nén KV cache** | Đường Pareto (độ chính xác vs kích thước KV) cho từng phương pháp | Đạt tiêu chí thành công (mục 3.7) hoặc có phân tích vì sao không đạt |

---

## Giai đoạn 1 — Reproduce paper để chứng minh codebase đúng

### 1.1 Nguyên tắc làm việc
1. **Giữ hai nhánh:** `vanilla` (code gốc, không sửa) và `patched` (có bản vá). Mỗi bản vá là một commit riêng, kèm test chứng minh lỗi và tác động lên số liệu.
2. **Chạy vanilla trước** (với môi trường đã ghim version) để biết code gốc đạt đến đâu, sau đó mới chạy patched. Hiệu số giữa hai nhánh chính là "tác động của lỗi".
3. **Tái hiện theo tầng** (mục 1.4): mỗi tầng chỉ mở khi tầng trước đạt.
4. Không dùng log mẫu trong repo làm chuẩn tuyệt đối (xem blocker #11).

### 1.2 Điều kiện tiên quyết đã phát hiện [ĐÃ KIỂM CHỨNG]
Các mục dưới đây đã được chạy thử trên Qwen3-0.6B (code repo không bị sửa). Cột "Hành động" là đề xuất, **chưa thực hiện** vì bạn yêu cầu test trước khi sửa.

| # | Phát hiện | Mức ảnh hưởng tới reproduce | Hành động đề xuất |
|---|---|---|---|
| 1 | **Phụ thuộc version transformers.** Bước Judger nhận KV: crash ở 4.51.3 và 4.53.3; chạy được ở 4.55.4, 4.56.2, 4.57.1; crash ở 5.27.1 (`models.py:26`, `'DynamicCache' object is not subscriptable`). `requirements.txt` không ghim. | Chặn | Ghim `transformers==4.57.1` (hoặc 4.55.4), torch ≥ 2.5; ghi lock file |
| 2 | `methods/latent_mas.py:9` import `vllm` vô điều kiện → mọi method đều crash nếu chưa cài vLLM; `matplotlib` thiếu trong requirements | Chặn | Lazy import hoặc cài vLLM; thêm matplotlib |
| 3 | `--model_name` chỉ nhận `4B, 4B, 14B` (thiếu **8B**); không có Llama-3 (paper Appx D.2) | Chặn cho 8B | Sửa `choices` |
| 4 | `--latent_steps` mặc định **0**, và khi bằng 0 Judger **bỏ toàn bộ KV** (`latent_mas.py:158`). Mọi lệnh LatentMAS trong README không truyền `--latent_steps` nên thực chất chạy một Judger đơn | Chặn (kết quả sai âm thầm) | Luôn truyền `--latent_steps`; cân nhắc đổi mặc định |
| 5 | **Padding trong batch.** Tokenizer Qwen3 pad phải, code không đặt lại; mask bị tạo lại toàn số 1 ở các bước latent. Đo trên 4 prompt (m=10): V cache của hàng bị pad lệch **1.2–1.45** so với chạy riêng (pad trái: 0.13–0.39), hàng không pad lệch **0.00**. `generate()` còn sinh thêm token `'\n'` thừa ở hàng bị pad (KL 17–21 nats). Ảnh hưởng cả baseline/TextMAS. **Đối chứng chạy thật bằng `run.py` gốc** (GSM8K, 4 mẫu đầu, m=40, 512 token, Qwen3-0.6B): bs=1 → 4/4 output Judger bắt đầu `<think>` và mạch lạc; bs=4 pad phải → 1–2/4 output hỏng (ví dụ "you need to answer this question plan to solve the question…"); bs=4 pad trái → output đọc được nhưng **rò rỉ đuôi prompt vào đầu output** ("…output the final answer inside \boxed{YOUR_FINAL_ANSWER}. assistant <think> …") vì `generate_text_batch` cắt `sequences[idx, length:]` bằng độ dài chưa pad (`models.py:264`) → có thể làm trích đáp án sai (pred `'000'`). n=4 nên **không kết luận về accuracy**, chỉ là bằng chứng định tính | Cao (kết quả phụ thuộc thành phần batch) | Tạm thời chạy `generate_bs=1`; sửa: pad trái + giữ attention mask qua agent + **cắt text decode theo `input_ids.shape[1]`** (pad trái một mình không đủ). Thêm test batch-invariance |
| 6 | **Hierarchical:** `past_kv` nối tuần tự nên agent "science" đọc KV của agent "math", trái với mô tả paper (độc lập, rồi tổng hợp). TextMAS hierarchical thì độc lập thật. Prompt TextMAS hierarchical bị hỏng (thiếu "reason step-by-step"; MedQA hỏng cả bản latent) | Trung bình (so sánh baseline không công bằng) | Quyết định bám paper hay bám code; ghi rõ trong báo cáo |
| 7 | **Wa bị vô hiệu với model tied-embedding.** Qwen3-0.6B và **Qwen3-4B** có `tie_word_embeddings=True` → nghiệm Eq.35 ≈ ma trận đơn vị (lệch 1e-7), cờ `--latent_space_realign` không đổi kết quả. Phần "căn chỉnh" thực sự là **rescale norm** (hidden lớn gấp ~425 lần embedding) chạy bất kể cờ, không có trong Eq.3. 8B/14B là untied nên Wa khác I | Trung bình (diễn giải ablation Fig.7) | Thiết kế lại ablation: `raw` / `rescale-only` / `Wa+rescale`; nêu rõ khi báo cáo cho 4B |
| 8 | **Chấm điểm:** GSM8K so khớp chuỗi (`"18.0"`≠`"18"`, `"1,000"`→`"1"`); không bỏ dấu câu (`"(B)"` sai); regex `\boxed{}` hỏng với ngoặc lồng; `run.py` **không đếm token** nên không tái hiện cột Token | Trung bình–cao | So sánh số; chuẩn hóa MC; thêm đếm token (output của từng agent) |
| 9 | **Windows:** `run_with_timeout` (hàm lồng làm target `multiprocessing`) crash trên spawn → MBPP+/HumanEval+ không chạy; `print` output lỗi `UnicodeEncodeError` khi stdout cp1252 | Chặn trên Windows | Dùng Linux/WSL, hoặc đặt `PYTHONUTF8=1` và sửa hàm worker. Theo đọc code (chưa chạy được trên Windows), code sinh ra được `exec` trong tiến trình con không cô lập, khác "sandboxed" trong paper |
| 10 | **Phần cứng cục bộ:** GTX 1650 4 GB (bf16 giả lập, fp16 hỏng do tràn số trên Qwen3). Chỉ đủ smoke test với Qwen3-0.6B (~93 ms/token ở bs=8). Paper dùng 8×A100-80G | Chặn cho 4B+ | Cần máy chủ GPU [TBD]; máy cục bộ chỉ chạy test cơ chế |
| 11 | Log mẫu trong repo sinh ra từ **code cũ** (`"method":"muscle"`, không có system prompt, `latent_steps` 0/10, có `--think`, `bs=15`) | Thấp | Chỉ dùng để đối chiếu cỡ số liệu |
| 12 | Nhánh vLLM khác thuật toán paper (Judger nạp lại embedding của prompt các agent trước thay vì thừa kế KV) và chỉ chấm điểm kiểu GSM8K (task code luôn sai) — *đọc code, chưa chạy* | Thấp | Chỉ reproduce trên HF |
| ✔ | **Kết quả dương:** với 1 mẫu, không pad, m=0, chuyển KV tương đương nhập lại text (max lệch logit 6e-5; text sinh ra giống hệt). Wa (nghiệm ridge) khớp Eq.35 (lệch ≤5e-6) | — | Giữ làm test hồi quy |

#### 1.2b Trạng thái vá (nhánh `fix/repro-blockers` trong `LatentMAS/`, commit `86d1ba9`, chưa đẩy lên remote)
Đã vá theo yêu cầu "thực hiện xử lý". Mỗi bản vá có test tái hiện ở `.latentmas_test/tests/t11_patched_regression.py` (fp32/CPU, Qwen3-0.6B; **tất cả PASS**) và một lần chạy `run.py` thật (`t12_launch_patched_e2e.sh`).

| Blocker | Bản vá | Bằng chứng |
|---|---|---|
| #1 | `requirements.txt`: `transformers>=4.55.4,<4.58`, `datasets<4`, `numpy<2`, thêm `matplotlib`; `_past_length` dùng `get_seq_length()` (không còn index cache) | Chạy được trên 4.57.1 |
| #2 | `vllm` chỉ import khi `--use_vllm` | `import methods.latent_mas` thành công khi không có vLLM |
| #3 | Bỏ `choices` của `--model_name` | Nhận 0.6B/8B/… |
| #4 | `--latent_steps` mặc định 10; thêm `--relay_kv_at_m0` (Judger vẫn nhận KV khi m=0 → setting B₀). Hành vi upstream (m=0 bỏ KV) giữ nguyên khi không bật cờ | Test: có cờ → Judger nhận 542 token KV; không cờ → `None` |
| #5 | `padding_side="left"`; mask của mọi agent được lưu cùng cache và giữ qua các agent/bước latent (không còn reset về 1); `position_ids` tính theo token thật; cắt text decode theo `input_ids.shape[1]` | V-cache hàng bị pad lệch **~4e-6** so với chạy riêng (trước: 1.2–1.45); `generate_text_batch` batched = single 4/4; Judger của `run_batch` m=10 batched = bs=1 4/4 (near-greedy); không còn `'\n'` thừa. `run.py` thật bs=4, m=40: 4/4 output bắt đầu `<think>`, không rò prompt |
| #8 (một phần) | `\boxed{}` khớp ngoặc lồng; chuẩn hóa `18.0`→`18`, `1,000`→`1000`, `(B)`/`\text{B}`/`B.`→`b`; `run.py` in `token_stats` theo vai trò agent | 12 ca kiểm thử PASS |
| #9 | Worker của `run_with_timeout` ở cấp module (picklable); `run.py` ép stdout UTF-8 | Chưa chạy lại MBPP+/HumanEval+ trên Windows (cần dataset + model lớn hơn); `exec` vẫn không cô lập |
| thêm | `generate_latent_batch` dùng `logits_to_keep=1` (không tạo tensor logits [B,T,vocab] cho prompt dài) | Test lại PASS |

**Chưa vá (cố ý):** #6 (hierarchical chuỗi KV vs paper; cần quyết định bám paper hay bám code), #7 (Wa/tied embedding; là vấn đề thiết kế ablation), prompt TextMAS hierarchical, nhánh vLLM (`generate_latent_batch_hidden_state` vẫn reset mask về 1; `run_batch_vllm` chưa vá), `latent_only`/`sequential_info_only` chưa có cờ CLI.

### 1.3 Môi trường và hạ tầng
- **Ghim phiên bản** (đề xuất): Python 3.11, torch 2.5.1+cu121 (hoặc ≥2.6), transformers 4.57.1, accelerate, datasets<4, numpy<2. Ghi `pip freeze` cho mỗi lần chạy.
- **Cục bộ (GTX 1650):** chỉ chạy test cơ chế và smoke test bằng Qwen3-0.6B. Môi trường đã dựng sẵn: `D:\Projects\a2i2\.latentmas_test\` (venv + bộ test).
- **Máy chủ GPU [TBD]:** cần cho Qwen3-4B/8B/14B. Với bf16, KV của Qwen3-4B chiếm 144 KiB/token (xem mục 2.8).
- **Hệ điều hành:** ưu tiên Linux/WSL (blocker #9).

### 1.4 Phạm vi tái hiện theo tầng
| Tầng | Nội dung | Model | Ghi chú |
|---|---|---|---|
| **T0** Smoke | Chạy thông 3 method (Single/TextMAS/LatentMAS) trên 8–24 mẫu; bộ test cơ chế | 0.6B (cục bộ) | Chỉ kiểm tra pipeline, không so số liệu |
| **T1** Bảng 1 (sequential) | GSM8K, ARC-E, ARC-C, MedQA, MBPP+, HumanEval+ | Qwen3-4B trước, rồi 8B/14B | Phạm vi tối thiểu để tuyên bố "reproduce được" |
| **T2** Bảng 3 (hierarchical) | Như T1 với hierarchical | 4B (+8B/14B) | Phụ thuộc quyết định blocker #6 |
| **T3** Bảng 2 (reasoning-intensive) | AIME24/25, GPQA-Diamond | 8B/14B | Rất tốn: max tokens 8192/20000 |
| **T4** Phân tích | Quét latent step (Fig.8), Wa/rescale (Fig.7), ablation hybrid (Bảng 7), debug mode (Appx F) | 4B/14B | Bảng 7 và debug mode **chưa có trong repo**, cần cài đặt |

### 1.5 Giao thức chạy (bám paper)
- Temperature 0.6, top-p 0.95; **trung bình 3 seed** (paper: 3 lần độc lập).
- Max new tokens theo task: 2048 (ARC-E, ARC-C, GSM8K); 4096 (MedQA, MBPP+, HumanEval+); 8192 (GPQA); 20000 (AIME24/25).
- Latent step m ∈ {0, 10, 20, 40, 80}; paper cho thấy đỉnh quanh 40–80 ở Qwen3-14B → quét m cho từng task, ghi m được chọn.
- Bốn agent: Planner, Critic, Refiner, Judger. Báo cáo Single, TextMAS, LatentMAS cùng cấu hình.
- Ghi cho mỗi lần chạy: commit, version thư viện, seed, args, thời gian, **token từng agent**, bộ nhớ đỉnh.
- Cố định chế độ thinking của Qwen3 (paper không nêu; code để mặc định bật) [TBD].

### 1.6 Tiêu chí chấp nhận (đề xuất, chỉnh được)
- **Mức kết quả:** độ chính xác nằm trong ±2 điểm hoặc ±2 độ lệch chuẩn của 3 seed (lấy giá trị lớn hơn) so với paper; **thứ tự** Single < TextMAS < LatentMAS giữ nguyên ở phần lớn task.
- **Mức hiệu quả:** giảm token so với TextMAS và tăng tốc cùng chiều với paper (paper: token giảm trung bình 70.8% sequential / 83.7% hierarchical; tăng tốc trung bình ~4× / 4.3×).
- **Mức cơ chế (bắt buộc, chạy ở CI):** (a) test tương đương KV; (b) **batch-invariance** (bs=1 và bs=8 cho cùng kết quả trong sai số số học); (c) Wa khớp Eq.35.
- Nếu không đạt: phân tích theo từng blocker ở mục 1.2, không kết luận "paper sai" trước khi loại trừ lỗi code.

### 1.7 Bộ kiểm thử đã có
Nằm ở `D:\Projects\a2i2\.latentmas_test\tests\` (chạy trên Qwen3-0.6B): wiring KV giữa agent, tương đương KV, Wa, padding, prompt, chấm điểm, dataset, CLI, thử version transformers. Cần chuyển thành bộ test hồi quy tự động (pytest) trước khi vào giai đoạn 2.

### 1.8 Bảng theo dõi (điền dần)
| Task | Model | Phương pháp | m | Seed | Acc mình | Acc paper | Δ | Token mình | Token paper | Thời gian | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

### 1.9 Rủi ro giai đoạn 1
- Không có GPU đủ lớn → thu hẹp xuống T1 với 4B.
- Chi phí T3 (20k token/mẫu) → chỉ làm nếu còn ngân sách.
- Đọc số liệu paper từ PDF dễ nhầm cột; dùng bảng gốc khi điền mục 1.8.

---

## Giai đoạn 2 — Phân tích hiệu quả của KV-cache relay

### 2.1 Giả thuyết (kèm điều kiện bác bỏ)
| H | Giả thuyết | Bị bác bỏ nếu |
|---|---|---|
| H1 | Relay nguyên vẹn (m=0, không nén) giữ gần như toàn bộ tri thức: Acc(B₀) ≈ Acc(A) ≫ Acc(C) | Acc(B₀) thấp hơn Acc(A) đáng kể khi đã loại trừ lỗi padding |
| H2 | Latent thinking (m>0) cải thiện thêm so với m=0 trên câu hỏi cần suy luận, không cải thiện trên câu hỏi tra cứu thuần | Không có khác biệt có ý nghĩa ở mọi loại câu hỏi |
| H3 | Relay hơn text relay (D) và khoảng cách tăng theo độ dài dữ liệu (text tóm tắt mất chi tiết) | D ≥ B ở mọi độ dài |
| H4 | Ở benchmark thường, lợi ích của relay nhỏ hơn nhiều so với benchmark bất đối xứng (vì Agent 2 đã thấy câu hỏi) | Lợi ích tương đương |

### 2.2 Các setting
Hai setting của bạn là lõi (A, B); các hàng còn lại là đối chứng [ĐỀ XUẤT].

| Setting | Agent 1 | Agent 2 | Vai trò |
|---|---|---|---|
| **A — Full Knowledge** | — | Question + Database (text) | Cận trên (oracle) |
| **B — Partial Knowledge with Relay** | Question + Database | Question + KV cache từ Agent 1 | Đối tượng chính; chạy các biến thể B₀ (m=0), B₁₀, B₄₀, B₈₀ |
| C — No Knowledge | — | Question | Cận dưới |
| D — Text Relay | Question + Database, xuất bản tóm tắt/trích xuất bằng text | Question + text của Agent 1 | So với TextMAS; kiểm chứng H3 |
| E — Mismatched KV | Mẫu khác: Question′ + Database′ | Question + KV của mẫu khác | Đối chứng âm: chứng minh lợi ích đến từ **nội dung** KV. **Lưu ý [ĐÃ KIỂM CHỨNG]:** KV cũng mang theo *câu hỏi cũ* nên Agent 2 hay trả lời nhầm câu hỏi đó → dùng thêm X |
| X — Wrong database | Question (đúng) + Database′ (của mẫu khác) | Question + KV của Agent 1 | Đối chứng âm sạch hơn E: chỉ đổi nội dung database [ĐỀ XUẤT, đã chạy] |
| T₀ — B₀ bằng text | — | Chuỗi token mà B₀ lưu trong cache (lượt Agent 1 + lượt Agent 2) nạp lại dưới dạng text, **không KV** | Đối chứng tương đương (Thm 3.3 / prefix caching). B₀ phải trùng T₀; **T₀, không phải A, là baseline cùng thông tin** cho B₀ [ĐỀ XUẤT, đã chạy] |
| F — A có prefix-cache | — | Question + Database, dùng prefix cache cho Database lặp lại | Baseline công bằng về chi phí (mục 2.3) |
| G — B đã nén | như B | như B, KV bị nén | Dùng ở giai đoạn 3 |

### 2.3 Lưu ý lý thuyết quan trọng
- **B₀ về mặt toán học là prefix caching** (KV của [Database + Question] đặt trước prompt của Agent 2). Đã kiểm chứng tương đương nhập lại text ở 1 mẫu/không pad/m=0. Vì vậy B₀ ≈ A là *kiểm tra tính đúng*, không phải phát hiện khoa học; phần đáng quan tâm nằm ở (i) latent thinking m>0, (ii) vai trò/thứ tự agent, (iii) nén (giai đoạn 3).
- **Tránh phóng đại hiệu quả:** nếu A không dùng prefix cache thì B luôn "rẻ hơn" khi một Database phục vụ nhiều câu hỏi. So sánh công bằng phải dùng **F**. Lợi ích riêng của relay (khác prefix cache) chỉ rõ khi Agent 2 **không được phép/không thể** truy cập văn bản gốc (quyền riêng tư, băng thông, tách dịch vụ).
- Mọi số liệu giai đoạn 2 chạy ở **bs=1** hoặc sau khi sửa padding (blocker #5).

### 2.4 Benchmark
**Bất đối xứng** (chỉ Agent 1 thấy dữ liệu) [TBD chọn]:
| Loại | Ứng viên | Lý do |
|---|---|---|
| Tổng hợp có kiểm soát | Database dạng bản ghi khóa–giá trị: tra cứu, nối nhiều bước, tổng hợp, nhiễu | Điều khiển được độ dài/số bước, không nhiễm dữ liệu, chấm exact-match |
| QA theo ngữ cảnh | SQuAD v2, HotpotQA, 2WikiMultihopQA | Tri thức nằm trong tài liệu |
| Text-to-SQL | Spider / BIRD (schema + vài dòng dữ liệu) | "Database" đúng nghĩa đen |
| Ngữ cảnh dài | RULER hoặc tập con LongBench (≤32k token; Qwen3 có `max_position_embeddings`=40960) | Kiểm tra quy mô độ dài |

#### 2.4b Chọn benchmark bất đối xứng nhẹ [ĐÃ CHẠY THỬ — Qwen3-0.6B, không thống kê]
Tiêu chí chọn: (i) Agent 1 giữ dữ liệu, Agent 2 chỉ có câu hỏi; (ii) database ≤ ~3k token (KV Qwen3-0.6B 112 KiB/token ⇒ ≤ ~0.3 GiB, vừa GTX 1650 4 GB); (iii) chấm điểm tự động; (iv) tải được và dựng thành JSONL cố định (`kv_relay/data/`, tái lập bằng `kv_relay/prep_asym_data.py`).

| Hạng | Benchmark | Dạng database | Kích thước đã dùng | Nhận xét sau khi chạy |
|---|---|---|---|---|
| 1 (chính) | **Registry tổng hợp** (`reg_lookup`, `reg_2hop`) | Bảng nhân sự: tên giả, phòng ban, thành phố, màu, số thẻ, quản lý | 30 dòng ≈ 0.9k token; 100 dòng ≈ 2.9k token | Không nhiễm dữ liệu, C = 0.00; điều khiển được độ dài/số bước/vị trí; chấm exact-match. `reg_2hop`: 0.6B hầu như không giải được (A = 0.25) → chỉ có ý nghĩa từ 4B |
| 2 | **SQuAD v1.1** (đoạn ≤ 220 từ) | Đoạn Wikipedia | ≈ 0.25k token (25 MiB KV) | Rất nhẹ, văn bản thật. Hạn chế: EM phạt diễn đạt khác (gold "60 minutes" vs "60") → báo thêm F1 và "gold nằm trong output"; rò rỉ tri thức tham số thấp (C = 0.00) |
| 3 | **HotpotQA distractor-lite** (2 đoạn gold + 2 đoạn nhiễu, ≤ 450 từ) | Nhiều đoạn, multi-hop | ≈ 0.55k token (61 MiB KV) | Multi-hop thật; có rò rỉ tri thức tham số (C: EM 0.12, F1 0.19) |
| Sau (cần model/GPU lớn) | MuSiQue; DROP (suy luận số trên đoạn văn → kiểm chứng H2); LOFT-RAG 32k hoặc RULER (trục độ dài); Spider/BIRD (database đúng nghĩa đen, chấm bằng thực thi SQL); HiddenBench (hidden-profile, bất đối xứng thông tin nhưng giao tiếp bằng text, không có KV) | — | — | Chưa tải/chạy |

**Nghiên cứu liên quan cần đối chiếu (từ tìm kiếm web; chưa tự đọc toàn văn):** arXiv 2608.04893, *When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs*. Theo bản tóm tắt do subagent trích từ trang arXiv/HTML: dùng nhiệm vụ registry thực thể–thuộc tính (người gửi thấy registry, người nhận chỉ thấy câu hỏi) + benchmark tự nhiên (GSM8K, ARC-C, MedQA); đối chứng deranged/zero/random-KV; ở benchmark tự nhiên, true vs deranged gần như ngang nhau (ví dụ MedQA Qwen3-8B 75.20 vs 74.80), còn khi cần thông tin riêng của người gửi thì "chạm trần". Hệ quả: **thiết kế registry + đối chứng của ta trùng hướng với công trình này → phải đọc kỹ để xác định phần mới** (rủi ro mới ở mục 5).

**Thường (đối xứng):** chín benchmark của paper (GSM8K, AIME24/25, GPQA-D, MedQA, ARC-E/C, MBPP+, HumanEval+). Không có "Database", nên định nghĩa tương tự: A′ = Single; B′ = Planner→Solver qua KV (m latent step); B′₀ (m=0) tách riêng phần "KV của prompt" khỏi "latent thoughts".

### 2.5 Các trục thí nghiệm
| Trục | Giá trị gợi ý |
|---|---|
| Độ dài Database | 1k, 4k, 8k, 16k, 32k token |
| Vị trí thông tin đáp án | đầu, giữa, cuối (lost-in-the-middle) |
| Số bước suy luận | 1 (tra cứu), 2, 3+ (nối nhiều bước) |
| Latent step m | 0, 10, 40, 80 |
| Độ dài chuỗi agent | 2, 3, 4 |
| Cỡ model | 0.6B (kiểm tra), 4B, 8B, 14B [TBD] |
| Wa/rescale | `raw`, `rescale-only`, `Wa+rescale` (nhớ 4B là tied) |

### 2.6 Metric
- **Chất lượng:** accuracy/EM/F1 tùy task.
- **Duy trì tri thức:** `KR = (Acc_B − Acc_C) / (Acc_A − Acc_C)`.
- **Lợi ích so với text:** `Acc_B − Acc_D`.
- **Chi phí:** token xử lý/sinh ra của từng agent, TTFT của Agent 2, thời gian đầu–cuối, bộ nhớ GPU đỉnh, **số byte KV truyền**.

### 2.7 Thiết kế thống kê
- ≥3 seed; khoảng tin cậy bootstrap ghép cặp theo mẫu; McNemar cho so sánh hai setting trên cùng mẫu.
- Số mẫu mỗi điểm [TBD] — đủ để phân biệt chênh lệch ≥3 điểm.
- Phân tích lỗi theo vị trí, số bước, độ dài.

### 2.8 Chi phí KV theo model (bf16, tính từ config)
| Model | Layer | KV head | head_dim | KiB/token | 8k token | 32k token |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 112 | 0.88 GiB | 3.50 GiB |
| Qwen3-4B | 36 | 8 | 128 | 144 | 1.12 GiB | 4.50 GiB |
| Qwen3-8B | 36 | 8 | 128 | 144 | 1.12 GiB | 4.50 GiB |
| Qwen3-14B | 40 | 8 | 128 | 160 | 1.25 GiB | 5.00 GiB |

Đây là động cơ trực tiếp của giai đoạn 3: một Database 32k token cần chuyển ~4.5 GiB KV với 4B.

### 2.9 Đầu ra và tiêu chí đi tiếp
- Báo cáo: bảng A–G theo benchmark, đồ thị theo từng trục, kết luận cho H1–H4.
- Chọn **cấu hình relay chuẩn** (m, thứ tự agent, loại benchmark) làm điểm xuất phát cho nén.
- Đi tiếp nếu có ít nhất một chế độ mà relay có lợi rõ so với F hoặc D; nếu không, định hướng lại sang kịch bản "không truy cập được văn bản gốc".

### 2.10 Bảng kết quả (điền dần)
| Benchmark | Độ dài DB | A | B₀ | B₁₀ | B₄₀ | C | D | E | F | KR | Byte KV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *Xem 2.11 — số liệu thăm dò trên Qwen3-0.6B, n=6–8, không có ý nghĩa thống kê* | | | | | | | | | | | |

### 2.11 Probe quan sát trên Qwen3-0.6B [ĐÃ CHẠY — chỉ để đọc log, KHÔNG thống kê]
**Cách chạy:** `kv_relay/run_asym.py` (bs=1, repo đã vá), non-thinking, gần greedy (T=1e-3), `max_new_tokens=64`, 1 seed, n=8/dataset (n=6 cho DB dài). Log chi tiết từng mẫu/từng setting: `kv_relay/runs/{main,guess,long,long2}.log`, `records.jsonl`. Tập hợp setting: A, C, D, T₀, B₀/B₁₀/B₄₀, E₁₀, X₁₀.

**Bảng chính (prompt "luôn đoán", `runs/guess`; EM / "gold nằm trong output"):**
| Dataset | A | C | T₀ | B₀ | B₁₀ | B₄₀ | D (text) | X₁₀ |
|---|---|---|---|---|---|---|---|---|
| reg_lookup (0.9k tok, n=8) | .50 / .75 | 0 / 0 | .62 / .62 | .62 / .62 | .75 / .75 | .50 / .50 | .75 / .75 | 0 / 0 |
| reg_2hop (0.9k tok, n=8) | .25 / .25 | 0 | 0 | 0 | .12 | 0 | 0 | 0 |
| squad (0.25k tok, n=8) | .38 / .62 | 0 | .38 / .75 | .38 / .75 | .38 / .75 | .38 / .88 | .25 / .62 | 0 |
| hotpot (0.55k tok, n=8) | .25 / .38 | .12 / .12 | .25 / .38 | .25 / .38 | .25 / .38 | .25 / .38 | .38 / .50 | 0 / .12 |
| reg_lookup N=100 (2.9k tok, n=6; `long2`) | .67 | — | .67 | .67 | .50 | — | .67 | — |

**Chi phí (trung bình/mẫu):** token Agent 2 tự xử lý (prefill) ≈ 910 → 62 trên registry (15×), 209 → 65 trên SQuAD, 536 → 70 trên HotpotQA, 2846 → 62 trên registry-100. Đổi lại KV chuyển đi: 102 MiB (0.9k tok), 25 MiB (SQuAD), 61 MiB (Hotpot), 314 MiB (2.9k tok) ở bf16. Thời gian đầu–cuối trên GTX 1650 (bf16 giả lập): B₀ ≈ A (1.3 s vs 1.7 s; 4.8 s vs 5.0 s ở DB dài) — relay không nhanh hơn khi chỉ có **một** câu hỏi cho mỗi database.

**Quan sát (định tính; n quá nhỏ để khẳng định):**
1. **Relay m=0 chuẩn xác.** Output của B₀ trùng T₀ ở 31/32 mẫu (+6/6 ở DB 2.9k token); mẫu lệch duy nhất rẽ nhánh ở giữa câu trả lời 100 token ("explained" vs "ascribed"), hợp với nhiễu bf16. Đây là bằng chứng B₀ ≡ prefix caching trên code đã vá, kể cả khi pad/đa agent.
2. **Lợi ích đến từ nội dung database, không phải từ cấu trúc prompt.** Mọi setting có KV sai (E, X) ≈ 0 ở mọi dataset (X₁₀ hotpot: F1 0.06); C ≈ 0 trừ HotpotQA (tri thức tham số). E hay trả lời **câu hỏi của mẫu khác** (KV mang cả câu hỏi), nên X là đối chứng sạch hơn.
3. **A không phải baseline cùng thông tin.** A < T₀ = B₀ trên `reg_lookup` (.50 vs .62) chỉ vì bố cục prompt (ở B₀/T₀ câu hỏi xuất hiện hai lần). Các so sánh "relay hơn/kém A" phải dùng T₀ làm đối chứng, và A chỉ là cận trên tham khảo.
4. **Nhạy với prompt hơn là nhạy với relay.** Khi prompt cho phép `\boxed{unknown}`, B₀ ở DB 2.9k token chỉ đạt .17 (A .50); bỏ câu thoát đó thì B₀ = A = .67 và B₀ ≡ T₀. Agent 2 không nhìn thấy database trong text nên dễ "từ chối". **Quyết định giao thức:** mặc định `allow_unknown=0`; nếu dùng câu thoát phải áp dụng đồng nhất và báo cáo.
5. **Latent step m>0 không thấy lợi ích ổn định.** B₁₀ ≥ B₀ ở `reg_lookup` (+1 mẫu), nhưng F1 giảm khi m tăng trên SQuAD (.63 → .52 → .45) và HotpotQA (.48 → .35 → .37), trong khi "gold nằm trong output" tăng/giữ (SQuAD .75 → .88) và output dài hơn (SQuAD ≈18 → 23 → 28 token): latent step có vẻ làm đáp án đúng nhưng kèm thêm chữ. Cần n lớn hơn và model lớn hơn trước khi kết luận về H2.
6. **Text relay D không kém relay ở quy mô này.** D ≥ B₀ trên `reg_lookup` và HotpotQA (F1 .69 vs .48), vì Agent 1 chỉ cần trích vài dòng. H3 (D mất chi tiết khi DB dài/nhiều sự kiện) **chưa được kiểm tra** — cần câu hỏi cần nhiều sự kiện hoặc DB dài hơn.
7. **0.6B không đủ cho suy luận 2 bước** (`reg_2hop`: A chỉ .25, các setting khác ≈ 0) → loại khỏi kết luận, giữ lại cho 4B+.

**Hạn chế:** 1 seed; sai lệch ±1 mẫu = ±0.125 EM; model 0.6B (dưới cỡ nhỏ nhất của paper); non-thinking (khác mặc định repo, vốn để Qwen3 tự bật thinking); tập SQuAD/Hotpot lọc ngắn; prompt Agent 1/2 viết tay (chưa so sánh các biến thể ngoài `allow_unknown`).

---

## Giai đoạn 3 — Nén KV cache và đánh giá lại

### 3.1 Động cơ
Từ mục 2.8: relay không nén tốn bộ nhớ và băng thông tỉ lệ thuận với độ dài. Mục tiêu: giảm kích thước KV được chuyển nhưng giữ chất lượng của B.

### 3.2 Điểm can thiệp
Nén được thực hiện **sau khi Agent 1 kết thúc và trước khi Agent 2 bắt đầu**. Đặc thù của relay: Agent 1 đã thấy câu hỏi, nên có sẵn tín hiệu attention của các token câu hỏi và latent lên token Database để chọn token quan trọng (dạng **query-aware**, không tốn thêm một lượt tính).

### 3.3 Các họ phương pháp (tên lấy từ hiểu biết chung, cần đối chiếu bài gốc khi triển khai)
| Họ | Ví dụ | Ý tưởng | Ghi chú cho relay |
|---|---|---|---|
| Chọn/loại token | StreamingLLM, H2O, SnapKV, TOVA, PyramidKV | Giữ token có attention cao | Dùng attention của câu hỏi + latent làm điểm |
| Lượng tử hóa | KIVI, KVQuant, QuantizedCache của HF | Giảm số bit K/V (8/4/2) | Đơn giản, không đổi độ dài |
| Hạng thấp | Palu, Eigen-Attention | Chiếu K/V xuống hạng thấp | Cần kiểm tra tương thích GQA |
| Gộp token | CaM, D2O | Gộp thay vì bỏ | Có thể giữ thông tin tốt hơn loại bỏ |
| Theo layer/head | Chỉ relay một nhóm layer, ngân sách theo layer | Giảm chiều layer | Hợp với `PyramidKV`-kiểu |
| **Đặc thù relay** | `latent_only`, `sequential_info_only` | Chỉ giữ KV của m slot latent / của agent liền trước | **Repo đã có hai cờ này** nhưng không lộ qua CLI |
| Có huấn luyện (ngoài phạm vi v0.1) | Fuser/adapter kiểu Cache-to-Cache | Học ánh xạ KV | Vi phạm tinh thần training-free |

Gợi ý: kiểm tra thư viện sẵn có (ví dụ `kvpress` của NVIDIA) trước khi tự cài đặt. Các bài liên quan trong thư mục `papers/` (Cache_to_Cache, Interlat, XKV, …) nên đọc để chọn baseline — **tôi chưa đọc các bài này**, nên chưa kết luận gì về nội dung.

### 3.4 Thiết kế thí nghiệm
- Tỉ lệ giữ: `r ∈ {1.0, 0.5, 0.25, 0.1, 0.05}`; số bit: `{16, 8, 4, 2}`; kết hợp (loại token + lượng tử hóa).
- Phân bổ ngân sách: đều giữa các layer vs giảm dần (kiểu Pyramid).
- Đối chiếu: B không nén (trần) và C (sàn); ở benchmark bất đối xứng dùng đủ các trục độ dài/vị trí/số bước.
- Quét trên cấu hình chuẩn từ giai đoạn 2; ≥3 seed.

### 3.5 Lưu ý kỹ thuật
1. **RoPE:** HF lưu K đã xoay theo vị trí gốc. Khi bỏ token cần quyết định giữ vị trí gốc (có "lỗ hổng" position id) hay đánh số lại; thử cả hai.
2. **GQA:** Qwen3 có 8 KV head; chọn theo head phải tôn trọng nhóm.
3. **API cache của HF đổi theo version:** viết lớp nén mỏng, kiểm thử dưới version đã ghim (4.57.1).
4. **Batch/padding:** làm ở bs=1 hoặc sau khi sửa padding.
5. Agent 2 mã hóa token mới **sau** cache đã nén: kiểm tra `cache_position` và attention mask khớp độ dài sau nén.

### 3.6 Metric bổ sung
- **Chất lượng:** đường Pareto Acc vs byte KV; độ giữ lại `Acc_nén / Acc_B`.
- **Độ trung thực:** KL của phân phối token đầu tiên của Agent 2 so với B không nén; sai số đầu ra attention theo layer.
- **Chi phí:** thời gian nén, TTFT của Agent 2, bộ nhớ đỉnh, byte truyền.
- **Phân tích lỗi:** theo vị trí đáp án, số bước, độ dài, và loại token bị loại.

### 3.7 Tiêu chí thành công (đề xuất, chỉnh được)
- Giảm KV ≥ 4× với tụt ≤ 2 điểm so với B không nén trên ít nhất một nhóm benchmark bất đối xứng; nêu rõ nhóm nào hỏng sớm nhất (ví dụ nối nhiều bước, thông tin ở giữa).
- Nếu không đạt: báo cáo giới hạn và nguyên nhân (đây vẫn là kết quả có giá trị).

### 3.8 Bảng kết quả (điền dần)
| Phương pháp | Tỉ lệ giữ / bit | Byte KV | Acc | Acc/Acc_B | KL token đầu | TTFT | Ghi chú |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

---

## 4. Lịch trình tương đối (đề xuất, điều chỉnh theo nguồn lực)
| Giai đoạn | Thời lượng ước lượng | Mốc |
|---|---|---|
| 1. Reproduce | 2–3 tuần (sau khi có GPU) | Cổng 1: đạt tiêu chí 1.6 |
| 2. Phân tích relay | 3–4 tuần | Cổng 2: kết luận H1–H4, chọn cấu hình chuẩn |
| 3. Nén KV | 3–4 tuần | Cổng 3: Pareto + tiêu chí 3.7 |
| Viết báo cáo/bài | 2 tuần | |

## 5. Rủi ro tổng
| Rủi ro | Giảm thiểu |
|---|---|
| Không có GPU đủ lớn | Thu hẹp phạm vi tầng T1/4B; dùng thuê GPU theo giờ |
| Lỗi padding làm sai mọi số liệu batch | Chạy bs=1 + test batch-invariance trước khi chạy lớn |
| Kết quả relay chỉ là "prefix caching" (không mới) | Nhấn vào latent thinking, kịch bản không truy cập văn bản gốc, và nén |
| Phụ thuộc version thư viện | Ghim version, lưu `pip freeze` mỗi lần chạy |
| Model 0.6B quá nhỏ nên không đại diện (paper nhỏ nhất là 4B) | Chỉ dùng 0.6B cho kiểm tra cơ chế, không rút kết luận độ chính xác |
| Trùng hướng với công trình đã có (arXiv 2608.04893: registry bất đối xứng + đối chứng KV sai) | Đọc toàn văn trước khi cam kết phạm vi giai đoạn 2; nhấn vào phần chưa có: nén KV (giai đoạn 3), trục độ dài/vị trí/số bước, so với F (prefix cache) |
| Kết quả nhạy với wording prompt (vd. câu thoát `unknown` làm B₀ tụt .67 → .17 ở DB dài) | Cố định một giao thức prompt, báo cáo ít nhất một biến thể, dùng T₀ làm đối chứng cùng thông tin |

## 6. Câu hỏi mở cần bạn quyết [TBD]
1. Có máy chủ GPU không, loại nào? (quyết định 4B/8B/14B và phạm vi tầng T1–T3)
2. Reproduce tối thiểu đến đâu: chỉ Bảng 1 với 4B, hay cả 8B/14B và hierarchical?
3. ~~Khi nào cho phép sửa repo?~~ Đã sửa và commit trên nhánh `fix/repro-blockers` (`86d1ba9`, chưa push). Còn lại: có đẩy lên fork không? Có vá tiếp #6, #7 và nhánh vLLM không?
4. "Database" của bạn là bản ghi tổng hợp có kiểm soát hay dữ liệu thật (Spider/BIRD, tài liệu QA)?
5. Mục tiêu đầu ra: bài báo (nơi nộp?), báo cáo nội bộ, hay cả hai?
6. Bật hay tắt thinking của Qwen3 cho Agent 2? (ảnh hưởng đếm token và tính so sánh). Probe 2.11 dùng non-thinking; cờ `--thinking 1` có sẵn nhưng chưa chạy.
7. MedQA trong bảng chính đánh giá bao nhiêu mẫu? (repo chỉ kèm 300 mẫu)
8. Có đưa agent không đồng nhất (Agent 1 ≠ Agent 2 về model) vào phạm vi sau này không?

## 7. Nhật ký thay đổi
| Phiên bản | Ngày | Thay đổi |
|---|---|---|
| v0.1 | 2026-12-13 | Dựng khung từ yêu cầu ba giai đoạn; thêm mục 1.2 (blocker đã kiểm chứng), setting C–G, benchmark ứng viên, tiêu chí thành công |
| v0.2 | 2026-12-13 | Vá repo (mục 1.2b); thêm setting X, T₀; chọn benchmark bất đối xứng nhẹ (2.4b); probe quan sát trên 0.6B (2.11) và đối chiếu công trình 2608.04893 |
| v0.1.1 | 2026-12-13 | Bổ sung kết quả đối chứng bs=1 / pad phải / pad trái vào blocker #5; phát hiện rò rỉ đuôi prompt do cắt `sequences[idx, length:]` khi pad trái |

---

## Phụ lục A — Nguồn và tài sản hiện có
- **Paper:** `papers/LatentMAS.pdf` (arXiv 2511.20639, bản v4).
- **Repo:** `LatentMAS/` (nguyên bản, chưa sửa).
- **Bộ test và môi trường:** `.latentmas_test/` (`venv`: torch 2.5.1+cu121 + transformers 4.57.1; `venv2`: transformers 5.27.1; `tests/`: các script kiểm chứng ở mục 1.2; `hf/`: cache Qwen3-0.6B).
- **Phân tích kiến trúc có sẵn:** `LatentMAS/LatentMAS_architecture_20261112/ANALYSIS_VI.md`.
- **Giới hạn kiểm chứng:** các phát hiện ở mục 1.2 được đo trên Qwen3-0.6B (và một phần Qwen2.5-0.5B/TinyLlama); chưa đo ảnh hưởng lên độ chính xác ở 4B+. Các đối chứng cho blocker #5 (bs=1 / pad phải / pad trái, m=40) chỉ dùng 4 mẫu GSM8K và 512 token nên chỉ có giá trị định tính; cần chạy lại ở quy mô đủ lớn trên model ≥4B trước khi rút ra kết luận về độ chính xác. Log nằm ở `.latentmas_test/tests/e2e_logs_small/`.
