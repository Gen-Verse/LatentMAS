# LatentMAS — phân tích bổ sung KV cache relay

Ngày 18/12/2026. Phạm vi là giai đoạn 2 của LatentMAS, theo giả thuyết H0–H5 trong [báo cáo thí nghiệm chính](../KV_RELAY_EXPERIMENT_REPORT_VI.md). Chỉ sử dụng kết quả từ pipeline Planner → Critic → Refiner → Judger và các probe của repo LatentMAS. Số liệu dùng để quan sát log trên mẫu nhỏ.

## 1. Các thí nghiệm đã thực hiện

| Mục trong báo cáo chính | Thí nghiệm | Trạng thái |
|---|---|---|
| 11.4.1–11.4.4 | P1: accuracy, P2: cắt các vị trí latent theo attention, P3: chuẩn K/V, P4: chuyển mask giữa agent/câu hỏi | 4B NF4, 30 câu, dữ liệu từ lượt trước |
| 11.4.5 | Q1: relay bất đối xứng, tách prompt KV và latent | 4B NF4, 3 bộ × 16 item, dữ liệu từ lượt trước |
| 11.4.6 | Quét m = 0, 10, 20, 40, 80 trên 4B NF4 | 30 câu, dữ liệu từ lượt trước |
| 11.4.8 | Chạy lại P1–P4 và quét m trên cùng Qwen3-0.6B ở BF16 và NF4 | Hoàn thành mới. 30 câu mỗi cấu hình, 120 bản ghi quét mỗi cấu hình |
| 11.4.10 | Đối chiếu H0–H5 trên 3 cấu hình, dùng chung câu hỏi | Phân tích bổ sung từ các bản ghi P1–P4 và quét m đã hoàn thành |
| 11.4.11 | Kiểm toán cách chấm, câu bị hại theo dtype và chi phí asymmetric relay | Hoàn thành từ raw log; 30 câu mỗi cấu hình và 16 item mỗi bộ bất đối xứng |

Tất cả ba cấu hình dùng 30 câu đầu GSM8K test, non-thinking, greedy, tối đa 384 token. P1–P4 dùng m = 40; KL dùng tối đa 40 token tham chiếu. `kv_phase2.py` gọi prompt và latent generator của repo, đồng thời dùng vòng greedy và attention mask riêng từ `kv_attn_probe.py`. Bản đối chiếu gần paper bằng `launch.py`, thinking và model BF16 lớn hơn vẫn chờ chọn máy.

## 2. H0 — latent relay tác động đến đáp án thế nào?

| Điều kiện (đúng trên 30 câu) | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---|---:|---:|---:|
| `solo`, câu hỏi riêng của Judger | 26 | 14 | 12 |
| `m0`, relay prompt KV | 28 | 15 | 12 |
| `full`, m = 40 | 18 | 12 | 7 |
| `cutZ`, Judger che toàn bộ vị trí latent | 26 | 15 | 11 |
| `cutZP`, Judger che latent Planner | 20 | 13 | 6 |
| `keepZP8`, giữ 8 latent Planner có attention cao nhất | 17 | 8 | 5 |
| Chỉ `full` đúng : chỉ `m0` đúng | 0 : 10 | 2 : 5 | 2 : 7 |

Quét số bước latent:

| m | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---:|---:|---:|---:|
| 0 | 28 | 15 | 12 |
| 10 | 26 | 14 | 10 |
| 20 | 21 | 13 | 7 |
| 40 | 18 | 12 | 7 |
| 80 | 7 | 9 | 8 |

**Quan sát.** Ở 0.6B BF16, chuyển từ m0 sang m40 giảm 3 câu đúng. NF4 giảm 5 câu. Cả hai đều có một số câu được sửa đúng cùng với nhiều câu bị hại hơn. Mọi m > 0 đã thử cho tổng số câu đúng thấp hơn m0, nhưng NF4 trên 0.6B tăng nhẹ ở m = 80 so với m = 40.

**Diễn giải.** NF4 không phải điều kiện cần để thấy mức giảm ở thiết lập thử nghiệm 0.6B. Ảnh hưởng có thể phụ thuộc checkpoint, thinking, cách căn chỉnh latent và ngân sách sinh. Chưa có cặp 4B BF16/NF4 cùng điều kiện.

### Kiểu lỗi phụ thuộc model

| Trong các câu `full` sai | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---|---:|---:|---:|
| Tổng số câu sai | 12 | 18 | 23 |
| Không kết thúc trước giới hạn 384 token | 9 | 1 | 0 |
| Thiếu `\boxed` | 9 | 5 | 5 |
| Median số token sinh | 384 | 102 | 112 |

Hiện tượng 4B thường sinh đến giới hạn token khi sai. Với 0.6B, phần lớn câu sai vẫn kết thúc và câu trả lời ngắn hơn. Vì vậy cần phân tích nội dung đáp án sai bên cạnh hiện tượng sinh lặp.

`cutZ` vẫn khác `m0` dù đôi khi có tổng số câu đúng bằng nhau. Mask tác động khi Judger đọc cache; trước đó Critic và Refiner đã có thể xử lý latent. Vị trí RoPE của các phần prompt cũng còn theo chuỗi đầy đủ. Đối chiếu `cutZ` với `m0` cần giữ khác biệt này trong diễn giải.

## 3. H1–H3 — vùng latent quan trọng và chuyển mask

Chỉ tính KL trên các câu có đủ đáp án tham chiếu: 30, 28 và 30 câu. Ngưỡng KL > 0,5 kế thừa từ phân tích trước, không dùng để lọc các câu khi tính accuracy.

| Số đo | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---|---:|---:|---:|
| Cắt toàn bộ Z_P, KL > 0,5 | 13/30 | 3/28 | 0/30 |
| KL cắt top-1 theo attention, trung bình | 0,882 | 0,071 | 0,007 |
| KL cắt top-4 theo attention, trung bình | 1,174 | 0,078 | 0,010 |
| KL cắt 4 vị trí ngẫu nhiên, trung bình | 0,075 | 0,011 | 0,002 |
| Câu bị hại ở m40 có KL > 0,5 | 6/10 | 0/5 | 0/7 |
| Spearman attention giữa Critic/Judger, median | 0,880 (n=30) | 0,837 (n=28) | 0,803 (n=30) |

Trong 3 câu BF16 có KL > 0,5, cắt top-1 tạo trung bình 88% hiệu ứng của cắt toàn bộ Planner latent; cắt top-4 tạo 97%. Với NF4 trên 0.6B, không có câu nào đạt ngưỡng này nên tỷ lệ không xác định. Hiệu ứng tập trung mạnh vào ít vị trí có bằng chứng ở 4B và một số câu 0.6B BF16; chưa xác nhận được rằng những vị trí đó chịu trách nhiệm cho lỗi đáp án trên 0.6B.

Đối chiếu mask trên cùng tập câu có đủ bốn nguồn mask và có profile tham chiếu của câu trước:

| Nguồn mask top-4 | 4B NF4 (n=29) | 0.6B BF16 (n=25) | 0.6B NF4 (n=29) |
|---|---:|---:|---:|
| Judger cùng câu | 1,057 | 0,0876 | 0,0103 |
| Critic cùng câu | 0,890 | 0,0871 | 0,0106 |
| Judger câu trước | 0,148 | 0,0014 | 0,0062 |
| Ngẫu nhiên | 0,065 | 0,0121 | 0,0018 |

**H2 (theo role).** Trên ba cấu hình, hồ sơ attention của Critic và Judger cùng câu khá giống nhau; mask Critic chuyển sang Judger đạt hiệu ứng KL gần mask của Judger. Nhận định H2 ở mức vị trí vẫn chưa được ủng hộ trong các phép đo này.

**H3 (theo câu hỏi).** Mask câu trước tạo hiệu ứng thấp hơn mask cùng câu. Trên 0.6B NF4, các trị tuyệt đối KL đều nhỏ, nên chưa kết luận được ý nghĩa thực dụng. Cặp BF16/NF4 của cùng 0.6B có trung bình 1,82/4 vị trí top-4 chung trên 28 câu cùng có KL. Đây là độ trùng của attention ranking, chưa phải kết quả chuyển mask giữa hai dtype.

**Insight cho pruning.** KL trên 40 token đầu bỏ sót tất cả các câu bị hại có KL đo được ở 0.6B theo ngưỡng 0,5. Cần dùng accuracy đầu-cuối để chọn một phương pháp cắt latent.

## 4. H4–H5 — cấu trúc cache và norm

H4 (latent muộn lặp lại) chưa có số đo mới trong các record P1–P4. Kết quả cũ về centred cosine còn giới hạn ở pilot 4B.

H5: tính chuẩn đúng theo các vùng `P_*`, tách các vùng `Z_*` khỏi nhóm prompt. Mỗi ô là trung bình trên các câu có KL.

| Chuẩn | 4B NF4 | 0.6B BF16 | 0.6B NF4 |
|---|---:|---:|---:|
| ‖K‖ Planner latent | 27,84 | 53,29 | 53,50 |
| ‖K‖ top-4 Planner theo attention | 27,32 | 50,03 | 50,83 |
| Spearman(attention, ‖K‖), trung bình | −0,45 | −0,71 | −0,59 |
| ‖V‖ Planner latent | 10,99 | 21,78 | 22,45 |
| ‖V‖ top-4 Planner theo attention | 10,67 | 23,42 | 26,04 |

Chuẩn K của các vị trí attention cao thấp hơn trung bình Planner latent trong cả ba cấu hình. Ở hai cấu hình 0.6B, chuẩn V của top-4 cao hơn trung bình latent. Tín hiệu này cần phân tích thêm bằng hướng K/V, nội dung và sai lệch đáp án; bảng norm hiện tại chưa xác định nguyên nhân gây hại.

## 5. Tình trạng nghiên cứu

| Giả thuyết LatentMAS | Mức kết luận hiện tại |
|---|---|
| H0 — receiver dùng latent | Tác động đến accuracy và phân phối đầu ra lặp lại ở các cấu hình thử nghiệm; hiệu ứng trung bình bất lợi |
| H1 — tác động tập trung ít slot | Bằng chứng trên KL ở 4B NF4 và 3 câu 0.6B BF16; cần thí nghiệm cắt theo accuracy |
| H2 — phụ thuộc role | Chưa ủng hộ ở mức position với các role đã đo |
| H3 — phụ thuộc câu hỏi | Có bằng chứng về attention mask; chưa đo hiệu quả cắt đầu-cuối |
| H4 — latent muộn lặp lại | Chưa có phép đo bổ sung |
| H5 — vị trí quan trọng là điểm ngoại lai về norm | Không thấy chuẩn K lớn bất thường; chuẩn V ở 0.6B cần kiểm tra ý nghĩa |
| Q1 — latent mang thông tin gì | Chưa chạy thêm asymmetric benchmark hoặc swap/probe để đọc nội dung |

Pipeline gần paper đã hoàn tất pilot n=2 local, đang chạy n=30 seed 1 (mục 8). Tiếp theo là đối chiếu trên server, quét m nhỏ, cắt top-k và chấm accuracy đầu-cuối, asymmetric benchmark khó hơn. Giai đoạn 3 nén cache vẫn chưa bắt đầu.

## 6. Dữ liệu và tái lập

- [P1–P4 4B NF4](runs/phase2/gsm8k_4b/records.jsonl), [quét m 4B](runs/phase2/msweep_4b/records.jsonl).
- [P1–P4 0.6B BF16](runs/phase2/gsm8k_0p6b_bf16/records.jsonl), [quét m BF16](runs/phase2/msweep_0p6b_bf16/records.jsonl).
- [P1–P4 0.6B NF4](runs/phase2/gsm8k_0p6b_nf4/records.jsonl), [quét m NF4](runs/phase2/msweep_0p6b_nf4/records.jsonl).
- [Tổng hợp precision trước đó](runs/phase2/precision_comparison/summary.md), [số liệu đối chiếu H0–H5](runs/phase2/hypotheses_followup_20261218/analysis.json), [mã phân tích mới](phase2_hypothesis_followup.py).

```powershell
# Từ thư mục D:\Projects\a2i2
& .\.latentmas_test\venv\Scripts\python.exe -B -X utf8 .\kv_relay\phase2_hypothesis_followup.py
```

## 7. Kiểm toán bổ sung từ raw log

### 7.1 Kiểm tra độ nhạy với cách chấm

Đã dùng parser hiện hành của repo tính lại điểm từ các câu trả lời đã lưu. Kết quả khớp điểm trong log. Sau đó chỉ tính đúng khi có `\boxed` đóng đủ ngoặc và đã kết thúc sinh. Đây là tiêu chí bổ sung để kiểm tra độ nhạy, giữ nguyên các mẫu và cấu hình.

| Model | m0 theo log | Full m40 theo log | m0 chấm chặt | Full m40 chấm chặt |
|---|---:|---:|---:|---:|
| 4B NF4 | 28/30 | 18/30 | 28/30 | 16/30 |
| 0.6B BF16 | 15/30 | 12/30 | 15/30 | 12/30 |
| 0.6B NF4 | 12/30 | 7/30 | 12/30 | 7/30 |

Mức giảm khi thêm 40 latent steps vẫn giữ khi chấm chặt. So hai dtype ở 0.6B trên cùng 30 câu: 5 câu BF16 bị hại, 7 câu NF4 bị hại (full sai, m0 đúng), giao giữa hai tập rỗng. Trong 8 câu m0 đúng ở cả hai dtype, full làm sai 0/8 với BF16 và 4/8 với NF4. Như vậy hiệu ứng tổng hợp lặp lại, nhưng các mẫu bị ảnh hưởng phụ thuộc dtype và khả năng ban đầu của model.

### 7.2 Đối chiếu chi phí trực tiếp của asymmetric relay

Số đo từ `t1+t2` của runner (4B NF4, 16 item mỗi bộ), gồm tạo cache hoặc ghi chú và trả lời, có synchronize GPU. Thời gian truyền sang máy/GPU khác chưa được đo. Cache ở NF4 vẫn dùng BF16 trong các lần chạy này.

| Bộ | D đúng / thời gian TB | B0 đúng / thời gian TB | B40 đúng / thời gian TB |
|---|---|---|---|
| eq_linear | 16/16 · 6,65 s | 16/16 · 1,70 s | 16/16 · 7,64 s |
| eq_compose | 15/16 · 14,70 s | 16/16 · 11,78 s | 15/16 · 15,51 s |
| reg_lookup | 16/16 · 8,69 s | 15/16 · 6,61 s | 15/16 · 10,64 s |

B0 và D đạt 47/48, B40 đạt 46/48. B0 nhanh hơn D ở cả ba bộ, nhưng phải giữ thêm KV. Ví dụ reg_lookup cần trung bình 939 vị trí relay (khoảng 132 MiB theo 144 KiB/vị trí trong log). B40 chậm hơn D ở cả ba bộ và không cứu item nào mà B0 sai. Một lợi thế quan sát được của KV relay nằm ở việc dùng lại prompt KV mà không sinh ghi chú văn bản. Cần đo thêm chi phí di chuyển cache nếu agents chạy phân tán.

### 7.3 Artifact và điểm cần giải quyết

- [Mã kiểm toán](phase2_score_cost_audit.py), [số liệu](runs/phase2/score_cost_audit_20261218/analysis.json), [điểm từng câu](runs/phase2/score_cost_audit_20261218/gsm8k_per_condition.csv).
- Đối chiếu pipeline gần paper dùng [config và launcher](runs/phase2/paper_like_server/README_VI.md). Đã thêm nhóm m=0 có `--relay_kv_at_m0` để so đúng với P1. Ma trận server có 18 job qua ba seed.

## 8. Pipeline gần paper trên máy cục bộ

Qwen3-0.6B BF16, GTX 1650, GSM8K test, sequential, thinking, temperature 0,6, top-p 0,95, max_new_tokens 2048, seed 1. Sáu pilot chạy qua `LatentMAS/launch.py`, n=2 câu đầu (trùng hai câu của probe).

| Điều kiện | Đúng / n | Thời gian (s) | Token output cuối | Đóng thinking ngay |
|---|---:|---:|---:|---:|
| Baseline | 2/2 | 47,6 | 929 | 0/2 |
| TextMAS | 2/2 | 103,3 | 394 | 0/2 |
| LatentMAS m=0, Judger riêng | 2/2 | 51,6 | 1034 | 0/2 |
| Prompt KV m=0 | 1/2 | 11,0 | 195 | 2/2 |
| LatentMAS m=10 | 2/2 | 51,0 | 960 | 0/2 |
| LatentMAS m=40 | 2/2 | 53,3 | 692 | 0/2 |

Prompt KV m0 làm Judger đóng `</think>` ngay ở cả hai câu, sinh theo kiểu Original Plan/Feedback và sai phép tính câu đầu. Khi thêm latent m10 hoặc m40, câu đầu được sửa đúng và cả hai câu đều có output bắt đầu bằng reasoning thay vì đóng thinking ngay. Giả thuyết cần kiểm tra tiếp là KV relay thay đổi chế độ reasoning của Judger và latent có thể ảnh hưởng đến sự thay đổi ấy. n=2 dùng để kiểm tra pipeline; chưa đủ khẳng định hiệu ứng trên GSM8K. Môi trường local có torch 2.5.1+cu121, transformers 4.57.1, numpy 2.4.6 (requirements ghi numpy<2).

**Tiến độ n=30:** đã khởi động sáu job seed 1 trên local. Server dự kiến dùng Qwen3-4B BF16 và ba seed sau lượt local. Dùng chung [runner](run_paperlike.py), [config](runs/phase2/paper_like_server/config.json) và [hướng dẫn chuyển hệ thống](runs/phase2/paper_like_server/README_VI.md). Kết quả pilot đã được lưu [tại đây](runs/phase2/paper_like_local/pilot_results.tsv). Raw outputs của mỗi lượt ở [paper_like_local](runs/phase2/paper_like_local/).

### 8.1 Kết quả cập nhật n=30

[Bảng kết quả được cập nhật tự động mỗi phút](runs/phase2/paper_like_local/full_seed1_results.md), gồm các job đã hoàn thành, số token, số latent steps, số câu đổi từ đúng sang sai hoặc ngược lại.

| Điều kiện | Đúng / n | Thời gian (s) | Token output cuối | Đóng thinking ngay |
|---|---:|---:|---:|---:|
| Prompt KV m=0 | 1/30 | 253,8 | 4133 | 30/30 |
| LatentMAS m=0, Judger riêng | 20/30 | 1311,0 | 23993 | 0/30 |
| LatentMAS m=10 | 20/30 | 1471,5 | 22423 | 0/30 |
| LatentMAS m=40 | 16/30 | 1478,5 | 22210 | 0/30 |
| Baseline | 20/30 | 1752,4 | 32415 | 0/30 |
| TextMAS | OOM sau 5/30 | — | — | — |

Prompt KV m0 có 30/30 câu mang kiểu Original Plan/Feedback và đóng `</think>` ngay. Hai nhãn này có trong prompt Critic, nên đây là dấu hiệu chuyển định dạng của role qua prompt KV. Đối chiếu cùng 30 câu (cả question và gold) với probe BF16 non-thinking, correct giảm từ 15/30 xuống 1/30; 14 câu chuyển đúng sang sai. Kiểm toán log probe non-thinking ở cả ba cấu hình model/dtype cho thấy 0/30 câu đồng thời chứa hai nhãn này trong từng điều kiện solo/m0/full/cutZ. [Predictions n=30](runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_prompt_kv/seed-1/preds.jsonl), [kiểm toán định dạng non-thinking](runs/phase2/paper_like_local/nonthinking_role_format_audit.tsv).

**Cập nhật 19/12/2026.** Judger riêng và m10 cùng đạt 20/30. Prompt KV làm sai 19 câu so với Judger riêng. m10 sửa 19 câu so với prompt KV; so với Judger riêng, m10 sửa 4 câu và làm sai 4 câu. Tỷ lệ lặp định dạng Critic của m10 vẫn là 28/30, dù 0/30 đóng thinking ngay. Đây là bằng chứng cho H6 tại một seed: thêm latent khôi phục reasoning và accuracy đã mất khi relay prompt KV. Cần kiểm tra vai trò của thẻ thinking ở sender bằng các ablation `prompt_kv_sender_omit` và `prompt_kv_sender_closed` đã chuẩn bị, giữ nguyên prompt của Judger. [Raw m0](runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_latent_m0/seed-1/preds.jsonl), [raw m10](runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_latent_m10/seed-1/preds.jsonl).

Kiểm tra chấm chặt thêm điều kiện có boxed hoàn chỉnh cho kết quả Judger riêng 20/30, prompt KV 1/30, m10 18/30. Như vậy hai câu m10 đúng theo parser thiếu boxed hoàn chỉnh. Chưa đo EOS trong pipeline này. [Kiểm toán](runs/phase2/paper_like_local/thinking_behavior_audit_seed1.json).

m40 lần đầu dừng do CUDA OOM sau 6/30 câu. Lượt lỗi đã lưu trong `attempts`. Lượt chạy lại m40 và baseline thành công với `--release-cuda-cache`, TextMAS dừng do OOM sau 5/30 câu. m40 đúng 16/30 (boxed 12/30), baseline đúng 20/30 (boxed 19/30). Kết quả thời gian cần ghi nhận khác biệt quản lý bộ nhớ. Pilot H6 n=2 bị hoãn do thiếu job TextMAS hoàn chỉnh.

## 9. Đánh giá riêng asymmetric benchmark công khai

Ngày 20/12/2026, chạy Qwen3-4B NF4, non-thinking, temperature 0,001, max_new_tokens 160 trên 8 mẫu SQuAD và 8 mẫu HotpotQA sẵn có. Hai benchmark có output riêng. Cùng một tập câu hỏi được dùng cho mọi setting trong mỗi benchmark. Các điều kiện KV B0/B10/B40/B80/Lps40/E40 và đối chứng A/C chạy trước, tiếp đó mới chạy D (text relay).

Mục tiêu kiểm tra xem khoảng cách giữa prompt KV và latent KV thay đổi ra sao khi database là văn bản tự nhiên, đặc biệt với HotpotQA cần kết hợp thông tin nhiều đoạn. Bảng kết quả ghi n thực tế, EM, F1, KV token, latency và số lỗi. [Runner](run_public_asym.py), [bảng kết quả](runs/phase2/asym_public_4b_nf4/summary.md).

SQuAD n=8: B0/B10/B40 cùng 4/8 EM; B80 và D 3/8; A 5/8; C/E40/Lps40 đều 0/8. B0 chứa đáp án ở 8/8, B40 7/8. HotpotQA n=8: B0/B10/A 4/8, B40/B80/D 3/8, C/E40/Lps40 1/8. Text relay mất trung bình 11,9 s (SQuAD) và 10,5 s (HotpotQA) so với B0 4,1 s và 4,5 s. Tổng 144 lượt đánh giá, 0 lỗi thực thi. [SQuAD](runs/phase2/asym_public_4b_nf4/squad/summary.md), [HotpotQA](runs/phase2/asym_public_4b_nf4/hotpot/summary.md).

## 10. Mở rộng mẫu n=48 mỗi benchmark

Hai tập mới dùng validation đã có trong cache (`squad_n48.jsonl`, `hotpot_n48.jsonl`), seed chọn mẫu 7. Xác minh 48 ID duy nhất mỗi bộ, 8 mẫu đầu trùng lượt pilot. Chỉ B0/B2/B5/B10/B20 và D, trong đó chạy toàn bộ KV trên hai bộ trước rồi mới chạy D. Thiết lập inference giữ như mục 9. Tổng 576 lượt đánh giá, đang chạy cục bộ. [SQuAD n=48](runs/phase2/asym_public_4b_nf4_n48/squad/summary.md), [HotpotQA n=48](runs/phase2/asym_public_4b_nf4_n48/hotpot/summary.md), [tổng kết cập nhật](runs/phase2/asym_public_4b_nf4_n48/summary.md).
