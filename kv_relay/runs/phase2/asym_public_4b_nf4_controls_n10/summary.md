# Asymmetric KV relay — Qwen/Qwen3-4B (4bit)

N = 10 câu mỗi benchmark. EM là số câu khớp đáp án chuẩn; F1 là trung bình. Ô chưa đủ n chỉ là tiến độ. Thời gian gồm prefill/generation, chưa đo truyền cache giữa máy.
Non-thinking, seed 0, temperature 0,001, tối đa 160 token, prompt terse.

## squad (squad_n48.jsonl)

| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| B0 | Chờ | — | — | — | — | — |
| C | 0/10 | 0.000 | 0/10 | 0 | 2.0 | 0 |
| Lps40 | 0/10 | 0.000 | 0/10 | 64 | 8.3 | 0 |
| D | Chờ | — | — | — | — | — |

So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.

| Setting | Sửa đúng | Làm sai | n cặp |
|---|---:|---:|---:|

## hotpot (hotpot_n48.jsonl)

| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| B0 | Chờ | — | — | — | — | — |
| C | 1/10 | 0.200 | 1/10 | 0 | 1.3 | 0 |
| Lps40 | 1/10 | 0.150 | 1/10 | 64 | 9.2 | 0 |
| D | Chờ | — | — | — | — | — |

So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.

| Setting | Sửa đúng | Làm sai | n cặp |
|---|---:|---:|---:|

