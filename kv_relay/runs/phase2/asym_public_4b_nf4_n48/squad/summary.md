# Asymmetric KV relay — Qwen/Qwen3-4B (4bit)

N = 48 câu mỗi benchmark. EM là số câu khớp đáp án chuẩn; F1 là trung bình. Ô chưa đủ n chỉ là tiến độ. Thời gian gồm prefill/generation, chưa đo truyền cache giữa máy.
Non-thinking, seed 0, temperature 0,001, tối đa 160 token, prompt terse.

## squad (squad_n48.jsonl)

| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 31/48 | 0.765 | 40/48 | 252 | 3.3 | 0 |
| B2 | 30/48 | 0.757 | 40/48 | 254 | 3.5 | 0 |
| B5 | 30/48 | 0.756 | 41/48 | 257 | 3.7 | 0 |
| B10 | 30/48 | 0.757 | 41/48 | 262 | 4.1 | 0 |
| B20 | 31/48 | 0.774 | 40/48 | 272 | 5.1 | 0 |
| D | 30/48 | 0.741 | 40/48 | 0 | 8.3 | 0 |

So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.

| Setting | Sửa đúng | Làm sai | n cặp |
|---|---:|---:|---:|
| B2 | 0 | 1 | 48 |
| B5 | 0 | 1 | 48 |
| B10 | 0 | 1 | 48 |
| B20 | 1 | 1 | 48 |
| D | 3 | 4 | 48 |

