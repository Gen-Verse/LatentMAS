# Asymmetric KV relay — Qwen/Qwen3-4B (4bit)

N = 8 câu mỗi benchmark. EM là số câu khớp đáp án chuẩn; F1 là trung bình. Ô chưa đủ n chỉ là tiến độ. Thời gian gồm prefill/generation, chưa đo truyền cache giữa máy.
Non-thinking, seed 0, temperature 0,001, tối đa 160 token, prompt terse.

## squad (squad.jsonl)

| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 4/8 | 0.645 | 8/8 | 232 | 4.1 | 0 |
| B10 | 4/8 | 0.646 | 8/8 | 242 | 4.9 | 0 |
| B40 | 4/8 | 0.626 | 7/8 | 272 | 8.3 | 0 |
| B80 | 3/8 | 0.585 | 7/8 | 312 | 11.7 | 0 |
| Lps40 | 0/8 | 0.000 | 0/8 | 64 | 9.1 | 0 |
| E40 | 0/8 | 0.000 | 0/8 | 272 | 7.1 | 0 |
| A | 5/8 | 0.689 | 7/8 | 0 | 3.3 | 0 |
| C | 0/8 | 0.000 | 0/8 | 0 | 2.1 | 0 |
| D | 3/8 | 0.571 | 6/8 | 0 | 11.9 | 0 |

So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.

| Setting | Sửa đúng | Làm sai | n cặp |
|---|---:|---:|---:|
| B10 | 0 | 0 | 8 |
| B40 | 0 | 0 | 8 |
| B80 | 0 | 1 | 8 |
| Lps40 | 0 | 4 | 8 |
| E40 | 0 | 4 | 8 |
| D | 0 | 1 | 8 |

## hotpot (hotpot.jsonl)

| Setting | EM / n thực tế | F1 | Chứa đáp án | KV token TB | Giây TB | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 4/8 | 0.729 | 5/8 | 559 | 4.5 | 0 |
| B10 | 4/8 | 0.729 | 5/8 | 569 | 5.3 | 0 |
| B40 | 3/8 | 0.667 | 4/8 | 599 | 7.8 | 0 |
| B80 | 3/8 | 0.667 | 4/8 | 639 | 12.1 | 0 |
| Lps40 | 1/8 | 0.188 | 1/8 | 64 | 8.3 | 0 |
| E40 | 1/8 | 0.237 | 1/8 | 599 | 7.8 | 0 |
| A | 4/8 | 0.729 | 5/8 | 0 | 3.5 | 0 |
| C | 1/8 | 0.250 | 1/8 | 0 | 1.3 | 0 |
| D | 3/8 | 0.667 | 4/8 | 0 | 10.5 | 0 |

So theo cặp trên cùng câu hỏi, lấy B0 làm tham chiếu.

| Setting | Sửa đúng | Làm sai | n cặp |
|---|---:|---:|---:|
| B10 | 0 | 0 | 8 |
| B40 | 0 | 1 | 8 |
| B80 | 0 | 1 | 8 |
| Lps40 | 0 | 3 | 8 |
| E40 | 0 | 3 | 8 |
| D | 0 | 1 | 8 |

