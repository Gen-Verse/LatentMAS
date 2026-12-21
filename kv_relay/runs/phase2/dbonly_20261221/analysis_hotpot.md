# dbonly_hotpot

Nguồn: runs/phase2/dbonly_20261221/kdb_hotpot.jsonl, runs/phase2/asym_public_4b_nf4_n48/hotpot/latent/records.jsonl, runs/phase2/asym_public_4b_nf4_n48/hotpot/text/records.jsonl, runs/phase2/asym_public_4b_nf4_controls_n10/hotpot/controls/records.jsonl, runs/phase2/followup_20261221/nt_ext_hotpot/records.jsonl, runs/phase2/followup_20261221/nt_ctrl_hotpot/records.jsonl

Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). Chưa phải giám khảo LLM.

## all

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| C | 100 | 17 | 19 | 17 | 0.21 |
| Lps40 | 100 | 18 | 20 | 19 | 0.21 |
| B0 | 100 | 62 | 73 | 65 | 0.74 |
| B10 | 100 | 62 | 74 | 66 | 0.75 |
| Kdb0 | 100 | 58 | 70 | 61 | 0.70 |
| Kdb10 | 100 | 57 | 70 | 62 | 0.69 |
| Kqi0 | 100 | 26 | 30 | 26 | 0.30 |
| B2 | 100 | 61 | 73 | 65 | 0.74 |
| B20 | 100 | 60 | 73 | 64 | 0.73 |
| B5 | 100 | 61 | 73 | 65 | 0.74 |
| D | 100 | 62 | 77 | 67 | 0.76 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 100 | 20 | 21 | 79 | 2 | 56 | 2.0/47.0 |
| Lps40 | 100 | 21 | 22 | 78 | 2 | 55 | 2.0/46.0 |
| B10 | 100 | 95 | 97 | 3 | 2 | 1 | 2.0/2.0 |
| Kdb0 | 100 | 88 | 90 | 10 | 1 | 4 | 1.0/5.0 |
| Kdb10 | 100 | 90 | 93 | 7 | 0 | 3 | 0.0/5.0 |
| Kqi0 | 100 | 35 | 36 | 64 | 2 | 45 | 2.0/38.0 |
| B2 | 100 | 97 | 99 | 1 | 0 | 0 | 0.0/1.0 |
| B20 | 100 | 96 | 99 | 1 | 0 | 0 | 0.0/2.0 |
| B5 | 100 | 96 | 98 | 2 | 1 | 1 | 1.0/2.0 |
| D | 100 | 82 | 86 | 14 | 6 | 2 | 4.0/4.0 |

Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: 95/100

