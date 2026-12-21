# dbonly_squad

Nguồn: runs/phase2/dbonly_20261221/kdb_squad.jsonl, runs/phase2/asym_public_4b_nf4_n48/squad/latent/records.jsonl, runs/phase2/asym_public_4b_nf4_n48/squad/text/records.jsonl, runs/phase2/asym_public_4b_nf4_controls_n10/squad/controls/records.jsonl, runs/phase2/followup_20261221/nt_ext_squad/records.jsonl, runs/phase2/followup_20261221/nt_ctrl_squad/records.jsonl

Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). Chưa phải giám khảo LLM.

## all

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| C | 100 | 6 | 13 | 9 | 0.16 |
| Lps40 | 100 | 8 | 15 | 11 | 0.18 |
| B0 | 100 | 71 | 91 | 85 | 0.82 |
| B10 | 100 | 70 | 91 | 86 | 0.82 |
| Kdb0 | 100 | 69 | 87 | 82 | 0.79 |
| Kdb10 | 100 | 69 | 86 | 82 | 0.80 |
| Kqi0 | 100 | 7 | 18 | 11 | 0.20 |
| B2 | 100 | 70 | 91 | 85 | 0.82 |
| B20 | 100 | 70 | 89 | 84 | 0.82 |
| B5 | 100 | 70 | 91 | 86 | 0.82 |
| D | 100 | 68 | 85 | 82 | 0.79 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 100 | 6 | 11 | 89 | 0 | 78 | 0.0/65.0 |
| Lps40 | 100 | 7 | 13 | 87 | 0 | 76 | 1.0/64.0 |
| B10 | 100 | 90 | 94 | 6 | 0 | 0 | 0.0/1.0 |
| Kdb0 | 100 | 85 | 91 | 9 | 0 | 4 | 2.0/4.0 |
| Kdb10 | 100 | 83 | 89 | 11 | 0 | 5 | 3.0/5.0 |
| Kqi0 | 100 | 10 | 16 | 84 | 0 | 73 | 1.0/65.0 |
| B2 | 100 | 94 | 97 | 3 | 0 | 0 | 0.0/1.0 |
| B20 | 100 | 87 | 91 | 9 | 1 | 3 | 1.0/2.0 |
| B5 | 100 | 93 | 97 | 3 | 0 | 0 | 0.0/1.0 |
| D | 100 | 75 | 87 | 13 | 0 | 6 | 5.0/8.0 |

Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: 89/100

