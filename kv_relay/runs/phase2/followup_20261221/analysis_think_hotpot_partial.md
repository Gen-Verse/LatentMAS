# think_hotpot_partial

Nguồn: runs/phase2/followup_20261221/think_hotpot/records.jsonl

Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). Chưa phải giám khảo LLM.

## all

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| C | 17 | 2 | 2 | 6 | 0.21 |
| D | 17 | 9 | 13 | 14 | 0.71 |
| B0 | 17 | 8 | 12 | 15 | 0.66 |
| B10 | 17 | 8 | 12 | 15 | 0.65 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 17 | 3 | 3 | 14 | 0 | 10 | 0.0/6.0 |
| D | 17 | 15 | 16 | 1 | 1 | 0 | 1.0/0.0 |
| B10 | 17 | 15 | 16 | 1 | 0 | 0 | 0.0/0.0 |

