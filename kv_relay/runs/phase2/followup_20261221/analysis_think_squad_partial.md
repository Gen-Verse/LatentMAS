# think_squad_partial

Nguồn: runs/phase2/followup_20261221/think_squad/records.jsonl

Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). Chưa phải giám khảo LLM.

## all

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| C | 29 | 0 | 0 | 4 | 0.05 |
| D | 29 | 18 | 25 | 28 | 0.75 |
| B0 | 29 | 18 | 25 | 29 | 0.74 |
| B10 | 29 | 19 | 25 | 29 | 0.75 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 29 | 2 | 2 | 27 | 0 | 25 | 0.0/18.0 |
| D | 29 | 22 | 28 | 1 | 0 | 0 | 1.0/1.0 |
| B10 | 29 | 23 | 24 | 5 | 1 | 1 | 1.0/0.0 |

