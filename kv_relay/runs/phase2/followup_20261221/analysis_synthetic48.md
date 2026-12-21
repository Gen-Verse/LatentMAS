# Synthetic 48 (Qwen3-4B nf4)

Nguồn: runs/phase2/asym_4b/records.jsonl

Khớp mềm = bằng nhau sau chuẩn hoá, hoặc chứa nhau, hoặc F1 token >= 0,8 (xem docstring `followup_analysis.py`). Chưa phải giám khảo LLM.

## eq_compose_n20

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| A | 16 | 16 | 16 | 16 | 1.00 |
| C | 16 | 0 | 0 | 0 | 0.00 |
| D | 16 | 15 | 16 | 16 | 0.94 |
| B0 | 16 | 16 | 16 | 16 | 1.00 |
| B10 | 16 | 15 | 16 | 16 | 0.94 |
| B40 | 16 | 15 | 16 | 16 | 0.94 |
| B80 | 16 | 11 | 11 | 11 | 0.69 |
| Lps40 | 16 | 0 | 0 | 0 | 0.00 |
| E40 | 16 | 0 | 0 | 1 | 0.00 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 16 | 16 | 16 | 0 | 0 | 0 | 0/0 |
| C | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |
| D | 16 | 15 | 16 | 0 | 0 | 0 | 0/1 |
| B10 | 16 | 15 | 16 | 0 | 0 | 0 | 0/1 |
| B40 | 16 | 15 | 16 | 0 | 0 | 0 | 0/1 |
| B80 | 16 | 11 | 11 | 5 | 0 | 5 | 0/5 |
| Lps40 | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |
| E40 | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |

Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: 11/16

## eq_linear_n20

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| A | 16 | 16 | 16 | 16 | 1.00 |
| C | 16 | 0 | 0 | 0 | 0.00 |
| D | 16 | 16 | 16 | 16 | 1.00 |
| B0 | 16 | 16 | 16 | 16 | 1.00 |
| B10 | 16 | 16 | 16 | 16 | 1.00 |
| B40 | 16 | 16 | 16 | 16 | 1.00 |
| B80 | 16 | 15 | 15 | 15 | 0.94 |
| Lps40 | 16 | 0 | 0 | 0 | 0.00 |
| E40 | 16 | 0 | 0 | 1 | 0.00 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 16 | 16 | 16 | 0 | 0 | 0 | 0/0 |
| C | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |
| D | 16 | 16 | 16 | 0 | 0 | 0 | 0/0 |
| B10 | 16 | 16 | 16 | 0 | 0 | 0 | 0/0 |
| B40 | 16 | 16 | 16 | 0 | 0 | 0 | 0/0 |
| B80 | 16 | 15 | 15 | 1 | 0 | 1 | 0/1 |
| Lps40 | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |
| E40 | 16 | 0 | 0 | 16 | 0 | 16 | 0/16 |

Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: 15/16

## reg_lookup_n20

| Setting | n | EM | Khớp mềm | Chứa đáp án | F1 TB |
|---|---:|---:|---:|---:|---:|
| A | 16 | 16 | 16 | 16 | 1.00 |
| C | 16 | 0 | 0 | 0 | 0.00 |
| D | 16 | 16 | 16 | 16 | 1.00 |
| B0 | 16 | 15 | 15 | 15 | 0.94 |
| B10 | 16 | 15 | 15 | 15 | 0.94 |
| B40 | 16 | 15 | 15 | 15 | 0.94 |
| B80 | 16 | 12 | 14 | 14 | 0.78 |
| Lps40 | 16 | 0 | 0 | 0 | 0.00 |
| E40 | 16 | 2 | 2 | 2 | 0.12 |

Tương đồng đầu ra so với B0 (cùng câu hỏi): `giống chuẩn hoá` = cụm đáp án bằng nhau sau chuẩn hoá; `giống mềm` = khớp mềm giữa hai đáp án; `câu có khác` = số câu mà đáp án khác B0 theo nghĩa mềm; `sửa/làm sai` theo khớp mềm so với gold.

| Setting | n cặp | giống chuẩn hoá | giống mềm | câu có khác | sửa đúng (mềm) | làm sai (mềm) | sửa/sai EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 16 | 15 | 15 | 1 | 1 | 0 | 1.0/0.0 |
| C | 16 | 0 | 0 | 16 | 0 | 15 | 0.0/15.0 |
| D | 16 | 15 | 15 | 1 | 1 | 0 | 1.0/0.0 |
| B10 | 16 | 16 | 16 | 0 | 0 | 0 | 0.0/0.0 |
| B40 | 16 | 16 | 16 | 0 | 0 | 0 | 0.0/0.0 |
| B80 | 16 | 13 | 15 | 1 | 0 | 1 | 0.0/3.0 |
| Lps40 | 16 | 0 | 0 | 16 | 0 | 15 | 0.0/15.0 |
| E40 | 16 | 2 | 2 | 14 | 0 | 13 | 0.0/13.0 |

Số câu mà MỌI cấu hình B cho cùng một đáp án mềm: 15/16

