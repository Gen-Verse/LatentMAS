Qwen3-0.6B, GSM8K test, n = 30 câu giống nhau, non-thinking, greedy, tối đa 384 token.

| Điều kiện P1 | BF16 đúng | NF4 đúng | BF16 kết thúc | NF4 kết thúc |
|---|---:|---:|---:|---:|
| solo | 14/30 | 12/30 | 27/30 | 25/30 |
| m0 | 15/30 | 12/30 | 28/30 | 29/30 |
| full | 12/30 | 7/30 | 29/30 | 30/30 |
| cutZ | 15/30 | 11/30 | 29/30 | 30/30 |
| cutZP | 13/30 | 6/30 | 30/30 | 30/30 |
| keepZP8 | 8/30 | 5/30 | 29/30 | 30/30 |

| Cặp P1, chỉ trái đúng : chỉ phải đúng | BF16 | NF4 |
|---|---:|---:|
| full : m0 | 2 : 5 | 2 : 7 |
| full : cutZ | 2 : 5 | 0 : 4 |
| full : solo | 2 : 4 | 1 : 6 |
| m0 : solo | 4 : 3 | 3 : 3 |

| m | BF16 đúng | NF4 đúng | BF16 chỉ m đúng : chỉ m0 đúng | NF4 chỉ m đúng : chỉ m0 đúng |
|---:|---:|---:|---:|---:|
| 0 | 15/30 | 12/30 | 0 : 0 | 0 : 0 |
| 10 | 14/30 | 10/30 | 3 : 4 | 4 : 6 |
| 20 | 13/30 | 7/30 | 2 : 4 | 1 : 6 |
| 40 | 12/30 | 7/30 | 2 : 5 | 2 : 7 |
| 80 | 9/30 | 8/30 | 3 : 9 | 2 : 6 |

- BF16: full trừ m0 = -3 câu đúng. P1 và lượt quét m = 40 khớp dự đoán ở 30/30 câu. Có KL cho 28/30 câu.

- NF4: full trừ m0 = -5 câu đúng. P1 và lượt quét m = 40 khớp dự đoán ở 30/30 câu. Có KL cho 30/30 câu.

**Diễn giải.** Mức giảm ở m = 40 lặp lại với cả hai dạng trọng số trên 0.6B. NF4 không phải điều kiện cần để thấy mức giảm trong thiết lập này.

Các số dùng để quan sát log. Phạm vi là checkpoint 0.6B và thiết lập probe trên đây. Cần dữ liệu riêng để đánh giá thinking, ngân sách token dài hơn và Qwen3-4B BF16.
