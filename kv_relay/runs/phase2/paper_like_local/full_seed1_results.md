# Kết quả LatentMAS — Qwen/Qwen3-0.6B

Đã hoàn thành 5/6 job, n = 30 câu mỗi job. Bảng chỉ tính điểm từ predictions của job có DONE.

| case | seed | correct/n | seconds | wall_seconds | final_output_tokens | total_output_tokens | total_latent_steps | immediate_think_close | plan_feedback | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 1 | 20/30 | 1752.4 | 1772.6 | 32415 | 32415 | 0 | 0 | 0 | done |
| text_mas | 1 | - | - | - | - | - | - | - | - | failed (5/30 saved) |
| latent_m0 | 1 | 20/30 | 1311.0 | 1331.6 | 23993 | 23993 | 0 | 0 | 0 | done |
| prompt_kv | 1 | 1/30 | 253.8 | 271.4 | 4133 | 4133 | 0 | 30 | 30 | done |
| latent_m10 | 1 | 20/30 | 1471.5 | 1494.5 | 22423 | 22423 | 900 | 0 | 28 | done |
| latent_m40 | 1 | 16/30 | 1478.5 | 1514.5 | 22210 | 22210 | 3600 | 0 | 27 | done |

## Đối chiếu theo cặp trên cùng câu hỏi

| reference | candidate | seed | improved | worsened | paired_n |
| --- | --- | --- | --- | --- | --- |
| latent_m0 | prompt_kv | 1 | 0 | 19 | 30 |
| prompt_kv | latent_m10 | 1 | 19 | 0 | 30 |
| prompt_kv | latent_m40 | 1 | 15 | 0 | 30 |
| latent_m0 | latent_m10 | 1 | 4 | 4 | 30 |
| latent_m0 | latent_m40 | 1 | 2 | 6 | 30 |
| latent_m10 | latent_m40 | 1 | 2 | 6 | 30 |

Số token được repo đếm lại từ văn bản sinh. Thời gian phụ thuộc phần cứng và tùy chọn quản lý bộ nhớ của mỗi job. Các kết quả dùng để quan sát thực nghiệm theo từng seed.
