# scripts/: chạy lại thí nghiệm trên model lớn

Một lệnh (`scripts/run_suite.py`) dựng và chạy các nhóm thí nghiệm cho bất kỳ model Qwen3 nào. Mã thí nghiệm nằm ở `kv_relay/`; kết quả luôn ghi riêng vào `results/` (không lẫn với `kv_relay/runs/`, là kết quả 4B đã dùng trong báo cáo).

## 1. Cài môi trường
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.5.1 && pip install -r requirements.txt -r kv_relay/requirements-study.txt
export PYTHONUTF8=1 HF_HOME=/duong/dan/hf_cache           # máy offline: tải sẵn model vào HF_HOME
huggingface-cli download Qwen/Qwen3-8B                     # hoặc Qwen/Qwen3-14B (cả model giám khảo)
```
Dữ liệu `kv_relay/data/squad_n512.jsonl`, `hotpot_n512.jsonl` được dựng tự động ở lần chạy đầu (cần mạng hoặc cache HF datasets một lần; hạt giống 7, N câu đầu luôn trùng với bộ nhỏ hơn, đã kiểm tra n=100 và n=300).

## 2. Các job, theo thứ tự ưu tiên (latent trước)
`--profile core` (mặc định) chỉ giữ những cấu hình đã cho thông tin ở bản 4B; `--profile full` thêm các cấu hình dư để đầy đủ.

| Thứ tự | Nhóm (`--suite`) | Lệnh | Cấu hình `core` | Thêm ở `full` | Câu hỏi |
|---:|---|---:|---|---|---|
| 1 | `asym_public` | 2 (SQuAD, HotpotQA, n=512) | B0, B10, B40 (latent) → Lps40, E40, Kdb0 (đối chứng) → C, D, A (tham chiếu) | B2, B5, B20, B80, Kdb10, Kqi0 | Prompt KV có mang database không; latent thêm gì |
| 2 | `asym_synth` | 1 (3 bộ, n=16) | B0, B10, B40, B80, Lps40, E40, Kdb0, C, D, A | Kdb40, Kqi0 | Cùng câu hỏi trên dữ liệu tổng hợp |
| 3 | `gsm8k` | 2 (n=30) | quét m, cắt slot, KL | | Thêm latent có giúp suy luận không |
| 4 | `h6_paperlike` | 7 × 3 seed = 21 | prompt_kv, sender_omit, latent_m10, latent_m40, baseline, text_mas, sender_closed (seed 1 của mọi case chạy trước) | latent_m0 | Judger đóng thinking sớm do thẻ sender |
| 5 | `asym_thinking` | 2 (n=30, 1536 token) | B0, B10, C, D | Kdb0 | Chế độ thinking có đổi kết quả không (chậm nhất nên để cuối) |

Cấu hình dư đã bỏ khỏi `core` vì ở 4B: B0 = B2 = B5 = B10 = B20 (đáp án giống 94–99/100 câu); Kdb10 = Kdb0; Kqi0 ≈ C (đã biết prompt không có database thì mất thông tin). Giữ B80 chỉ ở synthetic (chỗ duy nhất latent dài làm hại).

## 3. Cách chạy
```bash
python scripts/run_suite.py --model Qwen/Qwen3-8B --list                              # in 28 lệnh theo thứ tự
python scripts/run_suite.py --model Qwen/Qwen3-8B --suite asym_public --smoke --run   # 2 câu/lệnh, vài phút, ghi vào results/_smoke/
python scripts/run_suite.py --model Qwen/Qwen3-8B --run --run-id 8b_core              # chạy hết, tiếp tục được bằng cùng run-id
scripts/run_all.sh Qwen/Qwen3-14B none 14b_core                                       # smoke, chạy hết, rồi giám khảo
MODEL=Qwen/Qwen3-8B sbatch --array=0-27 scripts/slurm_array.sbatch                    # SLURM: mỗi tác vụ một lệnh, chung run-id slurm-<jobid>
```
Tuỳ chọn: `--quant 4bit`, `--hf-home`, `--seeds`, `--size N` (mặc định 512), `--shards K` (chia mỗi lệnh asym thành K phần chạy song song), `--settings` (tự chọn), `--think-n`, `--gsm-n`, `--continue-on-error`.

Ví dụ 512 câu chia 8 phần cho SLURM: `MODEL=Qwen/Qwen3-8B SUITE=asym_public SHARDS=8 sbatch --array=0-15 scripts/slurm_array.sbatch` (2 bộ × 8 phần = 16 tác vụ; mọi tác vụ của một mảng phải dùng cùng `SIZE`, `SHARDS`, `PROFILE`).

## 4. Kết quả lưu thế nào
```
results/
  INDEX.md                                  danh sách mọi lần chạy (model, run, số lệnh xong/tổng, commit)
  _smoke/...                                chạy thử (đã ignore)
  Qwen--Qwen3-8B_bf16/                      một thư mục cho mỗi model + độ chính xác
    8b_core/                                một thư mục cho mỗi lần chạy (--run-id, mặc định là thời điểm bắt đầu)
      manifest.json                         model, quant, commit git, dòng lệnh, trạng thái từng lệnh
      asym_public/squad_n512/               records.jsonl, analysis.md, meta.json, judged.jsonl, DONE
      asym_public/squad_n512.log            log của lệnh
      SUMMARY_*.md, SUMMARY_JUDGE_*.md      bảng gộp các phần, bảng giám khảo
```
Mỗi lần chạy có `run-id` riêng nên không ghi đè nhau; chạy lại cùng `--run-id` thì tiếp tục (lệnh có `DONE` bị bỏ qua).

## 5. Đọc kết quả
1. Gộp các phần (sau khi chạy `--shards`): `python scripts/analyse_run.py results/<model>/<run-id>` → `SUMMARY_<nhóm>_<bộ>.md` (EM, khớp mềm, mức giống đáp án so với B0).
2. **Giám khảo LLM** (khớp mềm sai nhiều ở câu trả lời dài, ví dụ SQuAD EM 71 so với khớp mềm 91):
   `python scripts/judge_run.py results/<model>/<run-id> --judge-model Qwen/Qwen3-14B`
   Chỉ chấm các câu EM chưa đúng; giám khảo chỉ thấy câu hỏi, đáp án chuẩn và đáp án của model (không thấy database hay tên setting). Ghi `judged.jsonl` (có `judge_raw`) và `SUMMARY_JUDGE_*.md` (EM, EM hoặc giám khảo). Dùng `--limit 20` để kiểm tra nhanh, chạy lại thì tiếp tục từ chỗ cũ.
   Thử với Qwen3-4B nf4 trên 17 câu: phán quyết phần lớn hợp lý, nhưng có khoảng 3 trong 17 câu rộng tay (ví dụ chấp nhận câu trả lời lan man không chứa từ khoá). Hãy dùng giám khảo mạnh hơn model được chấm và đọc ngẫu nhiên `judge_raw`.
3. H6: `preds.jsonl` nằm trong `h6_paperlike/<case>_seed<k>/...`; đếm số câu Judger bắt đầu bằng `</think>` và số câu đúng như trong `reports/`.
4. So với 4B nf4: `kv_relay/runs/phase2/` và `reports/KV_RELAY_BAO_CAO_TONG_HOP_VI.docx`.

## 6. Ước lượng tài nguyên (chưa đo ở model lớn)
- bf16 khoảng 2 GB VRAM mỗi 1B tham số cộng KV cache: 8B ~ 20 GB, 14B ~ 36 GB.
- Trên GTX 1650 với 4B nf4: asym khoảng 45 s/câu cho 8 setting, thinking khoảng 5 phút/câu cho 4 setting. 512 câu × 9 setting cho mỗi bộ là nhiều giờ trên GPU nhỏ; dùng `--shards`.
- `run_asym.py` luôn batch size 1.

## 7. Lưu ý khi diễn giải
- Mọi số chỉ để quan sát: ít seed, nhóm nhỏ; không có khoảng tin cậy.
- Prompt chỉnh cho 4B (`--terse 1`, `max_new_tokens 160`); model lớn có thể trả lời dài hơn, hãy xem `out:` trong log trước khi so EM.
- Lỗi thinking của H6 mới thấy ở 0,6B; nhóm `h6_paperlike` ở model lớn là phép kiểm tra đó.
- SQuAD dev khoảng 10 nghìn câu, HotpotQA dev khoảng 7,4 nghìn; vượt quá cần sửa `kv_relay/prep_asym_data.py`.
