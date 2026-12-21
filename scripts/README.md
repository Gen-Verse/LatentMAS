# scripts/: chạy lại thí nghiệm trên model lớn

Một lệnh (`scripts/run_suite.py`) dựng và chạy các nhóm thí nghiệm cho bất kỳ model Qwen3 nào. Mã thí nghiệm nằm ở `kv_relay/`; kết quả luôn ghi riêng vào `results/` (không lẫn với `kv_relay/runs/`, là kết quả 4B đã dùng trong báo cáo).

## 1. Cài môi trường
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.5.1 && pip install -r requirements.txt -r kv_relay/requirements-study.txt
export PYTHONUTF8=1 HF_HOME=/duong/dan/hf_cache           # máy offline: tải sẵn model vào HF_HOME
huggingface-cli download Qwen/Qwen3-8B Qwen/Qwen3-4B       # model cần chạy và model giám khảo (mặc định 4B)
```
Dữ liệu 512 câu (`kv_relay/data/{squad,hotpot,eq_linear,eq_compose,reg_lookup}_n512.jsonl`) đã nằm trong repo nên máy chủ offline vẫn chạy được. Dựng lại hoặc đổi cỡ: `python kv_relay/prep_asym_data.py --n N --which squad,hotpot --suffix _nN` (SQuAD/HotpotQA cần mạng hoặc cache HF datasets một lần; hạt giống 7, N câu đầu luôn trùng với bộ nhỏ hơn).

## 2. Job mặc định (`--suite asym`)
Ba benchmark, mỗi benchmark 512 câu, cùng bộ cấu hình `core` (latent trước, rồi đối chứng, rồi tham chiếu):

| Lệnh | Benchmark | Cấu hình `core` (theo thứ tự ưu tiên) |
|---|---|---|
| `asym_public/squad_n512` | SQuAD, 512 câu | B0, B10, B40 (latent) → Lps40, E40, Kdb0 (đối chứng) → C, D, A (tham chiếu) |
| `asym_public/hotpot_n512` | HotpotQA, 512 câu | như trên |
| `asym_synth/synthetic` | synthetic: eq_linear, eq_compose, reg_lookup, 512 câu mỗi bộ | B0, B10, B40, B80, Lps40, E40, Kdb0, C, D, A |

B0 = chỉ KV prompt; B10/B40/B80 = thêm 10/40/80 bước latent; Lps40 = chỉ latent; E40 = KV của câu khác; Kdb0 = chỉ token database; C = chỉ câu hỏi; D = text relay; A = thấy database.
Cấu hình dư đã bỏ khỏi `core` vì ở 4B: B0 = B2 = B5 = B10 = B20 (đáp án giống 94 đến 99/100 câu), Kdb10 = Kdb0, Kqi0 gần bằng C. `--profile full` thêm lại B2, B5, B20, B80 (cho SQuAD/HotpotQA), Kdb10, Kqi0, Kdb40.
Các nhóm khác không nằm trong job mặc định, chạy bằng `--suite all` hoặc từng tên: `gsm8k` (quét m, cắt slot), `h6_paperlike` (7 case × 3 seed, đóng thinking sớm), `asym_thinking` (thinking, chậm nhất).

## 3. Chạy
```bash
python scripts/run_suite.py --model Qwen/Qwen3-8B --list                              # in các lệnh
python scripts/run_suite.py --model Qwen/Qwen3-8B --suite asym_public --smoke --run   # 2 câu/lệnh, ghi vào results/_smoke/
scripts/run_all.sh Qwen/Qwen3-8B none 8b_core                                         # trọn gói: smoke → chạy → giám khảo → REPORT.md + zip
MODEL=Qwen/Qwen3-8B SHARDS=8 sbatch --array=0-23 scripts/slurm_array.sbatch          # SLURM: 3 lệnh × 8 phần = 24 tác vụ, chung run-id slurm-<jobid>
scripts/finish_run.sh results/Qwen--Qwen3-8B_bf16/slurm-<jobid>                       # sau khi mảng xong: gộp → giám khảo → REPORT.md + zip
```
Tuỳ chọn: `--quant 4bit`, `--hf-home`, `--size` (mặc định 512), `--synth-size` (mặc định 512), `--shards K` (chia mỗi lệnh thành K phần chạy song song; mọi tác vụ của một mảng phải dùng cùng `SIZE`, `SHARDS`, `PROFILE`), `--settings` (tự chọn), `--continue-on-error`. Chạy lại cùng `--run-id` thì tiếp tục, lệnh đã có `DONE` bị bỏ qua.

## 4. Đánh giá, báo cáo, đóng gói
1. `analyse_run.py <run>`: gộp các phần → `SUMMARY_*.md` (EM, khớp mềm, mức giống đáp án so với B0).
2. `judge_run.py <run>`: **giám khảo LLM, mặc định Qwen3-4B** (`--judge-model` để đổi, `--quant 4bit` cho GPU nhỏ). Câu có EM = 1 được giữ nguyên, **không gọi giám khảo**; chỉ câu EM = 0 mới được chấm. Giám khảo chỉ thấy câu hỏi, đáp án chuẩn và đáp án của model (không thấy database hay tên cấu hình). Ghi `judged.jsonl` (có `judge_raw`) và `SUMMARY_JUDGE_*.md`; chạy lại thì tiếp tục từ chỗ cũ, `--limit 20` để thử.
3. `make_report.py <run>`: viết `REPORT.md` (mỗi benchmark một bảng: EM, độ chính xác EM + giám khảo, số câu giám khảo thêm, so với B0 sửa đúng / làm sai) và **nén toàn bộ run thành `results/<model>_<run-id>.zip`** để gửi đi.

Giám khảo 4B tuy có kiểm tra thử (24 bản ghi rồi 160 bản ghi SQuAD) nhưng vẫn hơi rộng tay: với `C` (chỉ câu hỏi, không có database) nó chấp nhận khoảng 18% câu EM sai, trong đó có cả vài câu sai thật (ví dụ "eukaryotes" cho đáp án "fungi"). Prompt đã thêm luật chặt và ví dụ; vẫn nên đọc ngẫu nhiên `judge_raw`, và coi các cấu hình `C`, `Lps40`, `E40` làm mức nền khi so sánh.

## 5. Kết quả lưu thế nào
```
results/
  INDEX.md                                  danh sách mọi lần chạy (model, run, số lệnh xong/tổng, commit)
  <model>_<run-id>.zip                      bản nén để gửi đi (do make_report.py tạo)
  _smoke/                                   chạy thử (đã ignore)
  Qwen--Qwen3-8B_bf16/<run-id>/
      manifest.json                         model, quant, commit git, dòng lệnh, trạng thái từng lệnh
      REPORT.md, SUMMARY_*.md               báo cáo và bảng gộp
      asym_public/squad_n512/               records.jsonl, analysis.md, judged.jsonl, meta.json, DONE (+ squad_n512.log)
```
Mỗi lần chạy có `run-id` riêng nên không ghi đè nhau.

## 6. Ước lượng tài nguyên (chưa đo ở model lớn)
- bf16 khoảng 2 GB VRAM mỗi 1B tham số cộng KV cache: 8B ~ 20 GB, 14B ~ 36 GB.
- Trên GTX 1650 với 4B nf4: asym khoảng 45 s/câu cho 8 setting, thinking khoảng 5 phút/câu cho 4 setting. 512 câu × 9 setting cho mỗi bộ là nhiều giờ trên GPU nhỏ; dùng `--shards`.
- `run_asym.py` luôn batch size 1.

## 7. Lưu ý khi diễn giải
- Mọi số chỉ để quan sát: ít seed, nhóm nhỏ; không có khoảng tin cậy.
- Prompt chỉnh cho 4B (`--terse 1`, `max_new_tokens 160`); model lớn có thể trả lời dài hơn, hãy xem `out:` trong log trước khi so EM.
- Lỗi thinking của H6 mới thấy ở 0,6B; nhóm `h6_paperlike` ở model lớn là phép kiểm tra đó.
- SQuAD dev khoảng 10 nghìn câu, HotpotQA dev khoảng 7,4 nghìn; vượt quá cần sửa `kv_relay/prep_asym_data.py`.
