# scripts/: chạy lại thí nghiệm trên model lớn

Một lệnh duy nhất (`scripts/run_suite.py`) dựng và chạy mọi nhóm thí nghiệm của nghiên cứu, cho bất kỳ model Qwen3 nào.
Mã thí nghiệm nằm ở `kv_relay/`, kết quả luôn ghi riêng vào `results/` (không lẫn với `kv_relay/runs/` là kết quả 4B đã công bố trong báo cáo).

## 1. Cài môi trường
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.5.1 && pip install -r requirements.txt -r kv_relay/requirements-study.txt
export PYTHONUTF8=1 HF_HOME=/duong/dan/hf_cache           # máy offline: tải sẵn model vào HF_HOME
huggingface-cli download Qwen/Qwen3-8B                     # hoặc Qwen/Qwen3-14B
```
Dữ liệu (`kv_relay/data/*.jsonl`) đã nằm trong repo; không cần tải. Nếu muốn dựng lại: `python kv_relay/prep_asym_data.py --n 100 --which squad,hotpot --suffix _n100`.

## 2. Kết quả được lưu thế nào
```
results/
  INDEX.md                                  danh sách mọi lần chạy (model, run, số lệnh xong/tổng, commit)
  _smoke/...                                kết quả chạy thử --smoke (có thể xoá)
  Qwen--Qwen3-8B_bf16/                      một thư mục cho mỗi model + độ chính xác
    20261222-0930/                          một thư mục cho mỗi lần chạy (`--run-id`, mặc định là thời điểm bắt đầu)
      manifest.json                         model, quant, commit git, dòng lệnh, trạng thái từng lệnh (pending/running/done/failed)
      asym_public/squad_n100/               records.jsonl, analysis.md, meta.json, DONE
      asym_public/squad_n100.log            log của lệnh
      asym_thinking/ ... asym_synth/ ... gsm8k/ ... h6_paperlike/ ...
```
- Hai lần chạy khác nhau (model khác, hoặc cùng model nhưng chạy lại) không bao giờ ghi đè nhau: mỗi lần là một `run-id` riêng.
- Muốn tiếp tục một lần chạy bị ngắt, chạy lại đúng lệnh cũ với cùng `--run-id`; lệnh nào đã có `DONE` sẽ bị bỏ qua.
- Muốn so sánh hai lần chạy, mở `analysis.md` cùng tên lệnh trong hai thư mục, hoặc gộp bằng `followup_analysis.py`.

## 3. Các nhóm (`--suite`)
| Nhóm | Số lệnh | Nội dung | Câu hỏi nghiên cứu |
|---|---:|---|---|
| `asym_public` | 2 | SQuAD, HotpotQA n=100; A, C, D, B0..B80, E40, Lps40, Kdb0/10, Kqi0 | Prompt KV có mang database không; latent có thêm gì |
| `asym_synth` | 1 | eq_linear, eq_compose, reg_lookup n=16 | Cùng câu hỏi trên dữ liệu tổng hợp |
| `asym_thinking` | 2 | SQuAD, HotpotQA n=30, thinking, 1536 token | Chế độ thinking có đổi kết quả |
| `gsm8k` | 2 | quét m, cắt slot, KL trên GSM8K n=30 | Thêm latent có giúp suy luận |
| `h6_paperlike` | 8 x số seed | baseline, text_mas, m0, prompt_kv, m10, m40, sender omit/closed (pipeline gốc, thinking) | Judger đóng thinking sớm do thẻ sender |

## 4. Cách chạy
```bash
python scripts/run_suite.py --model Qwen/Qwen3-8B --list                              # chỉ in lệnh
python scripts/run_suite.py --model Qwen/Qwen3-8B --suite asym_public --smoke --run   # 2 câu/lệnh, vài phút, kiểm tra cả chuỗi
python scripts/run_suite.py --model Qwen/Qwen3-8B --suite all --run                   # chạy hết
scripts/run_all.sh Qwen/Qwen3-14B                                                 # smoke rồi chạy hết
MODEL=Qwen/Qwen3-14B sbatch --array=0-4 scripts/slurm_array.sbatch   # SLURM (gửi từ gốc repo), mỗi tác vụ một lệnh; cả mảng dùng chung run-id slurm-<jobid>
```
Tuỳ chọn: `--quant 4bit` (GPU nhỏ), `--hf-home`, `--seeds 1 2 3` (h6, mặc định 3 seed), `--continue-on-error`.

## 5. Đọc kết quả
- Với nhóm `asym_*`, mỗi lệnh tự tạo `analysis.md` cạnh `records.jsonl` (EM, khớp mềm, mức giống đáp án so với B0).
- Gộp nhiều file: `python kv_relay/followup_analysis.py nhan out.md a.jsonl b.jsonl --ref B0 --order C,Lps40,B0,B10,Kdb0`.
- H6: `preds.jsonl` của từng điều kiện nằm trong `<run-id>/h6_paperlike/<case>_seed<k>/...`; đếm số câu Judger bắt đầu bằng `</think>` và số câu đúng như trong `reports/`.
- So với kết quả 4B nf4 đã có: `kv_relay/runs/phase2/` (tóm tắt) và `reports/KV_RELAY_BAO_CAO_TONG_HOP_VI.docx`.

## 6. Ước lượng tài nguyên (tham khảo, chưa đo ở model lớn)
- bf16 cần khoảng 2 GB VRAM mỗi 1B tham số, cộng KV cache: 8B ~ 20 GB, 14B ~ 36 GB.
- Trên GTX 1650 với 4B nf4: asym n=100 khoảng 45 s/câu cho 8 setting, thinking khoảng 5 phút/câu cho 4 setting. GPU server sẽ nhanh hơn nhiều.
- `A` và `Lps` dùng `answer_pos` và chạy batch 1; `run_asym.py` luôn batch size 1.

## 7. Lưu ý khi diễn giải
- Mọi số chỉ để quan sát: n nhỏ, ít seed, khớp mềm chưa phải LLM-judge.
- Prompt đã tinh chỉnh cho 4B (`--terse 1`, `max_new_tokens 160`); model lớn có thể trả lời dài hơn, hãy xem `out:` trong log trước khi so sánh EM.
- Lỗi thinking của H6 mới thấy ở 0,6B; nhóm `h6_paperlike` ở model lớn chính là phép kiểm tra đó.

## 8. Chạy trên lượng dữ liệu lớn (server)
```bash
# 1000 câu mỗi bộ SQuAD, HotpotQA; profile core = 10 setting thay vì 15; chia 8 phần để chạy song song
python scripts/run_suite.py --model Qwen/Qwen3-8B --suite asym_public --size 1000 --profile core --shards 8 --list   # xem 16 lệnh
MODEL=Qwen/Qwen3-8B SUITE=asym_public SIZE=1000 SHARDS=8 PROFILE=core sbatch --array=0-15 scripts/slurm_array.sbatch
python scripts/analyse_run.py results/Qwen--Qwen3-8B_bf16/slurm-<jobid>                                        # gộp các phần thành SUMMARY_*.md
```
- `--size N`: số câu mỗi bộ. File `kv_relay/data/squad_n<N>.jsonl` và `hotpot_n<N>.jsonl` được dựng tự động nếu chưa có (cần mạng hoặc cache HF datasets một lần; hạt giống cố định 7, N câu đầu luôn trùng với bộ nhỏ hơn: đã kiểm tra n=100 và n=300).
- `--shards K`: mỗi lệnh `asym` chia thành K phần độc lập (`--offset`, `--n`), mỗi phần một tác vụ GPU; dùng cùng `--run-id` để các phần nằm chung một run.
- `--profile core`: chỉ các setting mang kết luận (A, C, D, B0, B10, B40, E40, Lps40, Kdb0, Kqi0); `--settings` tự chọn tuỳ ý.
- `--think-n`, `--gsm-n`, `--synth-size`: số câu cho nhóm thinking, GSM8K/h6 và synthetic.
- Thời gian ước lượng thô: 4B nf4 trên GTX 1650 mất khoảng 45 s/câu cho 8 setting non-thinking; GPU server nhanh hơn nhưng chưa đo. Thử `--smoke` và một phần nhỏ trước khi gửi cả mảng.
- Hai lưu ý: SQuAD dev có khoảng 10 nghìn câu, HotpotQA dev khoảng 7,4 nghìn; vượt quá cần sửa `prep_asym_data.py`. Với n lớn nên dùng giám khảo LLM thay cho khớp mềm (chưa có sẵn).
