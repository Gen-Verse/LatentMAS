# kv_relay: nghiên cứu KV relay trong LatentMAS

Thư mục này nằm trong bản fork của LatentMAS và dùng mã của repo ở thư mục cha (đã vá, xem `git log`).
Báo cáo nằm ở `../reports/`, kết quả tóm tắt ở `runs/` (chỉ summary, config, bảng phân tích; không kèm `records.jsonl` thô).

## Đọc theo thứ tự
1. `../reports/KV_RELAY_BAO_CAO_TONG_HOP_VI.docx`: báo cáo tổng hợp, đối chiếu với paper.
2. `../reports/KV_RELAY_REPORT_VI_v2.docx` và `KV_RELAY_EXPERIMENT_REPORT_VI.md`: báo cáo chính.
3. `../reports/KV_RELAY_REPORT_VI_FOLLOWUP.docx`: kết quả bổ sung (n=100, H6, semantic match).

## Mã chính
| File | Vai trò |
|---|---|
| `run_asym.py` | Benchmark bất đối xứng; cấu hình A, C, D, B<m>, E<m>, Lps<m>, Kdb<m>, Kqi<m> |
| `prep_asym_data.py` | Dựng dữ liệu synthetic, SQuAD, HotpotQA vào `data/` (cần mạng một lần) |
| `run_public_asym.py`, `run_asym_controls.py` | Chạy theo giai đoạn các bộ SQuAD, HotpotQA |
| `run_paperlike.py` | Ma trận thí nghiệm gần thiết lập paper (baseline, text_mas, latent m, prompt_kv, sender omit/closed) |
| `kv_attn_probe.py`, `kv_phase2*.py`, `attn_followup.py` | Attention, cắt slot, KL (H0 đến H5) |
| `probe_*.py` | X1: align so với decode + embed |
| `followup_analysis.py` | Thống kê khớp mềm và mức giống đáp án giữa các cấu hình |
| `make_*docx.py` | Dựng báo cáo Word |

## Chạy
```bash
export PYTHONUTF8=1 HF_HOME=/duong/dan/hf_cache   # cần Qwen/Qwen3-0.6B hoặc 4B
python prep_asym_data.py --n 100 --which squad,hotpot --suffix _n100
python run_asym.py --model Qwen/Qwen3-4B --quant 4bit --datasets squad_n100 --n 100 \
  --settings B0,B10,Kdb0,C --terse 1 --max_new_tokens 160 --out runs/mine
python followup_analysis.py nhan out.md runs/mine/records.jsonl --group-by all --ref B0
```
Các file `*.sh` và `*.ps1` là script đã dùng trên máy tác giả (GTX 1650 4 GB) và chứa đường dẫn cục bộ; chỉ để tham khảo.

## Lưu ý
Mọi số liệu để quan sát log: n=30 đến 100, một seed, Qwen3-0.6B bf16 và Qwen3-4B nf4, khớp mềm chưa phải giám khảo LLM.

## Chạy trên model lớn
Xem `../scripts/README.md` (một lệnh dựng sẵn mọi nhóm thí nghiệm, kết quả lưu ở `../results/<model>/<run-id>/`).
