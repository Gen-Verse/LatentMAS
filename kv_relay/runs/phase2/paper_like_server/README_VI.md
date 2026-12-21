# Đối chiếu GSM8K gần cấu hình paper

Cấu hình dự kiến chạy 30 câu đầu của GSM8K test, Qwen3-4B BF16, sequential, thinking bật, sampling 0,6 / 0,95 và tối đa 2048 token sinh. Ba seed `1, 2, 3` dùng để quan sát độ dao động giữa các lần chạy. Chọn máy có đủ VRAM và đã có checkpoint cùng dữ liệu trong cache trước khi chạy.

Chạy từ thư mục `LatentMAS` để xem trước lệnh. Đường dẫn dưới đây giả định bố cục thư mục trên máy chủ giống workspace, và `python` là trình thông dịch đã chọn cho job.

```sh
python launch.py --config ../kv_relay/runs/phase2/paper_like_server/config.json --list --sweep method=baseline,text_mas
python launch.py --config ../kv_relay/runs/phase2/paper_like_server/config.json --list --sweep latent_steps=0,10,40
python launch.py --config ../kv_relay/runs/phase2/paper_like_server/config.json --list --set name=paper_like_gsm8k_4b_bf16_prompt_kv --set latent_steps=0 --set relay_kv_at_m0=true
```

Baseline và TextMAS dùng chế độ thinking mặc định trong chat template Qwen3. `--think` thêm thẻ mở `<think>` trong LatentMAS. Kiểm tra prompt đã render và mức sử dụng VRAM bằng một lần chạy ngắn sau khi chốt máy. Mốc `m=0` dùng hành vi của pipeline repo, tức Judger nhận prompt riêng. Nhóm job thứ ba dùng `--relay_kv_at_m0` để giữ KV prompt, tương ứng với đối chứng `m0` của P1. Nhờ vậy có thể phân biệt đóng góp của prompt KV và latent trong cùng pipeline, cùng prompt Judger và sampling. Ba nhóm gồm tổng cộng 18 job qua ba seed.

Sau khi người dùng chọn máy, đặt `machine.hf_home`, `machine.python` và `machine.output_root` theo thư mục thực tế. Kiểm tra môi trường bằng `--check` trên máy đã chọn. Khi gửi job, dùng đúng sweep bên trên và `--job-index` để mỗi tác vụ chạy một cấu hình. Giữ `config.json`, `meta.json`, `stdout.log`, `summary.json` và `preds.jsonl` của mỗi job. Phạm vi 30 câu dùng để đối chiếu cơ chế, và vẫn cần chạy benchmark đầy đủ để đánh giá khả năng tái lập bảng kết quả paper.

## Chạy trên hai hệ thống bằng cùng runner

`kv_relay/run_paperlike.py` gọi trực tiếp `LatentMAS/launch.py` và đọc cấu hình JSON trong thư mục này. Có sáu điều kiện theo thứ tự `baseline`, `text_mas`, `latent_m0`, `prompt_kv`, `latent_m10`, `latent_m40`. `latent_m0` dùng hành vi của repo, `prompt_kv` bật `relay_kv_at_m0`. Mỗi seed và điều kiện tạo một thư mục kết quả, có tên model và số mẫu để tránh ghi đè smoke test. Job đã tạo `DONE` được launcher kiểm tra cấu hình và bỏ qua khi chạy lại.

Máy cục bộ (PowerShell, từ thư mục gốc workspace):

```powershell
$py = '.\.latentmas_test\venv\Scripts\python.exe'
& $py -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 2 --seeds 1 --list
& $py -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 2 --seeds 1 --run
& $py -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 2 --seeds 1 --results
# Sau khi đo thời gian pilot, chạy mỗi job 30 câu với seed/điều kiện được chọn.
& $py -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 30 --seeds 1 --cases latent_m10 --run
# Khôi phục những job chưa hoàn thành trên GPU ít VRAM.
& $py -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 30 --seeds 1 --cases latent_m40 baseline text_mas --release-cuda-cache --continue-on-error --run
```

Máy chủ (Linux hoặc Windows, dùng Python của môi trường đã chuẩn bị). Ví dụ Bash dưới đây giả định model, dataset và môi trường đã có sẵn:

```bash
python -B -X utf8 kv_relay/run_paperlike.py --profile server --hf-home "$HF_HOME" --samples 30 --list
python -B -X utf8 kv_relay/run_paperlike.py --profile server --hf-home "$HF_HOME" --samples 2 --seeds 1 --cases latent_m10 --check
# Trong một tác vụ SLURM đã được cấp GPU, chạy một job của ma trận 0..17.
python -B -X utf8 kv_relay/run_paperlike.py --profile server --hf-home "$HF_HOME" --samples 30 --run --job-index "$SLURM_ARRAY_TASK_ID"
python -B -X utf8 kv_relay/run_paperlike.py --profile server --samples 30 --results --format markdown
```

Thêm `--report-file <đường-dẫn.md>` để Python ghi trực tiếp bảng UTF-8, tránh phụ thuộc encoding của shell Windows/Linux.

Profile `local` mặc định Qwen3-0.6B, profile `server` mặc định Qwen3-4B. Dùng `--model Qwen/Qwen3-0.6B` trên server nếu cần đối chiếu cùng checkpoint giữa hai hệ thống. Cả hai profile mặc định BF16, offline, cùng dataset, prompt, sampling và seed. Đường dẫn output mặc định tương đối với workspace. Có thể thay output/cache bằng `--out` và `--hf-home`. Runner giữ GPU visibility của scheduler khi chưa có tùy chọn `--cuda-visible-devices`. `--results` đọc các job hoàn thành, kiểm tra số mẫu, số câu đúng và thứ tự câu hỏi/đáp án giống nhau giữa các điều kiện. Bảng kết quả có accuracy, thời gian, token output cuối, số câu bắt đầu output bằng `</think>` và số câu được cải thiện hoặc bị hại theo cặp. Thời gian `seconds` là thời gian inference báo bởi repo; `wall_seconds` gồm tiến trình `run.py`.

4B BF16 cần ma trận realign FP32 và KV cùng trọng số model; nên kiểm tra VRAM trên server trước khi chạy. 0.6B BF16 ở local dùng để đối chiếu với probe cùng checkpoint. GTX 1650 (compute capability 7.5) xử lý BF16 qua đường chạy tương thích; thời gian tuyệt đối phụ thuộc phần cứng, model và môi trường. Chạy đủ benchmark với checkpoint tương ứng vẫn là yêu cầu của giai đoạn reproduce paper.

`--release-cuda-cache` chỉ giải phóng các block allocator CUDA đã hết sử dụng sau mỗi batch, giữ nguyên cấu hình sinh và checkpoint. Ghi nhận cờ này khi so sánh latency. Khi chạy lại job thiếu `DONE`, runner sao lưu lượt trước vào `attempts/`. `--continue-on-error` cho phép các job độc lập còn lại tiếp tục; `--results` phân biệt job lỗi và chờ chạy. `run.py` lưu từng batch vào `preds.jsonl.partial` và đổi tên thành `preds.jsonl` khi hoàn thành; bảng tổng kết chỉ tính điểm khi có `DONE`.

## Ablation thẻ thinking của sender (H6)

Hai điều kiện chọn thêm `prompt_kv_sender_omit` và `prompt_kv_sender_closed`, giữ nguyên m=0, prompt của Judger, model, seed và sampling như `prompt_kv`. Điều kiện omit bỏ thẻ mở `<think>` khỏi prompt của ba sender. Điều kiện closed thêm đoạn thinking rỗng đã đóng. Hai điều kiện này là thí nghiệm bổ sung ngoài sáu điều kiện chính của ma trận server.

```bash
python -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 2 --seeds 1 --cases prompt_kv_sender_omit prompt_kv_sender_closed --run --release-cuda-cache
python -B -X utf8 kv_relay/run_paperlike.py --profile local --samples 2 --seeds 1 --cases prompt_kv prompt_kv_sender_omit prompt_kv_sender_closed --results --format markdown
```
