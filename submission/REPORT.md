# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: VinMart (Thành viên: Cao Thanh Tùng - 2A202603982) · Máy: Google Colab · Tesla T4 (15.360 MiB VRAM), Intel(R) Xeon(R) CPU @ 2.00 GHz, 13 GB RAM, Linux 6.6.159+ · Engine + phiên bản: `llama.cpp b13070` (`1.1.1-dev`, commit `b40e0def7`, bản CUDA 12.8)
Model: Qwen3-1.7B (`Q4_K_M`, `Q8_0`, `BF16`; nhỏ hơn model đề `Qwen3-8B`) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070`) với **`Qwen3-1.7B-Q4_K_M`**, `-np 1`, prompt đặt khối system + 18 tools cố định ở đầu (bố cục **A**). Dưới SLO **TTFT p95 ≤ 2 s · ITL ≤ 100 ms**, knee của `-np 1` đạt **`2.987`** req/s (`p95 TTFT 1.11 s`, goodput max `2.47` req/s, ITL p50 `10.1` ms), cao hơn `-np 4` (`1.494` req/s) và `-np 8` (`2.241` req/s). `Qwen3-1.7B-Q4_K_M` **qua gate** (mean KLD `0.0182 ≤ 0.05`, top-1 `90.44% ≥ 90%`, VN `21/30 = 70.0%`, không tụt điểm so với BF16), decode `118.2 ± 1.2` t/s (nhanh hơn `Q8_0` 24,9 % và nhẹ hơn ~40 %). Nếu ưu tiên biên độ chính xác cao hơn, `Qwen3-1.7B-Q8_0` cũng qua gate (`22/30 = 73.3%`, top-1 `96.86%`, decode `94.7 ± 0.8` t/s).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.987 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA): `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element` (với `f16 = 2` B, `q8_0 = 34/32` B, `q4_0 = 18/32` B; hàm chủ động từ chối model hybrid, MLA hoặc sliding-window để tránh trả sai số). Kết quả tính trên 5 config trong `data/configs/`:
- `Qwen3-0.6B` và `Qwen3-1.7B` (28 layers × 8 kv_heads × 128 head_dim): **114.688 B/token** (`112 KiB/token`, `448.0 MiB` ở `-c 4096`, `3.584.0 MiB` ở `32k`).
- `Qwen3-4B` và `Qwen3-8B` (36 × 8 × 128): **147.456 B/token** (`144 KiB/token`, `576.0 MiB` ở `-c 4096`, `4.608.0 MiB` ở `32k`).
- `Qwen3-14B` (40 × 8 × 128): **163.840 B/token** (`160 KiB/token`, `640.0 MiB` ở `-c 4096`, `5.120.0 MiB` ở `32k`).

Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, `-v`):
- `f16`: tính **448.00 MiB** · server báo **448.00 MiB** (lệch **0.00 %**)
- `q8_0` (`-fa on`): tính **238.00 MiB** · server báo **238.00 MiB** (lệch **0.00 %**)
- `q4_0` (`-fa on`): tính **126.00 MiB** · server báo **126.00 MiB** (lệch **0.00 %**)

Lệch 0 % vì Qwen3 dùng full attention GQA đồng nhất trên cả 28 layer, không có lớp tuyến tính hay sliding window.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: bố cục B (đặt giờ ở đầu) sẽ chậm hơn A khoảng 15–30 lần do mất prefix cache, và `--cache-reuse 256` sẽ cứu được B.

Kết quả đo 20 lượt trên `Qwen3-1.7B-Q4_K_M.gguf` (`-np 1`, `-c 8192`):
- **A · reuse 0:** TTFT trung vị **32 ms** (`31.58` ms, mean `31.9` ms) · `cache_n` trung vị **2.990** · `prompt_n` trung vị **42,5**.
- **B · reuse 0:** TTFT trung vị **929 ms** (`929.32` ms, mean `944.3` ms) · `cache_n` trung vị **14** · `prompt_n` trung vị **3.018,5** (chậm hơn A khoảng **29,4 lần**).
- **B · reuse 256:** TTFT trung vị **928 ms** (`928.22` ms, mean `930.6` ms) · `cache_n` trung vị **14** · `prompt_n` trung vị **3.018,5** (**không** cứu được B).

Nửa sau dự đoán sai: vòng `--cache-reuse` trong `llama-server` chỉ tìm và cắt bỏ đoạn đầu thừa trong *cache cũ* (KV shifting), không bỏ qua token thay đổi trong *prompt mới*, nên chỉ một token giờ đổi ở đầu prompt B đã chặn toàn bộ phần khớp phía sau. Khi thử `--trim-demo` (bỏ hẳn đoạn ghi chú ở đầu trong request mới thay vì đổi token): ở `reuse 0`, request mới vẫn phải tính lại (`TTFT 983 ms`, `prompt_n 3.000`, `cache_n 3`); còn ở `reuse 256`, cache được tái sử dụng (`TTFT 179 ms`, `prompt_n 1`, `cache_n 3.002`, lưu ý request đầu tiên của `trim-demo` bị khựng VM Colab mất `74,3 s`).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `2026-12-08T10:26:46`, trước thời điểm đo `10:29:23`): `max_mean_kld ≤ 0.05`, `min_same_top_pct ≥ 90 %`, `max_vi_drop_pts ≤ 5` điểm % so với BF16 — lý do: giữ sai lệch phân phối thấp và không tụt quá 5 điểm % trên 30 task LogiX tiếng Việt.

Đo `llama-bench` (`pp512`, `tg128`, lặp `5` lần), KLD (`8` chunk × `512` token so với `Qwen3-1.7B-BF16.kld`), và 30 task tiếng Việt trên Tesla T4:

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 118.2 ± 1.2 | 4386 ± 73 | 0.0182 | 90.44 | 21 (70.0%) | qua |
| Qwen3-1.7B-Q8_0 | 1.71 | 94.7 ± 0.8 | 4477 ± 103 | 0.0024 | 96.86 | 22 (73.3%) | qua |
| Qwen3-1.7B-BF16 | 3.21 | 56.1 ± 0.4 | 1022 ± 17 | 0.0000 | 100.00 | 21 (70.0%) | qua |

Quant tăng tốc rõ rệt pha **decode** (`56.1 → 94.7 → 118.2 t/s`) vì decode bị nghẽn băng thông bộ nhớ (memory-bound), trọng số nhỏ hơn đọc nhanh hơn. Ngược lại, quant **không** tăng tốc pha **prefill** (compute-bound): `Q4_K_M` (`4386 t/s`) và `Q8_0` (`4477 t/s`) ngang nhau (chênh trong mức sai số). Riêng `BF16` prefill chỉ đạt `1022 t/s` do GPU Tesla T4 (kiến trúc Turing `sm_75`) không có Tensor Core BF16 phần cứng. `Q8_0` hơn `BF16` 1 câu (`22` vs `21/30`) nằm trong nhiễu thống kê của tập 30 câu.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson (`burstiness 1.0`, `seed 22`, `20` request mỗi mức rate, `n_predict 32`, `ignore_eos=True`, shared prefix đã warm-up sẵn vào mọi slot, `-c = 4096 × -np`) trên `Qwen3-1.7B-Q4_K_M.gguf`, SLO ghi trước: **TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms**.

- **`-np 1` (`ctx 4096`):** knee **`2.987`** req/s (`p95 TTFT 1.114 s`, `p50 0.753 s`, goodput max `2.47` req/s, ITL p50 `9.8–10.2` ms). Ở `3.734` req/s, `p95 = 1.934 s` dù vẫn ≤ 2 s nhưng `stable = False` (hàng chờ dài ra) nên không được tính là knee.
- **`-np 2` (`ctx 8192`):** dừng sau điểm đầu tiên (`rate 1.494` req/s, `knee = None`) do từ request thứ 4 server bị khựng bất thường ~18 s (`p95 TTFT 18.714 s > 2.5 × SLO`, dù 3 request đầu vẫn đạt `TTFT 0.029–0.423 s` và `cache_n 2.986–2.990`), là nhiễu hạ tầng VM Colab chứ không phản ánh đúng năng lực `-np 2`.
- **`-np 4` (`ctx 16384`):** knee **`1.494`** req/s (`p95 TTFT 0.594 s`, goodput max `1.45` req/s, ITL p50 `16.5–22.0` ms). Ở `2.241` req/s, `p95` vượt SLO lên `2.492 s`.
- **`-np 8` (`ctx 32768`):** knee **`2.241`** req/s (`p95 TTFT 0.970 s`, ITL p50 `26.3` ms). Ở `2.987` req/s `p95` vọt lên `2.328 s` (trượt SLO) nên dù `3.734` req/s may mắn rơi xuống `1.884 s` (goodput `2.35` req/s) vẫn không tính là knee theo quy tắc quét tăng dần và dừng ở điểm trượt đầu tiên.

Giá của việc thêm slot là **ITL tăng mạnh** (`10.1 ms` ở `-np 1` → `16.5–22.0 ms` ở `-np 4` → `26.3–62.8 ms` ở `-np 8`, ITL p95 lên tới `88.1 ms`), trong khi với prefix đã cache và output ngắn 32 token trên T4, 1 slot xử lý tuần tự nhanh (`~0.4 s`/request) nên thêm slot không tăng được goodput ổn định mà lại làm nghẽn pha decode và phình KV cache (`448 MiB` → `3.584 MiB`).

![Knee](../results/sweep.svg)

## Giới hạn

1. **Model nhỏ hơn đề:** Đo trên `Qwen3-1.7B` thay vì `Qwen3-8B` do không có sẵn file `Qwen3-8B-base.kld` từ GV và T4 15 GB / RAM 13 GB không đủ chạy `Qwen3-8B-BF16`; với `8B` thời gian mỗi request lâu hơn đáng kể nên knee tuyệt đối sẽ thấp hơn nhiều và thứ tự `-np` có thể khác.
2. **Nhiễu hạ tầng cloud dùng chung (Google Colab):** Ghi nhận hai lần khựng đột biến trên VM (`~74,3 s` ở request đầu tiên của `trim-demo`, và `~18 s` kéo dài liên tiếp 17 request ở `-np 2` rate `1.494` khiến `-np 2` chỉ đo được 1 điểm rate thay vì ≥ 4 điểm như các đường còn lại).
3. **Đặc thù phần cứng T4:** Tesla T4 (`sm_75`) không hỗ trợ Tensor Core BF16 nên số `pp512` của `BF16` bị chậm nhân tạo so với `Q8_0`/`Q4_K_M`.
4. **Cỡ mẫu & phạm vi:** Sweep chỉ bắn `20` request/rate (`p95` là giá trị lớn thứ 19, dễ tạo răng cưa như ở `-np 8` mức `2.987` vs `3.734`); tập KLD chỉ gồm `8` chunk × `512` token văn bản synthetic; bài test tiếng Việt chỉ có `30` câu; chưa đo Cửa 2 (needle context dài), `--prefix unique` hay tải dồn (`burstiness < 1`).
