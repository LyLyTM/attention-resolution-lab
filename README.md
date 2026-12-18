# attention-resolution-lab

Mô phỏng Python thuần cơ chế **resolution của softmax scale** trong bài *Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale* ([arXiv:2612.29209](https://arxiv.org/abs/2612.29209), nộp 17/12/2026).

Với query/key chuẩn hoá không gain, logit attention tách thành `s · cos(q,k)`. Bài báo quét `s` và thấy tối ưu nằm ở `s=16` cho cả head D=64 lẫn D=128 (thay vì `sqrt(D)`), và đọc trạng thái mô hình qua **resolution** = margin logit của key đứng đầu chia `ln N` — ngưỡng một key lấy nửa khối lượng attention trước N đối thủ bằng nhau; tại 24 điểm tối ưu text, resolution đọc 1,00–1,08.

Repo này tách cơ chế đó ra khỏi huấn luyện thật: dạng đóng cho đối thủ bằng nhau, một bài toán truy hồi Monte-Carlo (M key liên quan mang tín hiệu chung + nhiễu value, còn lại là distractor; MSE đầu ra có tối ưu nội tại theo `s` vì pha loãng đấu với trung bình hoá nhiễu), quét tối ưu theo độ dài ngữ cảnh N, chiều head D, kích thước tập liên quan M, nhiễu value, và gain theo kênh.

## Kết quả chính (mô phỏng tổng hợp)

- **Resolution là biến đúng, N tự triệt tiêu:** với đối thủ bằng nhau, `p_top` tại resolution r=1 là ~0,500 ở mọi N=512–32.768; r=0,75 cho 0,174 ở N=512 nhưng chỉ 0,069 ở N=32.768. Giữ `s` cố định khi N tăng là trượt resolution xuống.
- **Tối ưu Monte-Carlo tự ngồi ở resolution ~0,95:** margin cosine δ=0,45, M=4: `s*` đi 11,78 → 13,39 → 16,57 → 19,10 → 22,06 khi N=256 → 512 → 2.048 → 8.192 → 32.768 (tỉ lệ 32K/2K = 1,33, gần `ln 32768/ln 2048 = 1,36` — "một bước sắc hơn ở 32K" của bài báo), trong khi resolution tại tối ưu giữ 0,94–0,98 mọi N. Không ai ép nó ở đó; nó rơi ra từ cân bằng pha loãng/nhiễu.
- **`sqrt(D)` chỉ đúng khi D=256:** margin cố định, N=2.048, `s*=16,80`. Phạt MSE của `sqrt(D)`: D=64 là +221,5%, D=128 là +125,4%, D=256 là +1,0% (vì `sqrt(256)=16`), D=1.024 là +81,2% (quá sắc cũng phạt). So sánh head nhỏ/lớn dưới `sqrt(D)` trộn artefact scale vào năng lực kiến trúc, đúng cảnh báo của bài báo — ở đây artefact đo được trực tiếp.
- **Ngay cả ở chế độ mặt cầu ngẫu nhiên, `s*` gần như không theo D:** khi độ trải cosine đối thủ là `1/sqrt(D)` (key ngẫu nhiên thật), `s*` chỉ đi 12,14 → 13,38 khi D=16 → 512, trong khi `sqrt(D)` đi 4 → 22,6 và phạt 12–72%. D đổi độ sạch của margin, không đổi thang `s` tối ưu bao nhiêu.
- **Nhưng `s=16` không phải hằng số vũ trụ:** nó phụ thuộc nhiễu value và số key liên quan. σ_v=0 thì `s*` chạy ra biên (214,6 — sắc vô hạn là tối ưu khi value sạch); σ_v=0,25/0,5/1/2/4 cho `s*`=22,3/19,5/16,2/12,8/9,8. M=1→64 kéo `s*` 18,3→14,0. Hằng số 16 của bài báo là điểm cân bằng của regime huấn luyện của họ, không phải định luật.
- **Tín hiệu học đỉnh ở resolution 1:** `p(1-p)` đạt max tại r=1, còn 45% ở r=0,75/1,25 và 8,5% ở r=0,5/1,5. Dưới `sqrt(D)` với D=64 (r≈0,47 ở N=2.048, δ=0,45) gradient qua logit key đứng đầu chỉ còn ~7% mức tối đa — một cơ chế khả thi cho phạt loss, ngoài chuyện pha loãng.
- **Gain theo kênh hấp thụ scale nhưng bóp méo margin:** gain đều nhân `c` tương đương chính xác `s→c·s` (assert trong test). Gain lognormal σ=0,6 (RMS 1,43) sau khi chia hết RMS vẫn làm margin còn trung bình 0,838× với độ lệch chuẩn 0,140 giữa các trial; σ=1,0 còn 0,635× ± 0,197. Gain học được gỡ phạt scale bằng cách đổi hình học, không chỉ đổi thang — lý do bài báo khuyên chuẩn hoá không gain.
- **Đảo ngược số liệu bài báo:** `s=16` ở resolution 1,00–1,08 hàm ý margin cosine 0,477–0,515 ở N=2.048 và 0,650–0,702 ở N=32.768. Tại cùng margin, resolution dưới `sqrt(D)` đúng bằng `sqrt(D)/16` lần resolution của `s=16`: D=64 là 0,500×, D=128 là 0,707× — phạt gấp đôi ở D=64 so D=128 trong thang resolution, khớp định tính phạt loss ~1% so ~0,2%.

Số liệu đầy đủ: [docs/benchmark-results.md](docs/benchmark-results.md).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 14 test
python3 benchmarks/bench_attention_resolution.py   # 10 bảng, ~52 giây
```

Không cần thư viện ngoài.

## Giới hạn

- Không huấn luyện transformer, không tái lập số liệu loss của bài báo; margin cosine ở đây là tham số đặt tay, trong mô hình thật nó học được và tự thích nghi với `s`.
- Bài toán truy hồi một tín hiệu chung + nhiễu value là proxy cho cân bằng pha loãng/trung bình hoá; loss ngôn ngữ thật còn nhiều lực khác (đa đầu, nhiều lớp, residual).
- Cosine distractor lấy phân phối Normal cắt [-1,1]; chế độ mặt cầu dùng σ=1/sqrt(D) là xấp xỉ key ngẫu nhiên, không phải key đã học có cấu trúc cụm.

## English summary

Pure-Python simulation of the softmax-scale resolution mechanism from arXiv:2612.29209. With equal competitors, top-key mass at resolution r=1 is ~1/2 for every context length N. In a Monte-Carlo retrieval task (relevant keys carry a shared signal plus value noise), the MSE-optimal scale grows from 11.8 to 22.1 as N goes 256→32768 while the resolution at the optimum stays 0.94–0.98 unprompted. At fixed cosine margin, sqrt(D) is only right at D=256 (penalties +221% MSE at D=64, +125% at D=128, +1% at D=256, +81% at D=1024), and even with random-sphere competitor spread 1/sqrt(D) the optimum barely moves with D (12.1→13.4 for D=16→512). But s=16 is not universal: it shifts with value noise (22.3→9.8 as sigma_v goes 0.25→4) and relevant-set size. The learning signal p(1-p) peaks exactly at resolution 1. Uniform per-channel gain is exactly a scale change; anisotropic lognormal gains distort the margin itself (0.84x ± 0.14 at sigma=0.6 after RMS removal).
