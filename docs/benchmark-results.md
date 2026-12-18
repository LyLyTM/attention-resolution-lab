# Kết quả benchmark — attention-resolution-lab v0.1.0

Mô phỏng cơ chế resolution của softmax scale (arXiv:2612.29209). Tham số mặc định: key liên quan cosine ~ Normal(0,55; σ_c), distractor ~ Normal(0,10; σ_c), margin δ=0,45; value liên quan = tín hiệu 1 + nhiễu σ_v, distractor = nhiễu σ_v; MSE đầu ra tính giải tích theo trọng số attention. Chạy lại: `python3 benchmarks/bench_attention_resolution.py` (~52 giây, seed cố định).

```
== 1. Equal competitors: p_top vs resolution r = s*delta/ln N ==
   delta=0.45; p_top at r=1 is ~1/2 for every N
       N r=0.5    r=0.75   r=1.0    r=1.08   r=1.5    r=2.0   
     512 0.0424  0.1740  0.5005  0.6227  0.9578  0.9981 
    2048 0.0216  0.1295  0.5001  0.6480  0.9784  0.9995 
    8192 0.0109  0.0951  0.5000  0.6728  0.9891  0.9999 
   32768 0.0055  0.0692  0.5000  0.6967  0.9945  1.0000 

== 2. Scale for resolution 1 vs sqrt(D) and s=16 ==
       N   s(r=1)  margin@16  r@sqrt64  r@sqrt128    r@16
     512    13.86      0.390     0.577      0.816   1.154
    2048    16.94      0.477     0.472      0.668   0.944
    8192    20.02      0.563     0.400      0.565   0.799
   32768    23.10      0.650     0.346      0.490   0.692

== 3. Monte-Carlo optimum vs context N (M=4, sigma_c=0.05, sigma_v=1) ==
       N      s*     MSE*   P_rel  eff_keys   res*    MSE@8  MSE@11.3   MSE@16
     256   11.78   0.2457   0.750     17.14  0.956   0.4436    0.2473   0.3221
     512   13.39   0.2630   0.735     21.25  0.966   0.6302    0.3156   0.3081
    1024   14.62   0.2718   0.731     25.27  0.949   0.7656    0.4231   0.2926
    2048   16.57   0.2694   0.744     27.30  0.978   0.8738    0.6044   0.2699
    4096   17.43   0.2839   0.716     38.80  0.943   0.9291    0.7381   0.3089
    8192   19.10   0.3097   0.729     39.08  0.954   0.9625    0.8456   0.4219
   32768   22.06   0.3556   0.720     54.27  0.955   0.9902    0.9552   0.7105

== 4. Penalty of sqrt(D) at fixed cosine margin (N=2048, M=4) ==
s* = 16.80, MSE* = 0.2727
     D  sqrt(D)      MSE  penalty%  resolution
    16     4.00   0.9776    258.44       0.236
    32     5.66   0.9536    249.65       0.334
    64     8.00   0.8769    221.50       0.472
   128    11.31   0.6148    125.43       0.668
   256    16.00   0.2754      0.99       0.944
   512    22.63   0.3829     40.39       1.335
  1024    32.00   0.4943     81.23       1.889

== 5. Random-sphere regime: competitor spread sigma_c = 1/sqrt(D) (N=2048, M=4) ==
     D  sigma_c      s*     MSE*  P_rel@16  MSE@sqrtD  penalty%
    16    0.250   12.14   0.6869     0.394     0.9603     39.81
    32    0.177   12.71   0.5202     0.706     0.8944     71.93
    64    0.125   12.72   0.4124     0.857     0.7077     71.59
   128    0.088   12.86   0.3289     0.911     0.3677     11.78
   256    0.062   13.13   0.2743     0.928     0.3459     26.09
   512    0.044   13.38   0.2410     0.933     0.3899     61.79

== 6. Optimum vs relevant-set size M (N=2048, sigma_c=0.05) ==
    M      s*     MSE*  half-mass s  P_rel@16
    1   18.30   0.5888        16.94     0.299
    2   17.12   0.4198        15.40     0.518
    4   16.76   0.2679        13.86     0.688
    8   15.55   0.1779        12.31     0.834
   16   15.15   0.1003        10.76     0.911
   32   14.48   0.0534         9.21     0.957
   64   14.00   0.0259         7.63     0.978

== 7. Optimum vs value noise sigma_v (N=2048, M=4) ==
 sigma_v      s*     MSE*  P_rel*  eff_keys*
    0.00  214.60   0.0000   1.000       1.15
    0.25   22.26   0.0264   0.973       3.79
    0.50   19.47   0.0920   0.918       6.57
    1.00   16.17   0.2723   0.734      29.25
    2.00   12.78   0.5798   0.389     292.54
    4.00    9.79   0.8411   0.144    1119.86

== 8. Learning signal p(1-p) vs resolution (equal competitors) ==
     r  p_top(N=2048)   p(1-p)   vs max
  0.25         0.0033   0.0033    0.013
  0.50         0.0216   0.0212    0.085
  0.75         0.1295   0.1127    0.451
  1.00         0.5001   0.2500    1.000
  1.08         0.6480   0.2281    0.912
  1.25         0.8706   0.1126    0.450
  1.50         0.9784   0.0211    0.085
  2.00         0.9995   0.0005    0.002
  3.00         1.0000   0.0000    0.000

== 9. Per-channel gains absorb scale but distort margin (D=64, rho=0.55, 200 trials) ==
 gain_sigma  RMS gain  margin ratio mean  margin ratio sd
        0.0     1.000              1.000            0.000
        0.3     1.095              0.957            0.076
        0.6     1.431              0.838            0.140
        1.0     2.625              0.635            0.197

== 10. Inverting the paper's numbers (closed form) ==
       N  margin@r=1.00  margin@r=1.08   r@D=64  r@D=128
     512          0.390          0.421    0.520    0.735
    2048          0.477          0.515    0.520    0.735
    8192          0.563          0.608    0.520    0.735
   32768          0.650          0.702    0.520    0.735
sqrt(D) resolution is exactly sqrt(D)/16 of the s=16 resolution at the same margin:
  D=64: sqrt(D)/16 = 0.500
  D=128: sqrt(D)/16 = 0.707

(total 50.3s)
```

## Đọc kết quả

- Bảng 3 là kiểm chứng trung tâm: tối ưu MSE tự ngồi ở resolution 0,94–0,98 khi N đổi 128 lần, gần khoảng 1,00–1,08 bài báo đo trên mô hình thật, dù mô phỏng không hề mã hoá resolution vào hàm mục tiêu.
- Bảng 4–5 tách hai chế độ D: margin cố định (Q/K đã học, chuẩn hoá) thì `sqrt(D)` phạt nặng trừ D=256; key mặt cầu ngẫu nhiên thì `s*` vẫn gần phẳng theo D. Cả hai đều chống lại `sqrt(D)` như quy tắc scale, vì những lý do khác nhau.
- Bảng 6–7 là cảnh báo ngược: `s*` trượt theo M và σ_v, nên 16 là điểm cân bằng của một regime, không phải hằng số. Mô hình thật giữ resolution ~1 bằng cách margin tự thích nghi khi `s` đổi (bài báo ghi nhận điều này), mô phỏng ở đây giữ margin cố định nên `s*` phải trượt.
- Bảng 9: gain theo kênh không phải scale thuần — phần RMS hấp thụ được scale, phần dị hướng bóp méo margin theo từng trial.
