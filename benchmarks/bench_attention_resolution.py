"""Benchmark tables for the attention-resolution simulation.

Run: python3 benchmarks/bench_attention_resolution.py
"""

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attention_resolution_lab import (  # noqa: E402
    evaluate,
    gain_trial,
    grad_signal,
    half_mass_scale,
    implied_margin,
    make_trials,
    optimal_scale,
    p_top_equal,
    required_scale,
    resolution,
)

RHO, MU = 0.55, 0.10
DELTA = RHO - MU


def table1() -> None:
    print("== 1. Equal competitors: p_top vs resolution r = s*delta/ln N ==")
    print("   delta=%.2f; p_top at r=1 is ~1/2 for every N" % DELTA)
    print(f"{'N':>8} " + " ".join(f"r={r:<6}" for r in (0.5, 0.75, 1.0, 1.08, 1.5, 2.0)))
    for n in (512, 2048, 8192, 32768):
        row = []
        for r in (0.5, 0.75, 1.0, 1.08, 1.5, 2.0):
            s = required_scale(DELTA, n, r)
            row.append(f"{p_top_equal(s, DELTA, n):.4f} ")
        print(f"{n:>8} " + " ".join(row))


def table2() -> None:
    print("\n== 2. Scale for resolution 1 vs sqrt(D) and s=16 ==")
    print(f"{'N':>8} {'s(r=1)':>8} {'margin@16':>10} {'r@sqrt64':>9} "
          f"{'r@sqrt128':>10} {'r@16':>7}")
    for n in (512, 2048, 8192, 32768):
        print(f"{n:>8} {required_scale(DELTA, n):8.2f} "
              f"{implied_margin(16.0, n):10.3f} "
              f"{resolution(math.sqrt(64), DELTA, n):9.3f} "
              f"{resolution(math.sqrt(128), DELTA, n):10.3f} "
              f"{resolution(16.0, DELTA, n):7.3f}")


def table3() -> None:
    print("\n== 3. Monte-Carlo optimum vs context N (M=4, sigma_c=0.05, "
          "sigma_v=1) ==")
    print(f"{'N':>8} {'s*':>7} {'MSE*':>8} {'P_rel':>7} {'eff_keys':>9} "
          f"{'res*':>6} {'MSE@8':>8} {'MSE@11.3':>9} {'MSE@16':>8}")
    for n in (256, 512, 1024, 2048, 4096, 8192, 32768):
        trials = make_trials(n=n, m=4, rho=RHO, mu=MU, sigma_c=0.05,
                             trials=24, seed=101)
        s_star, best = optimal_scale(trials)
        print(f"{n:>8} {s_star:7.2f} {best.mse:8.4f} {best.p_relevant:7.3f} "
              f"{best.eff_keys:9.2f} {resolution(s_star, DELTA, n):6.3f} "
              f"{evaluate(trials, 8.0).mse:8.4f} "
              f"{evaluate(trials, math.sqrt(128)).mse:9.4f} "
              f"{evaluate(trials, 16.0).mse:8.4f}")


def table4() -> None:
    print("\n== 4. Penalty of sqrt(D) at fixed cosine margin (N=2048, M=4) ==")
    trials = make_trials(n=2048, m=4, rho=RHO, mu=MU, sigma_c=0.05,
                         trials=32, seed=202)
    s_star, best = optimal_scale(trials)
    print(f"s* = {s_star:.2f}, MSE* = {best.mse:.4f}")
    print(f"{'D':>6} {'sqrt(D)':>8} {'MSE':>8} {'penalty%':>9} {'resolution':>11}")
    for d in (16, 32, 64, 128, 256, 512, 1024):
        s = math.sqrt(d)
        mse = evaluate(trials, s).mse
        print(f"{d:>6} {s:8.2f} {mse:8.4f} {100 * (mse / best.mse - 1):9.2f} "
              f"{resolution(s, DELTA, 2048):11.3f}")


def table5() -> None:
    print("\n== 5. Random-sphere regime: competitor spread sigma_c = 1/sqrt(D) "
          "(N=2048, M=4) ==")
    print(f"{'D':>6} {'sigma_c':>8} {'s*':>7} {'MSE*':>8} {'P_rel@16':>9} "
          f"{'MSE@sqrtD':>10} {'penalty%':>9}")
    for d in (16, 32, 64, 128, 256, 512):
        trials = make_trials(n=2048, m=4, rho=RHO, mu=0.0,
                             sigma_c=1.0 / math.sqrt(d), trials=24, seed=303)
        s_star, best = optimal_scale(trials)
        mse_sqrt = evaluate(trials, math.sqrt(d)).mse
        print(f"{d:>6} {1.0 / math.sqrt(d):8.3f} {s_star:7.2f} {best.mse:8.4f} "
              f"{evaluate(trials, 16.0).p_relevant:9.3f} {mse_sqrt:10.4f} "
              f"{100 * (mse_sqrt / best.mse - 1):9.2f}")


def table6() -> None:
    print("\n== 6. Optimum vs relevant-set size M (N=2048, sigma_c=0.05) ==")
    print(f"{'M':>5} {'s*':>7} {'MSE*':>8} {'half-mass s':>12} {'P_rel@16':>9}")
    for m in (1, 2, 4, 8, 16, 32, 64):
        trials = make_trials(n=2048, m=m, rho=RHO, mu=MU, sigma_c=0.05,
                             trials=24, seed=404)
        s_star, best = optimal_scale(trials)
        print(f"{m:>5} {s_star:7.2f} {best.mse:8.4f} "
              f"{half_mass_scale(DELTA, 2048, m):12.2f} "
              f"{evaluate(trials, 16.0).p_relevant:9.3f}")


def table7() -> None:
    print("\n== 7. Optimum vs value noise sigma_v (N=2048, M=4) ==")
    trials = make_trials(n=2048, m=4, rho=RHO, mu=MU, sigma_c=0.05,
                         trials=32, seed=505)
    print(f"{'sigma_v':>8} {'s*':>7} {'MSE*':>8} {'P_rel*':>7} {'eff_keys*':>10}")
    for sv in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        s_star, best = optimal_scale(trials, sigma_v=sv)
        print(f"{sv:8.2f} {s_star:7.2f} {best.mse:8.4f} {best.p_relevant:7.3f} "
              f"{best.eff_keys:10.2f}")


def table8() -> None:
    print("\n== 8. Learning signal p(1-p) vs resolution (equal competitors) ==")
    print(f"{'r':>6} {'p_top(N=2048)':>14} {'p(1-p)':>8} {'vs max':>8}")
    for r in (0.25, 0.5, 0.75, 1.0, 1.08, 1.25, 1.5, 2.0, 3.0):
        s = required_scale(DELTA, 2048, r)
        p = p_top_equal(s, DELTA, 2048)
        print(f"{r:6.2f} {p:14.4f} {grad_signal(p):8.4f} "
              f"{grad_signal(p) / 0.25:8.3f}")


def table9() -> None:
    print("\n== 9. Per-channel gains absorb scale but distort margin "
          "(D=64, rho=0.55, 200 trials) ==")
    print(f"{'gain_sigma':>11} {'RMS gain':>9} {'margin ratio mean':>18} "
          f"{'margin ratio sd':>16}")
    for gs in (0.0, 0.3, 0.6, 1.0):
        ratios, rms = [], []
        for seed in range(200):
            r = gain_trial(dim=64, n_keys=256, rho=RHO, gain_sigma=gs, seed=seed)
            ratios.append(r["margin_gained_over_rms"] / r["margin_plain"])
            rms.append(r["rms_gain"])
        mean = sum(ratios) / len(ratios)
        sd = math.sqrt(sum((x - mean) ** 2 for x in ratios) / len(ratios))
        print(f"{gs:11.1f} {sum(rms) / len(rms):9.3f} {mean:18.3f} {sd:16.3f}")


def table10() -> None:
    print("\n== 10. Inverting the paper's numbers (closed form) ==")
    # s=16 optimal at resolution 1.00-1.08 -> implied margin range per N
    print(f"{'N':>8} {'margin@r=1.00':>14} {'margin@r=1.08':>14} "
          f"{'r@D=64':>8} {'r@D=128':>8}")
    for n in (512, 2048, 8192, 32768):
        lo = implied_margin(16.0, n, 1.00)
        hi = implied_margin(16.0, n, 1.08)
        mid = (lo + hi) / 2
        print(f"{n:>8} {lo:14.3f} {hi:14.3f} "
              f"{resolution(8.0, mid, n):8.3f} "
              f"{resolution(math.sqrt(128), mid, n):8.3f}")
    print("sqrt(D) resolution is exactly sqrt(D)/16 of the s=16 resolution "
          "at the same margin:")
    for d in (64, 128):
        print(f"  D={d}: sqrt(D)/16 = {math.sqrt(d) / 16:.3f}")


def main() -> None:
    start = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10):
        fn()
    print(f"\n(total {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
