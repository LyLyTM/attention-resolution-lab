import math
import random
import unittest

from attention_resolution_lab import (
    evaluate,
    gain_trial,
    gained_logits,
    grad_signal,
    half_mass_scale,
    implied_margin,
    make_trials,
    optimal_scale,
    p_relevant_equal,
    p_top_equal,
    required_scale,
    resolution,
    softmax_weights,
    unit_vector,
)


class TestClosedForms(unittest.TestCase):
    def test_half_mass_at_threshold(self):
        for n in (16, 512, 2048, 32768):
            delta = 0.4
            s = half_mass_scale(delta, n)
            self.assertAlmostEqual(p_top_equal(s, delta, n), 0.5, places=12)
            # s*delta = ln(n-1) exactly
            self.assertAlmostEqual(s * delta, math.log(n - 1), places=12)

    def test_resolution_one_is_near_half_mass(self):
        # resolution uses ln N, threshold uses ln(N-1): p slightly above 1/2
        for n in (512, 2048, 8192, 32768):
            delta = 0.45
            s = required_scale(delta, n, 1.0)
            self.assertAlmostEqual(resolution(s, delta, n), 1.0, places=12)
            p = p_top_equal(s, delta, n)
            self.assertGreater(p, 0.5)
            self.assertLess(p, 0.501)

    def test_p_top_depends_on_resolution_not_n(self):
        # At fixed resolution r, p_top -> 1 / (1 + N^(1-r)) approx:
        # r=1 gives ~1/2 for every N; r<1 collapses as N grows.
        delta = 0.45
        for n in (512, 32768):
            s = required_scale(delta, n, 1.0)
            self.assertAlmostEqual(p_top_equal(s, delta, n), 0.5, delta=0.001)
        p_small_n = p_top_equal(required_scale(delta, 512, 0.7), delta, 512)
        p_large_n = p_top_equal(required_scale(delta, 32768, 0.7), delta, 32768)
        self.assertLess(p_large_n, p_small_n)

    def test_required_scale_grows_like_ln_n(self):
        delta = 0.45
        ratio = required_scale(delta, 32768) / required_scale(delta, 2048)
        self.assertAlmostEqual(ratio, math.log(32768) / math.log(2048), places=12)
        self.assertGreater(ratio, 1.3)  # "one step sharper by 32K"

    def test_implied_margin_of_s16(self):
        # s=16 at resolution 1 implies a cosine margin ln N / 16
        self.assertAlmostEqual(implied_margin(16.0, 2048), math.log(2048) / 16)
        self.assertGreater(implied_margin(16.0, 32768), implied_margin(16.0, 2048))

    def test_more_relevant_keys_need_less_scale(self):
        delta, n = 0.45, 2048
        scales = [half_mass_scale(delta, n, m) for m in (1, 4, 16, 64)]
        self.assertEqual(scales, sorted(scales, reverse=True))
        for m, s in zip((1, 4, 16, 64), scales):
            self.assertAlmostEqual(p_relevant_equal(s, delta, n, m), 0.5, places=10)

    def test_grad_signal_max_at_half(self):
        self.assertAlmostEqual(grad_signal(0.5), 0.25)
        for p in (0.05, 0.2, 0.8, 0.95):
            self.assertLess(grad_signal(p), 0.25)


class TestMonteCarlo(unittest.TestCase):
    def setUp(self):
        self.trials = make_trials(
            n=512, m=4, rho=0.55, mu=0.10, sigma_c=0.05, trials=40, seed=7
        )

    def test_softmax_sums_and_limits(self):
        cos = self.trials[0].cosines
        w = softmax_weights(cos, 16.0)
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        w_flat = softmax_weights(cos, 1e-9)
        self.assertAlmostEqual(max(w_flat), 1.0 / len(cos), delta=1e-6)
        w_sharp = softmax_weights(cos, 1e6)
        self.assertAlmostEqual(max(w_sharp), 1.0, places=9)

    def test_entropy_decreases_with_scale(self):
        ents = [evaluate(self.trials, s).entropy for s in (1.0, 4.0, 16.0, 64.0)]
        self.assertEqual(ents, sorted(ents, reverse=True))

    def test_interior_optimum(self):
        s_star, best = optimal_scale(self.trials)
        self.assertGreater(s_star, 1.0)
        self.assertLess(s_star, 128.0)
        self.assertLess(best.mse, evaluate(self.trials, 1.0).mse)
        self.assertLess(best.mse, evaluate(self.trials, 256.0).mse)

    def test_optimum_grows_with_context(self):
        small = make_trials(n=256, m=4, rho=0.55, mu=0.10, sigma_c=0.05,
                            trials=40, seed=11)
        large = make_trials(n=4096, m=4, rho=0.55, mu=0.10, sigma_c=0.05,
                            trials=40, seed=11)
        s_small, _ = optimal_scale(small)
        s_large, _ = optimal_scale(large)
        self.assertGreater(s_large, s_small)

    def test_fixed_margin_optimum_ignores_head_dim(self):
        # With the cosine margin held fixed (learned normalized Q/K), the
        # optimum is a property of margin + N, not of D: the same trials
        # give the same s* whatever D label we attach, while sqrt(D)
        # moves.  Penalty of sqrt(D) is smallest near D=256 (sqrt=16).
        s_star, best = optimal_scale(self.trials)
        penalties = {}
        for d in (16, 64, 128, 256, 1024):
            mse = evaluate(self.trials, math.sqrt(d)).mse
            penalties[d] = mse / best.mse - 1.0
        self.assertLess(penalties[256], penalties[64])
        self.assertLess(penalties[256], penalties[1024])
        self.assertGreater(s_star, 4.0)


class TestGains(unittest.TestCase):
    def test_uniform_gain_is_exact_scale(self):
        rng = random.Random(3)
        dim = 32
        q = unit_vector(dim, rng)
        keys = [unit_vector(dim, rng) for _ in range(10)]
        c = 2.7
        gained = gained_logits(q, keys, [c] * dim, 16.0)
        plain = gained_logits(q, keys, [1.0] * dim, 16.0 * c)
        for a, b in zip(gained, plain):
            self.assertAlmostEqual(a, b, places=10)

    def test_anisotropic_gain_distorts_margin(self):
        # Lognormal per-channel gains do not just rescale: after dividing
        # out the RMS gain, the margin still moves trial to trial.
        ratios = []
        for seed in range(30):
            r = gain_trial(dim=64, n_keys=256, rho=0.55, gain_sigma=0.8, seed=seed)
            ratios.append(r["margin_gained_over_rms"] / r["margin_plain"])
        mean = sum(ratios) / len(ratios)
        var = sum((x - mean) ** 2 for x in ratios) / len(ratios)
        self.assertGreater(math.sqrt(var), 0.05)


if __name__ == "__main__":
    unittest.main()
