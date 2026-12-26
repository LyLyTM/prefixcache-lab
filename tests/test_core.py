import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prefixcache.core import (
    binom_pmf, closed_loop_dp, drain_time, effective_mu,
    expected_hitting_time, fluid_regime, fluid_trajectory, mean_of,
    lru_cyclic_hits, min_burst_to_evict, open_loop_dp, overlap_mu_miss,
    overlap_threshold, two_class_fluid,
)

MU_HIT, MU_MISS, K = 16, 9, 6
ARR = binom_pmf(20, F(1, 2))  # mean 10 = 1.11 * mu_miss


class TestFluid(unittest.TestCase):
    def test_regimes(self):
        self.assertEqual(fluid_regime(8, 16, 9), "stable")
        self.assertEqual(fluid_regime(9, 16, 9), "marginal")
        self.assertEqual(fluid_regime(10, 16, 9), "bistable")
        self.assertEqual(fluid_regime(15, 16, 9), "bistable")
        self.assertEqual(fluid_regime(16, 16, 9), "unstable")

    def test_bistable_hysteresis(self):
        # same load lam=10: healthy forever without burst, trapped with one
        traj, lost = fluid_trajectory(10, MU_HIT, MU_MISS, K, steps=75)
        self.assertIsNone(lost)
        self.assertEqual(traj[-1], (F(0), True))
        traj, lost = fluid_trajectory(10, MU_HIT, MU_MISS, K, burst_rate=12,
                                      burst_steps=3, steps=75)
        self.assertIsNotNone(lost)
        self.assertFalse(traj[-1][1])
        # backlog grows at lam - mu_miss = 1/step once trapped
        self.assertEqual(traj[-1][0] - traj[-2][0], F(1))

    def test_stable_load_recovers_from_burst(self):
        traj, lost = fluid_trajectory(8, MU_HIT, MU_MISS, K, burst_rate=12,
                                      burst_steps=3, steps=75)
        self.assertIsNotNone(lost)          # burst still evicts
        self.assertEqual(traj[-1], (F(0), True))  # but it drains back

    def test_drain_time(self):
        self.assertIsNone(drain_time(75, 10, 9))       # lam > mu: never
        self.assertEqual(drain_time(75, 5, 9), F(75, 4))
        self.assertEqual(drain_time(0, 10, 9), F(0))

    def test_min_burst_to_evict(self):
        # extra > K/3 + mu_hit - lam = 2 + 16 - 10 = 8
        self.assertEqual(min_burst_to_evict(10, 16, 6, 3), F(8))
        traj, lost = fluid_trajectory(10, MU_HIT, MU_MISS, K, burst_rate=8,
                                      burst_steps=3, steps=10)
        self.assertIsNone(lost)             # exactly at threshold: b = K
        traj, lost = fluid_trajectory(10, MU_HIT, MU_MISS, K, burst_rate=9,
                                      burst_steps=3, steps=10)
        self.assertIsNotNone(lost)


class TestOpenLoopDP(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 30, burst_extra=12,
                         burst_steps=3)
        self.assertEqual(sum(r["dist"].values()), F(1))

    def test_no_burst_healthy(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75)
        self.assertLess(r["p_lost"], F(1, 10 ** 6))
        self.assertLess(r["e_backlog"], F(1, 100))

    def test_burst_traps(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                         burst_steps=3)
        self.assertGreater(r["p_lost"], F(99, 100))
        self.assertGreater(r["e_backlog"], F(50))

    def test_load_at_miss_capacity_is_fragile(self):
        # mean = mu_miss exactly: burst traps with substantial probability,
        # mean below mu_miss recovers almost surely
        arr9 = binom_pmf(20, F(9, 20))
        arr8 = binom_pmf(20, F(8, 20))
        r9 = open_loop_dp(arr9, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                          burst_steps=3)
        r8 = open_loop_dp(arr8, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                          burst_steps=3)
        self.assertGreater(r9["p_lost"], F(1, 2))
        self.assertLess(r8["p_lost"], F(1, 100))

    def test_bigger_cache_helps_monotonically(self):
        ps = [open_loop_dp(ARR, MU_HIT, MU_MISS, k, 75, burst_extra=8,
                           burst_steps=3)["p_lost"]
              for k in (2, 6, 12)]
        self.assertGreater(ps[0], ps[1])
        self.assertGreater(ps[1], ps[2])

    def test_pin_cache_never_lost(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                         burst_steps=3, pin_cache=True)
        self.assertEqual(r["p_lost"], F(0))
        self.assertLess(r["e_backlog"], F(1))

    def test_admission_cap_bounds_backlog(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                         burst_steps=3, admission_cap=6)
        self.assertLessEqual(max(b for b, c in r["dist"]), 6)
        self.assertEqual(r["p_lost"], F(0))   # b never exceeds K=6
        self.assertGreater(r["e_rejected"], F(0))


class TestRecovery(unittest.TestCase):
    def test_do_nothing_stays_trapped(self):
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, start=(30, False))
        self.assertGreater(r["p_lost"], F(99, 100))

    def test_halving_load_recovers(self):
        half = binom_pmf(20, F(1, 4))
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, start=(30, False),
                         load_scale_steps=(0, half))
        self.assertLess(r["p_lost"], F(1, 20))
        self.assertLess(r["e_backlog"], F(2))

    def test_prewarm_regain_level(self):
        # prewarming only helps if the regain level is actually reached:
        # from b=30 growing at lam-mu_miss=1/step, regain<=20 almost never
        # triggers, but regain<=35 (above current backlog) breaks the trap
        # immediately because mu_hit > lam drains the rest
        r20 = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, start=(30, False),
                           regain=20)
        self.assertGreater(r20["p_lost"], F(9, 10))
        r35 = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, start=(30, False),
                           regain=35)
        self.assertLess(r35["p_lost"], F(1, 20))

    def test_admission_cap_recovers_without_shedding_all(self):
        # cap 12 > K still recovers: bounded backlog random-walks back to
        # 0, unlike the unbounded trapped queue
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, start=(30, False),
                         admission_cap=12)
        self.assertLess(r["p_lost"], F(1, 20))
        self.assertGreater(r["e_served"], F(650))


class TestClosedLoop(unittest.TestCase):
    def test_backlog_capped_by_agents(self):
        r = closed_loop_dp(24, F(1, 2), MU_HIT, MU_MISS, K, 75,
                           burst_extra=12, burst_steps=3)
        # after burst residue drains, in-system cannot exceed N + burst
        self.assertLessEqual(max(b for b, c in r["dist"]), 24 + 36)

    def test_closed_loop_self_throttles(self):
        # same burst: closed-loop backlog stays bounded by N while
        # open-loop backlog diverges far beyond it
        rc = closed_loop_dp(24, F(1, 2), MU_HIT, MU_MISS, K, 75,
                            burst_extra=12, burst_steps=3)
        ro = open_loop_dp(ARR, MU_HIT, MU_MISS, K, 75, burst_extra=12,
                          burst_steps=3)
        self.assertLess(rc["e_backlog"], F(24))
        self.assertGreater(ro["e_backlog"], 3 * rc["e_backlog"])
        # but the cache is still lost with substantial probability:
        # self-throttling bounds the queue, it does not restore the cache
        self.assertGreater(rc["p_lost"], F(1, 10))


class TestHittingTimes(unittest.TestCase):
    def test_regain_time_finite_below_miss_capacity(self):
        arr8 = binom_pmf(20, F(8, 20))
        h = expected_hitting_time(arr8, MU_HIT, MU_MISS, K, 25,
                                  (20, False), target_cache=True)
        self.assertIsNotNone(h)
        self.assertGreater(h, F(0))

    def test_eviction_time_huge_when_healthy(self):
        arr8 = binom_pmf(20, F(8, 20))
        h = expected_hitting_time(arr8, MU_HIT, MU_MISS, K, 25,
                                  (0, True), target_cache=False)
        self.assertGreater(h, F(1000))

    def test_already_at_target(self):
        self.assertEqual(
            expected_hitting_time(ARR, MU_HIT, MU_MISS, K, 10,
                                  (0, True), target_cache=True), F(0))


class TestWorkingSetAndOverlap(unittest.TestCase):
    def test_lru_cyclic_thrash_cliff(self):
        hits, req = lru_cyclic_hits(8, 8)
        self.assertEqual(hits, req)          # W = S: all hit
        hits, req = lru_cyclic_hits(9, 8)
        self.assertEqual(hits, 0)            # W = S+1: none hit, forever

    def test_effective_mu_endpoints(self):
        self.assertEqual(effective_mu(1, F(1, 16), F(1, 9)), F(16))
        self.assertEqual(effective_mu(0, F(1, 16), F(1, 9)), F(9))

    def test_overlap_threshold(self):
        # lam=10, mu_miss=9, saving=1/2: need overlap > 1/5 to escape
        self.assertEqual(overlap_threshold(10, 9, F(1, 2)), F(1, 5))
        self.assertGreater(overlap_mu_miss(9, F(1, 4), F(1, 2)), F(10))
        self.assertLess(overlap_mu_miss(9, F(1, 10), F(1, 2)), F(10))
        self.assertEqual(overlap_threshold(8, 9, F(1, 2)), F(0))


class TestTwoClass(unittest.TestCase):
    def test_priority_protects_returning(self):
        kw = dict(burst_rate=12, burst_steps=3, steps=75)
        fifo = two_class_fluid(7, 3, MU_HIT, MU_MISS, K, policy="fifo", **kw)
        pri = two_class_fluid(7, 3, MU_HIT, MU_MISS, K,
                              policy="priority_r", **kw)
        self.assertLess(pri["area_r"], fifo["area_r"])
        self.assertGreater(pri["area_n"], fifo["area_n"])

    def test_no_burst_no_loss(self):
        r = two_class_fluid(7, 3, MU_HIT, MU_MISS, K, steps=75,
                            policy="fifo")
        self.assertTrue(r["cache"])
        self.assertEqual(r["backlog_r"] + r["backlog_n"], F(0))


class TestArrivals(unittest.TestCase):
    def test_binom_mean(self):
        self.assertEqual(mean_of(ARR), F(10))
        self.assertEqual(sum(p for _, p in ARR), F(1))


if __name__ == "__main__":
    unittest.main()
