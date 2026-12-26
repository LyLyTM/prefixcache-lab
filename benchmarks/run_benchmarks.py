"""Benchmark tables for prefixcache-lab (exact Fractions, printed decimal).

Canonical setting unless stated: arrivals Binomial(20, 1/2) per step
(mean 10), mu_miss = 9 (load = 10/9 = 1.11x miss capacity, mirroring the
abstract's 1.11x), mu_hit = 16, eviction threshold K = 6, horizon 75 steps,
burst = +12 unrelated arrivals/step for 3 steps.
"""

import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prefixcache.core import (
    binom_pmf, closed_loop_dp, drain_time, effective_mu,
    expected_hitting_time, fluid_regime, fluid_trajectory,
    lru_cyclic_hits, min_burst_to_evict, open_loop_dp, overlap_mu_miss,
    overlap_threshold, two_class_fluid,
)

MU_HIT, MU_MISS, K, T = 16, 9, 6, 75
ARR = binom_pmf(20, F(1, 2))          # mean 10 = 1.11 * mu_miss
BURST = dict(burst_extra=12, burst_steps=3)


def d(x, nd=4):
    return f"{float(x):.{nd}f}"


def table1_fluid_hysteresis():
    print("== 1. Fluid hysteresis: same load, two fates (mu_miss=9, mu_hit=16, K=6) ==")
    for lam in [8, 9, 10, 12, 14, 16, 18]:
        traj, lost = fluid_trajectory(lam, MU_HIT, MU_MISS, K, burst_rate=12,
                                      burst_steps=3, steps=T)
        traj0, _ = fluid_trajectory(lam, MU_HIT, MU_MISS, K, steps=T)
        print(f"lam={lam:2d} regime={fluid_regime(lam, MU_HIT, MU_MISS):8s} "
              f"no-burst b75={d(traj0[-1][0],1)} cache={traj0[-1][1]} | "
              f"burst b75={d(traj[-1][0],1)} cache={traj[-1][1]} lost_at={lost}")
    print(f"min burst rate to evict (3 steps, lam=10): > {d(min_burst_to_evict(10, MU_HIT, K, 3),2)}/step")
    print(f"drain b=75 at lam=10, mu_miss=9: {drain_time(75, 10, 9)} | "
          f"halved lam=5: {d(drain_time(75, 5, 9),1)} steps")


def table2_load_sweep():
    print("\n== 2. Stochastic open loop: load sweep, burst vs no burst (T=75) ==")
    for mean in [8, 9, 10, 11, 12, 14]:
        arr = binom_pmf(20, F(mean, 20))
        r0 = open_loop_dp(arr, MU_HIT, MU_MISS, K, T)
        r1 = open_loop_dp(arr, MU_HIT, MU_MISS, K, T, **BURST)
        print(f"mean={mean:2d} ({d(F(mean, MU_MISS),2)}x mu_miss) "
              f"no-burst P_lost={d(r0['p_lost'],6)} E_b={d(r0['e_backlog'])} | "
              f"burst P_lost={d(r1['p_lost'])} E_b={d(r1['e_backlog'],1)} "
              f"TTFT={d(r1['ttft_proxy'],2)}")


def table3_burst_size():
    print("\n== 3. Burst size/duration threshold (mean=10, T=75) ==")
    for extra in [4, 6, 8, 10, 12, 16]:
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, T, burst_extra=extra,
                         burst_steps=3)
        print(f"burst +{extra:2d}/step x3 (total {3*extra:2d}): "
              f"P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],1)}")
    for steps in [1, 2, 3, 5, 8]:
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, T, burst_extra=8,
                         burst_steps=steps)
        print(f"burst +8/step x{steps} (total {8*steps:2d}): "
              f"P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],1)}")


def table4_cache_size():
    print("\n== 4. Eviction threshold K (bigger cache) vs burst (mean=10) ==")
    for k in [2, 4, 6, 8, 12, 20, 40]:
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, k, T, **BURST)
        print(f"K={k:2d}: P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],1)}")


def table5_closed_vs_open():
    print("\n== 5. Closed-loop agents vs open loop (burst +12 x3, T=75) ==")
    r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, T, **BURST)
    print(f"open   mean=10:        P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],1)} "
          f"served={d(r['e_served'],1)} TTFT={d(r['ttft_proxy'],2)}")
    for n, p in [(20, F(3, 5)), (24, F(1, 2)), (30, F(2, 5)), (40, F(3, 10))]:
        r = closed_loop_dp(n, p, MU_HIT, MU_MISS, K, T, **BURST)
        r0 = closed_loop_dp(n, p, MU_HIT, MU_MISS, K, T)
        print(f"closed N={n} p={d(p,2)}: no-burst P_lost={d(r0['p_lost'])} | "
              f"burst P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],2)} "
              f"served={d(r['e_served'],1)} TTFT={d(r['ttft_proxy'],2)}")


def table6_recovery():
    print("\n== 6. Recovery from trapped state (b=30, cache lost, mean=10) ==")
    start = (30, False)
    half = binom_pmf(20, F(1, 4))     # mean 5: load halved
    cases = [
        ("do nothing", dict()),
        ("halve load now", dict(load_scale_steps=(0, half))),
        ("halve load at t=25", dict(load_scale_steps=(25, half))),
        ("admission cap 12", dict(admission_cap=12)),
        ("admission cap 6 (=K)", dict(admission_cap=6)),
        ("prewarm regain<=10", dict(regain=10)),
        ("prewarm regain<=20", dict(regain=20)),
        ("prewarm regain<=35", dict(regain=35)),
    ]
    for name, kw in cases:
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, T, start=start, **kw)
        print(f"{name:22s}: P_lost@75={d(r['p_lost'])} E_b={d(r['e_backlog'],1)} "
              f"served={d(r['e_served'],1)} rejected={d(r['e_rejected'],1)}")


def table7_prevention():
    print("\n== 7. Prevention from healthy state (burst +12 x3, mean=10) ==")
    half = binom_pmf(20, F(1, 4))
    cases = [
        ("baseline", dict(**BURST)),
        ("pin cache", dict(pin_cache=True, **BURST)),
        ("admission cap 6 (=K)", dict(admission_cap=6, **BURST)),
        ("admission cap 12", dict(admission_cap=12, **BURST)),
        ("shed burst (no burst)", dict()),
        ("halve load during burst+", dict(load_scale_steps=(0, half), **BURST)),
    ]
    for name, kw in cases:
        r = open_loop_dp(ARR, MU_HIT, MU_MISS, K, T, **kw)
        print(f"{name:26s}: P_lost={d(r['p_lost'])} E_b={d(r['e_backlog'],1)} "
              f"served={d(r['e_served'],1)} rejected={d(r['e_rejected'],1)}")


def table8_hitting_times():
    print("\n== 8. Exact expected hitting times (state cap truncation noted) ==")
    for mean in [8, 9, 10]:
        arr = binom_pmf(20, F(mean, 20))
        h_evict = expected_hitting_time(arr, MU_HIT, MU_MISS, K, 40,
                                        (0, True), target_cache=False)
        h_regain = expected_hitting_time(arr, MU_HIT, MU_MISS, K, 40,
                                         (30, False), target_cache=True)
        print(f"mean={mean}: E[steps to eviction from healthy, cap=40]="
              f"{float(h_evict):.3g} E[steps to regain from b=30 lost, cap=40]="
              f"{float(h_regain):.4g}")
    print("cap sensitivity of regain time from b=30 (truncation makes it "
          "finite; growth in cap = trap is absorbing without the cap):")
    for mean in [8, 10]:
        arr = binom_pmf(20, F(mean, 20))
        row = []
        for cap in [32, 40, 48]:
            h = expected_hitting_time(arr, MU_HIT, MU_MISS, K, cap,
                                      (30, False), target_cache=True)
            row.append(f"cap{cap}={float(h):.4g}")
        print(f"mean={mean}: " + " ".join(row))


def table9_working_set_overlap():
    print("\n== 9. Working-set thrash (LRU) and overlap hypothesis ==")
    for w in [4, 6, 8, 10, 12]:
        hits, req = lru_cyclic_hits(w, 8)
        print(f"W={w:2d} prefixes, S=8 slots cyclic LRU: hit rate={hits}/{req}")
    # t_hit=1/16, t_miss=1/9 per request in step units
    for hit in [F(1), F(3, 4), F(1, 2), F(1, 4), F(0)]:
        print(f"hit_rate={d(hit,2)}: effective mu={d(effective_mu(hit, F(1,16), F(1,9)),2)}")
    for ov in [F(0), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
        print(f"overlap={d(ov,2)} saving=1/2: mu_miss_eff={d(overlap_mu_miss(9, ov, F(1,2)),2)} "
              f"(lam=10 {'escapes' if overlap_mu_miss(9, ov, F(1,2)) > 10 else 'still trapped'})")
    print(f"overlap threshold at lam=10, saving=1/2: {overlap_threshold(10, 9, F(1,2))} "
          f"= {d(overlap_threshold(10, 9, F(1,2)))}")


def table10_priority():
    print("\n== 10. Two-class fluid: prioritise returning sessions ==")
    print("lam_r=7 (returning), lam_n=3 (new), burst +12 x3 on new, T=75")
    for policy in ["fifo", "priority_r", "priority_n"]:
        r = two_class_fluid(7, 3, MU_HIT, MU_MISS, K, burst_rate=12,
                            burst_steps=3, steps=T, policy=policy)
        print(f"{policy:11s}: b_r={d(r['backlog_r'],1)} b_n={d(r['backlog_n'],1)} "
              f"cache={r['cache']} area_r={d(r['area_r'],0)} area_n={d(r['area_n'],0)} "
              f"lost_at={r['lost_at']}")
    print("same but admission: burst shed (burst_rate=0)")
    for policy in ["fifo", "priority_r"]:
        r = two_class_fluid(7, 3, MU_HIT, MU_MISS, K, steps=T, policy=policy)
        print(f"{policy:11s}: b_r={d(r['backlog_r'],1)} b_n={d(r['backlog_n'],1)} "
              f"cache={r['cache']} area_r={d(r['area_r'],0)} area_n={d(r['area_n'],0)}")


if __name__ == "__main__":
    table1_fluid_hysteresis()
    table2_load_sweep()
    table3_burst_size()
    table4_cache_size()
    table5_closed_vs_open()
    table6_recovery()
    table7_prevention()
    table8_hitting_times()
    table9_working_set_overlap()
    table10_priority()
