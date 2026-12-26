"""Exact models of a metastable prefix-cache failure.

Inspired by the abstract of "Short Prompts, Still Trapped: A Metastable
Prefix-Cache Failure in vLLM" (Kalmamatov, Tolubaeva, arXiv:2612.37815).
This lab reads only the abstract and does NOT reproduce the vLLM/Qwen3-4B
experiments or their numbers.  It formalises the mechanism in small exact
models (fractions.Fraction everywhere, no Monte Carlo):

- a discrete-time queue whose service rate depends on whether the prefix
  cache is present (mu_hit > mu_miss);
- the cache is evicted when the backlog exceeds a threshold K (a burst of
  unrelated requests pushes the cached state out) and is only regained
  once the backlog drains back to a regain level (default 0);
- open-loop arrivals (independent binomial per step) versus closed-loop
  agents (only idle agents send the next turn);
- recovery policies: halving the load, admission control, prewarming
  (regain at a positive backlog), pinning the cache, a larger cache;
- exact expected hitting times (eviction / regain) from linear equations;
- a working-set/LRU view of why the miss rate can jump, an overlap model
  for why open-loop turns might escape, and a two-class fluid model for
  prioritising returning sessions.

All probabilities and expectations are exact Fractions.  Backlogs are
truncated at a cap in the DP; the cap is reported and the probability mass
sitting at the cap is returned so truncation is never silent.
"""

from fractions import Fraction
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# Arrival distributions
# --------------------------------------------------------------------------

def binom_pmf(n, p):
    """Exact pmf of Binomial(n, p) as a list of (k, Fraction)."""
    p = F(p)
    return [(k, F(comb(n, k)) * p ** k * (1 - p) ** (n - k))
            for k in range(n + 1)]


def mean_of(dist):
    return sum(F(k) * pr for k, pr in dist)


# --------------------------------------------------------------------------
# Deterministic fluid model: hysteresis in closed form
# --------------------------------------------------------------------------

def fluid_trajectory(lam, mu_hit, mu_miss, K, burst_rate=0, burst_steps=0,
                     steps=200, b0=0, cache0=True, regain=0):
    """Deterministic backlog trajectory (Fractions).

    Each step: b <- max(0, b + lam + burst - mu_cache); cache is lost when
    b > K and regained when b <= regain.
    Returns (trajectory of (b, cache), first step cache lost or None).
    """
    lam, mu_hit, mu_miss, burst_rate = F(lam), F(mu_hit), F(mu_miss), F(burst_rate)
    b, cache = F(b0), cache0
    traj, lost_at = [], None
    for t in range(steps):
        extra = burst_rate if t < burst_steps else F(0)
        mu = mu_hit if cache else mu_miss
        b = max(F(0), b + lam + extra - mu)
        if b > K and cache:
            cache = False
            if lost_at is None:
                lost_at = t
        if b <= regain:
            cache = True
        traj.append((b, cache))
    return traj, lost_at


def fluid_regime(lam, mu_hit, mu_miss):
    """Classify the fluid system by load.

    - lam <= mu_miss: single stable regime, backlog always drains.
    - mu_miss < lam < mu_hit: bistable -- stable with cache, diverging
      without it.  This is the metastable trap region.
    - lam >= mu_hit: unstable even with cache.
    """
    lam, mu_hit, mu_miss = F(lam), F(mu_hit), F(mu_miss)
    if lam < mu_miss:
        return "stable"
    if lam == mu_miss:
        return "marginal"  # backlog neither grows nor ever drains
    if lam < mu_hit:
        return "bistable"
    return "unstable"


def drain_time(b0, lam, mu):
    """Steps for a fluid backlog b0 to reach 0 at arrival lam, service mu.

    Returns None when lam >= mu (never drains)."""
    b0, lam, mu = F(b0), F(lam), F(mu)
    if b0 <= 0:
        return F(0)
    if lam >= mu:
        return None
    return b0 / (mu - lam)


def min_burst_to_evict(lam, mu_hit, K, burst_steps):
    """Smallest constant extra burst rate (over burst_steps) that pushes a
    fluid backlog starting at 0 above K, assuming cache present throughout
    the burst.  Backlog after s steps is s*(lam+extra-mu_hit) while
    positive, so eviction needs extra > K/burst_steps + mu_hit - lam."""
    lam, mu_hit = F(lam), F(mu_hit)
    return F(K, burst_steps) + mu_hit - lam


# --------------------------------------------------------------------------
# Stochastic DP (integer-weight core: exact, no per-step gcd)
# --------------------------------------------------------------------------

def _integer_weights(pmf):
    """Convert [(k, Fraction)] to ([(k, int weight)], common denominator)."""
    from math import gcd
    denom = 1
    for _, p in pmf:
        denom = denom * p.denominator // gcd(denom, p.denominator)
    return [(k, int(p * denom)) for k, p in pmf], denom


def open_loop_dp(arrivals, mu_hit, mu_miss, K, steps, burst_extra=0,
                 burst_steps=0, cap=160, regain=0, admission_cap=None,
                 pin_cache=False, start=(0, True), load_scale_steps=None):
    """Exact distribution DP for open-loop arrivals.

    arrivals: list of (k, Fraction) pmf per step.
    burst_extra: deterministic extra arrivals during the first burst_steps.
    admission_cap: arrivals admitted only while backlog below the cap
        (excess counted as rejected).
    pin_cache: cache is never evicted.
    load_scale_steps: optional (from_step, arrivals2) switching the arrival
        distribution mid-run (e.g. halving the load to recover).

    Internally integer weights over a common denominator (exact; avoids
    Fraction gcd blow-up).  Returns exact Fractions: p_lost, e_backlog,
    e_served, e_rejected, ttft_proxy = E[(b+1)/mu_cache], p_at_cap.
    """
    weights, denom = _integer_weights(arrivals)
    weights2 = denom2 = None
    if load_scale_steps is not None:
        weights2, denom2 = _integer_weights(load_scale_steps[1])
    dist = {start: 1}          # integer weights, denominator denom_total
    denom_total = 1
    e_served = F(0)
    e_rejected = F(0)
    for t in range(steps):
        wts, den = weights, denom
        if load_scale_steps is not None and t >= load_scale_steps[0]:
            wts, den = weights2, denom2
        extra = burst_extra if t < burst_steps else 0
        nd = {}
        served_w = 0
        rejected_w = 0
        for (b, cache), w in dist.items():
            mu = mu_hit if cache else mu_miss
            for a, aw in wts:
                if aw == 0:
                    continue
                aa = a + extra
                rejected = 0
                if admission_cap is not None and b + aa > admission_cap:
                    rejected = b + aa - admission_cap
                    aa = max(0, admission_cap - b)
                ww = w * aw
                served_w += ww * min(mu, b + aa)
                rejected_w += ww * rejected
                b2 = min(cap, max(0, b + aa - mu))
                c2 = cache
                if b2 > K and not pin_cache:
                    c2 = False
                if b2 <= regain:
                    c2 = True
                key = (b2, c2)
                nd[key] = nd.get(key, 0) + ww
        denom_total *= den
        e_served += F(served_w, denom_total)
        e_rejected += F(rejected_w, denom_total)
        dist = nd
    return _summarise(dist, denom_total, mu_hit, mu_miss, cap,
                      e_served, e_rejected)


def closed_loop_dp(n_agents, p_send, mu_hit, mu_miss, K, steps,
                   burst_extra=0, burst_steps=0, cap=None, regain=0,
                   pin_cache=False, start=(0, True)):
    """Exact DP for closed-loop agents: only idle agents send.

    State b = requests in system.  Each step arrivals ~
    Binomial(max(0, n_agents - b), p_send): an agent whose previous turn
    has not returned cannot send the next one, so offered load
    self-throttles as the backlog grows.  Integer weights with common
    per-step denominator v**n_agents for p_send = u/v.
    """
    if cap is None:
        cap = n_agents + burst_extra * max(burst_steps, 1)
    p_send = F(p_send)
    u, v = p_send.numerator, p_send.denominator
    weights_cache = {}
    def weights_for(idle):
        if idle not in weights_cache:
            weights_cache[idle] = [
                (k, comb(idle, k) * u ** k * (v - u) ** (idle - k)
                 * v ** (n_agents - idle))
                for k in range(idle + 1)]
        return weights_cache[idle]
    step_denom = v ** n_agents
    dist = {start: 1}
    denom_total = 1
    e_served = F(0)
    for t in range(steps):
        extra = burst_extra if t < burst_steps else 0
        nd = {}
        served_w = 0
        for (b, cache), w in dist.items():
            mu = mu_hit if cache else mu_miss
            idle = max(0, n_agents - b)
            for a, aw in weights_for(idle):
                if aw == 0:
                    continue
                aa = a + extra
                ww = w * aw
                served_w += ww * min(mu, b + aa)
                b2 = min(cap, max(0, b + aa - mu))
                c2 = cache
                if b2 > K and not pin_cache:
                    c2 = False
                if b2 <= regain:
                    c2 = True
                key = (b2, c2)
                nd[key] = nd.get(key, 0) + ww
        denom_total *= step_denom
        e_served += F(served_w, denom_total)
        dist = nd
    return _summarise(dist, denom_total, mu_hit, mu_miss, cap,
                      e_served, F(0))


def _summarise(dist_w, denom_total, mu_hit, mu_miss, cap,
               e_served, e_rejected):
    assert sum(dist_w.values()) == denom_total
    dist = {s: F(w, denom_total) for s, w in dist_w.items()}
    p_lost = sum(pr for (b, c), pr in dist.items() if not c)
    e_backlog = sum(F(b) * pr for (b, c), pr in dist.items())
    ttft = sum(pr * F(b + 1, mu_hit if c else mu_miss)
               for (b, c), pr in dist.items())
    p_at_cap = sum(pr for (b, c), pr in dist.items() if b >= cap)
    return {
        "p_lost": p_lost,
        "e_backlog": e_backlog,
        "e_served": e_served,
        "e_rejected": e_rejected,
        "ttft_proxy": ttft,
        "p_at_cap": p_at_cap,
        "dist": dist,
    }


# --------------------------------------------------------------------------
# Exact expected hitting times via linear equations (small state space)
# --------------------------------------------------------------------------

def _solve_linear(A, rhs):
    """Gaussian elimination over Fractions.  A: list of lists, rhs: list."""
    n = len(rhs)
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [x - factor * y for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def expected_hitting_time(arrivals, mu_hit, mu_miss, K, cap, start,
                          target_cache):
    """Exact expected steps until cache state first equals target_cache.

    State space (b, cache), b in 0..cap (reflecting truncation at cap).
    Solves h(s) = 1 + sum_s' P(s,s') h(s') for non-target states.
    Returns None if the target is unreachable with positive probability
    mass trapped elsewhere (singular system) -- detected by checking the
    solution residual instead of silently returning garbage.
    """
    states = [(b, c) for b in range(cap + 1) for c in (True, False)
              if c != target_cache]
    index = {s: i for i, s in enumerate(states)}
    if start[0] > cap:
        raise ValueError("start backlog above cap")
    if start not in index:
        return F(0)
    n = len(states)
    A = [[F(0)] * n for _ in range(n)]
    rhs = [F(1)] * n
    for (b, cache), i in index.items():
        A[i][i] = F(1)
        mu = mu_hit if cache else mu_miss
        for a, pa in arrivals:
            b2 = min(cap, max(0, b + a - mu))
            c2 = cache
            if b2 > K:
                c2 = False
            if b2 == 0:
                c2 = True
            if c2 == target_cache:
                continue
            A[i][index[(b2, c2)]] -= pa
    try:
        sol = _solve_linear(A, rhs)
    except StopIteration:
        return None
    # verify residual exactly; a singular system would have raised or
    # produced a solution that does not satisfy the equations
    for i in range(n):
        lhs = sum(A[i][j] * sol[j] for j in range(n))
        if lhs != rhs[i]:
            return None
    return sol[index[start]]


# --------------------------------------------------------------------------
# Working set / LRU: why the miss rate can jump
# --------------------------------------------------------------------------

def lru_cyclic_hits(n_prefixes, cache_slots, rounds=3):
    """Hits when W distinct prefixes are requested cyclically under LRU.

    Classic thrash: W <= S hits everything after warmup; W > S hits
    nothing at all, forever.  Returns (hits, requests) after warmup round.
    """
    cache = []  # LRU order, most recent last
    hits = requests = 0
    for r in range(rounds):
        for w in range(n_prefixes):
            if r > 0:
                requests += 1
            if w in cache:
                if r > 0:
                    hits += 1
                cache.remove(w)
                cache.append(w)
            else:
                cache.append(w)
                if len(cache) > cache_slots:
                    cache.pop(0)
    return hits, requests


def effective_mu(hit_rate, t_hit, t_miss):
    """Service rate when a request takes t_hit with cache, t_miss without."""
    hit_rate, t_hit, t_miss = F(hit_rate), F(t_hit), F(t_miss)
    return 1 / (hit_rate * t_hit + (1 - hit_rate) * t_miss)


def overlap_mu_miss(mu_miss, overlap, saving):
    """Effective miss rate when a fraction `overlap` of turns are sent
    before the previous reply returns and share the recomputed prefix,
    saving a fraction `saving` of the miss cost on those turns.

    One hypothesis for the abstract's open-loop/closed-loop gap (the
    abstract itself says the cause is unknown): overlapping turns of one
    conversation recompute the shared prefix once instead of per turn.
    Service time per request scales by (1 - overlap*saving)."""
    mu_miss, overlap, saving = F(mu_miss), F(overlap), F(saving)
    return mu_miss / (1 - overlap * saving)


def overlap_threshold(lam, mu_miss, saving):
    """Overlap fraction at which effective miss capacity reaches lam:
    the trap stops being absorbing above this overlap."""
    lam, mu_miss, saving = F(lam), F(mu_miss), F(saving)
    if lam <= mu_miss:
        return F(0)
    return (1 - mu_miss / lam) / saving


# --------------------------------------------------------------------------
# Two-class fluid: prioritise returning sessions
# --------------------------------------------------------------------------

def two_class_fluid(lam_r, lam_n, mu_hit, mu_miss, K, burst_rate=0,
                    burst_steps=0, steps=200, policy="fifo", regain=0):
    """Fluid model with returning sessions (class R, cache-dependent) and
    new/unrelated requests (class N).

    Total service mu depends on cache state.  Policies:
    - fifo: service split in proportion to backlogs (fluid approximation);
    - priority_r: returning sessions served first;
    - priority_n: new requests served first.
    The burst adds to class N.  Cache evicted when total backlog > K,
    regained when total <= regain.
    Returns dict with final backlogs, cache state, and cumulative
    backlog-steps per class (area = latency proxy by Little's law).
    """
    lam_r, lam_n = F(lam_r), F(lam_n)
    mu_hit, mu_miss, burst_rate = F(mu_hit), F(mu_miss), F(burst_rate)
    br = bn = F(0)
    cache = True
    area_r = area_n = F(0)
    lost_at = None
    for t in range(steps):
        extra = burst_rate if t < burst_steps else F(0)
        mu = mu_hit if cache else mu_miss
        br += lam_r
        bn += lam_n + extra
        if policy == "priority_r":
            sr = min(mu, br)
            sn = min(mu - sr, bn)
        elif policy == "priority_n":
            sn = min(mu, bn)
            sr = min(mu - sn, br)
        elif policy == "fifo":
            total = br + bn
            if total <= mu:
                sr, sn = br, bn
            else:
                sr = mu * br / total
                sn = mu * bn / total
        else:
            raise ValueError(policy)
        br -= sr
        bn -= sn
        area_r += br
        area_n += bn
        if br + bn > K and cache:
            cache = False
            if lost_at is None:
                lost_at = t
        if br + bn <= regain:
            cache = True
    return {
        "backlog_r": br, "backlog_n": bn, "cache": cache,
        "area_r": area_r, "area_n": area_n, "lost_at": lost_at,
    }
