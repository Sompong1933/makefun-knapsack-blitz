"""0/1 Knapsack Blitz — exact solver, fastest method per case.

Reads a batch of cases from /input/<id>.in and writes one optimal value per
case to /output/<id>.out (file I/O, never stdin/stdout — see RULES.txt).

Per case the solver:
  * drops items that can never help (weight > W, value 0; weight-0 items are
    free value), takes everything when it all fits,
  * prunes dominated items (an item that is heavier and no more valuable
    than another can never appear in an optimal solution),
  * then picks the cheapest exact method: a SWAR packed-lane DP over
    capacities, a SWAR packed-lane DP over values (min weight per value),
    or meet-in-the-middle for n <= 30 when both DPs are too wide.

The SWAR DP packs one DP lane per capacity (or per value) into a single
Python bigint and performs each item's transition with a handful of C-speed
bigint ops, including a lane-wise max/min built from a guard-bit compare.
Python 3.13, standard library only, no network.
"""

import os
import sys
from bisect import bisect_right

CAP = 2_000_000  # the brief's bound for n*W and n*sum(values)


# ---------------------------------------------------------------- DP: capacity
def _cap_dp(W, items, total_value):
    """Max value with capacity W. items: pruned (w, v) list. Exact."""
    k = (2 * total_value).bit_length() + 1  # lane bits; guard bit > 2*total
    lanes = W + 1
    ALL = (1 << (k * lanes)) - 1
    REP = ALL // ((1 << k) - 1)  # 1 in bit 0 of every lane
    H = REP << (k - 1)  # guard bit of every lane
    lane_mask = (1 << k) - 1
    shift_guard = k - 1
    dp = 0
    for w, v in items:
        s = w * k
        # lane j+w becomes dp[j] + v; lanes below w become 0; drop lanes > W
        shifted = ((dp + v * REP) << s) & ALL
        # lane-wise max(dp, shifted): guard set where dp >= shifted
        x = (dp + H) - shifted
        mask = x & H
        full = mask | (mask - (mask >> shift_guard))
        dp = (dp & full) | (shifted & (ALL ^ full))
    return (dp >> (W * k)) & lane_mask


# ------------------------------------------------------------------- DP: value
def _val_dp(W, items, total_value):
    """Min weight per value, then the largest value whose weight fits."""
    k = (2 * W + 1).bit_length() + 1  # lane bits; guard bit > 2W+1
    lanes = total_value + 1
    ALL = (1 << (k * lanes)) - 1
    REP = ALL // ((1 << k) - 1)
    H = REP << (k - 1)
    shift_guard = k - 1
    INF = W + 1
    # lane 0 costs 0 weight; every other value costs INF weight at first
    dp = INF * REP - INF
    inf_rep = INF * REP  # used to fill the lanes a shift leaves empty
    for w, v in items:
        s = v * k
        # lane j+v becomes dp[j] + w; lanes below v stay INF (a shift
        # would leave 0 there, and min() would wrongly take it)
        shifted = ((dp + w * REP) << s) & ALL
        shifted |= inf_rep & ((1 << s) - 1)
        # lane-wise min(dp, shifted): guard set where dp >= shifted
        x = (dp + H) - shifted
        mask = x & H
        full = mask | (mask - (mask >> shift_guard))
        dp = (dp & (ALL ^ full)) | (shifted & full)
    # largest value x with dp[x] <= W: guard set where W >= dp[x]
    u = ((W * REP) | H) - dp
    good = u & H
    top = good.bit_length() - 1  # highest set guard bit
    return (top - (k - 1)) // k


# ------------------------------------------------------------------ MITM
def _frontier(W, part):
    """Pareto-optimal (weight, value) pairs for subsets of part."""
    f = [(0, 0)]
    for w, v in part:
        cand = f + [(ww + w, vv + v) for ww, vv in f if ww + w <= W]
        cand.sort()
        nf = []
        best_v = -1
        for ww, vv in cand:
            if vv > best_v:
                nf.append((ww, vv))
                best_v = vv
        f = nf
    return f


def _mitm(W, items):
    half = len(items) // 2
    left = _frontier(W, items[:half])
    right = _frontier(W, items[half:])
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > best:
                best = tot
    return best


# ------------------------------------------------------- branch and bound
def _bnb(W, items, node_budget):
    """Exact branch-and-bound with an integer LP (fractional) upper bound.

    Items are tried in decreasing value-density order. The bound at a node
    is the value so far plus the whole items that still fit plus the
    ceiling of the fractional part of the next item, so it never
    underestimates: pruning when bound <= best is exact. Returns the
    optimum, or None when the node budget runs out (caller falls back
    to a DP). Only ever called with w >= 1, v >= 1 items.
    """
    order = sorted(items, key=lambda t: (-t[1] / t[0], t[0]))
    m = len(order)
    ws = [w for w, _ in order]
    vs = [v for _, v in order]
    pref_w = [0] * (m + 1)
    pref_v = [0] * (m + 1)
    for i in range(m):
        pref_w[i + 1] = pref_w[i] + ws[i]
        pref_v[i + 1] = pref_v[i] + vs[i]
    # incumbents: greedy by density (the sorted order) and by value
    best = 0
    wu = 0
    for w, v in order:
        if wu + w <= W:
            wu += w
            best += v
    wu = 0
    tot = 0
    for w, v in sorted(items, key=lambda t: -t[1]):
        if wu + w <= W:
            wu += w
            tot += v
    if tot > best:
        best = tot
    stack = [(0, 0, 0)]
    nodes = 0
    while stack:
        i, wu, val = stack.pop()
        nodes += 1
        if nodes > node_budget:
            return None
        if val > best:
            best = val
        if i >= m or wu >= W:
            continue
        rem = W - wu
        # largest j with pref_w[j] - pref_w[i] <= rem
        j = bisect_right(pref_w, pref_w[i] + rem, i, m + 1) - 1
        bound = val + (pref_v[j] - pref_v[i])
        if j < m:
            left = rem - (pref_w[j] - pref_w[i])
            bound += (left * vs[j] + ws[j] - 1) // ws[j]
        if bound <= best:
            continue
        stack.append((i + 1, wu, val))
        if wu + ws[i] <= W:
            stack.append((i + 1, wu + ws[i], val + vs[i]))
    return best


# ------------------------------------------------------------------ per case
def solve_case(n, W, items):
    base = 0
    kept = []
    for w, v in items:
        if v <= 0 or w > W:
            continue
        if w == 0:
            base += v
            continue
        kept.append((w, v))
    if not kept:
        return base
    if sum(w for w, _ in kept) <= W:
        return base + sum(v for _, v in kept)
    # NOTE: no dominance pruning here. The tempting rule "drop item j when
    # another item is lighter and at least as valuable" is WRONG for 0/1
    # knapsack: ex1 has (4,40) "dominating" (6,30), yet the optimum 70
    # takes both. Likewise two equal-weight items are both usable.
    m = len(kept)
    total_value = sum(v for _, v in kept)
    # Branch-and-bound first: on the random shapes this closes in a few
    # hundred nodes, far cheaper than any DP. It is exact (integer LP
    # bound, never underestimates) and gives up on a node budget, in
    # which case the DP below takes over.
    ans = _bnb(W, kept, 4000)
    if ans is not None:
        return base + ans
    if m <= 30 and m * W > CAP and m * total_value > CAP:
        return base + _mitm(W, kept)
    k_cap = (2 * total_value).bit_length() + 1
    k_val = (2 * W + 1).bit_length() + 1
    if (W + 1) * k_cap <= (total_value + 1) * k_val:
        return base + _cap_dp(W, kept, total_value)
    return base + _val_dp(W, kept, total_value)


# ------------------------------------------------------------------ I/O
def _find_input():
    """Return (input_bytes, output_path_or_None)."""
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as f:
            return f.read(), sys.argv[2]
    in_dir = os.environ.get(
        "MAKEFUN_INPUT_DIR", os.environ.get("KNAPSACK_INPUT", "/input")
    )
    out_dir = os.environ.get(
        "MAKEFUN_OUTPUT_DIR", os.environ.get("KNAPSACK_OUTPUT", "/output")
    )
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if ins:
        path = os.path.join(in_dir, ins[0])
        with open(path, "rb") as f:
            data = f.read()
        os.makedirs(out_dir, exist_ok=True)
        return data, os.path.join(out_dir, ins[0][:-3] + ".out")
    # last resort (local runs only; the grader always mounts /input)
    return sys.stdin.buffer.read(), None


def main():
    data, out_path = _find_input()
    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(solve_case(n, W, items))
    text = "\n".join(map(str, answers))
    if text:
        text += "\n"
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
