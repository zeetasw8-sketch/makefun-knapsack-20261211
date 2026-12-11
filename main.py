# 0/1 Knapsack Blitz solver.
#
# Exact per-case dispatch: all-fit shortcut, SWAR packed-field DP over
# capacities, SWAR packed-field DP over values (min weight per value),
# and meet-in-the-middle for small item counts with large numbers.
# SWAR fields carry one guard bit so a whole DP row updates with a
# handful of big-integer operations instead of a Python loop per cell.
import os
from bisect import bisect_right

_TR = bytes.maketrans(b" \t\r\n", b",,,,")
try:
    from _json import make_scanner as _make_scanner

    class _Ctx:
        object_hook = None
        parse_int = int
        parse_float = int
        parse_constant = int
        strict = True
        object_pairs_hook = None
        memo = {}

    _scan = _make_scanner(_Ctx())
except Exception:
    _scan = None


def _parse(data):
    if _scan is not None:
        try:
            return _scan((b"[" + data.translate(_TR).strip(b",") + b"]").decode(), 0)[0]
        except Exception:
            pass
    return list(map(int, data.split()))


def _swar_cap(items, W, tv, cache):
    # Field for capacity c sits at position W - c, so taking an item
    # shifts the row right and overflow falls off the end: no mask.
    # Field width f holds any total up to tv plus a guard bit on top.
    f = tv.bit_length() + 1
    key = (W << 6) | f
    got = cache.get(key)
    if got is None:
        mask = (1 << ((W + 1) * f)) - 1
        rep = mask // ((1 << f) - 1)
        got = (rep, rep << (f - 1))
        cache[key] = got
    rep, guard = got
    sh = f - 1
    dp = 0
    for w, v in items:
        cand = (dp + v * rep) >> (w * f)
        m = (dp + guard - cand) & guard
        dp = cand ^ ((dp ^ cand) & (m - (m >> sh)))
    return dp & ((1 << f) - 1)


def _swar_val(items, W, tv):
    # dp field x = least weight achieving value x, capped at W + 1.
    # Field width is a multiple of 8 so the row reads back as bytes.
    maxw = max(w for w, v in items)
    f = ((W + 1 + maxw).bit_length() + 8) // 8 * 8
    mask = (1 << ((tv + 1) * f)) - 1
    rep = mask // ((1 << f) - 1)
    guard = rep << (f - 1)
    inf = W + 1
    dp = inf * (rep - 1)
    low = {}
    sh = f - 1
    for w, v in items:
        pat = low.get(v)
        if pat is None:
            pat = inf * (((1 << (v * f)) - 1) // ((1 << f) - 1)) if v else 0
            low[v] = pat
        cand = (((dp + w * rep) << (v * f)) | pat) & mask
        m = (cand + guard - dp) & guard
        dp = cand ^ ((dp ^ cand) & (m - (m >> sh)))
    raw = dp.to_bytes((tv + 1) * (f // 8), "little")
    step = f // 8
    for x in range(tv, -1, -1):
        if int.from_bytes(raw[x * step:(x + 1) * step], "little") <= W:
            return x
    return 0


def _mitm(items, W):
    n = len(items)
    half = n // 2
    # Encode a subset as one int: weight in the high bits, value low.
    vb = sum(v for w, v in items).bit_length() + 1
    a = [0]
    for w, v in items[:half]:
        k = (w << vb) | v
        a += [x + k for x in a]
    b = [0]
    for w, v in items[half:]:
        k = (w << vb) | v
        b += [x + k for x in b]
    b.sort()
    bw = []
    bv = []
    best = -1
    vmask = (1 << vb) - 1
    for k in b:
        w = k >> vb
        if w > W:
            break
        v = k & vmask
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for k in a:
        w = k >> vb
        if w <= W:
            cand = (k & vmask) + bv[bisect_right(bw, W - w) - 1]
            if cand > ans:
                ans = cand
    return ans


def _prune_cap(items, W):
    # At most W // w items of weight w can be taken; keep the best.
    buckets = [[] for _ in range(W + 1)]
    for w, v in items:
        buckets[w].append(v)
    kept = []
    for w in range(1, W + 1):
        vs = buckets[w]
        if vs:
            vs.sort(reverse=True)
            del vs[W // w:]
            kept += [(w, v) for v in vs]
    return kept


def _prune_val(items, W):
    # Of value v only the lightest items can matter, and only while
    # their cumulative weight still fits.
    groups = {}
    for w, v in items:
        groups.setdefault(v, []).append(w)
    kept = []
    for v, ws in groups.items():
        ws.sort()
        total = 0
        for w in ws:
            total += w
            if total > W:
                break
            kept.append((w, v))
    return kept


def _core_reduce(items, W):
    # Lagrangian fixing around the fractional break item.  For any
    # lambda, lambda*W + sum of positive (v - lambda*w) bounds every
    # feasible value; an item whose |v - lambda*w| beats the gap to a
    # greedy lower bound has the same status in every optimal set.
    # Float densities only choose lambda and the greedy order; the
    # gap and the fixing test are exact integer arithmetic.
    order = [(v / w, w, v) for w, v in items]
    order.sort(reverse=True)
    cw = 0
    wb = vb = None
    for _, w, v in order:
        if cw + w <= W:
            cw += w
        else:
            wb, vb = w, v
            break
    if wb is None:
        return None
    lb = 0
    rw = W
    best_single = 0
    for _, w, v in order:
        if v > best_single:
            best_single = v
        if w <= rw:
            rw -= w
            lb += v
    if best_single > lb:
        lb = best_single
    diffs = [v * wb - vb * w for w, v in items]
    gap = vb * W - lb * wb + sum(d for d in diffs if d > 0)
    fixed_v = 0
    fixed_w = 0
    core = []
    for (w, v), d in zip(items, diffs):
        if d > gap:
            fixed_w += w
            fixed_v += v
        elif d >= -gap:
            core.append((w, v))
    if fixed_w > W:
        return None
    return fixed_v, core, W - fixed_w


def solve_bytes(data):
    nums = _parse(data)
    if not nums:
        return []
    t = nums[0]
    idx = 1
    out = []
    cache = {}
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        end = idx + 2 * n
        if n == 0 or W == 0:
            out.append("0")
            idx = end
            continue
        ws = nums[idx:end:2]
        vs = nums[idx + 1:end:2]
        idx = end
        maxw = max(ws)
        sumw = sum(ws)
        if maxw <= W and sumw <= W:
            out.append(str(sum(vs)))
            continue
        if maxw <= W and min(vs) > 0:
            items = list(zip(ws, vs))
            tw = sumw
            tv = sum(vs)
        else:
            items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
            if not items:
                out.append("0")
                continue
            tw = 0
            tv = 0
            for w, v in items:
                tw += w
                tv += v
        if tw <= W:
            out.append(str(tv))
            continue
        if len(items) < 24 and (W + 1) * (tv.bit_length() + 1) <= 60000:
            out.append(str(_swar_cap(items, W, tv, cache)))
            continue
        n = len(items)
        if n > 300 and W <= 4000:
            items = _prune_cap(items, W)
            n = len(items)
            tv = sum(v for w, v in items)
        base = 0
        if n >= 24:
            reduced = _core_reduce(items, W)
            if reduced is not None:
                base, items, W = reduced
                if not items:
                    out.append(str(base))
                    continue
                # Core items heavier than the remaining room are dead.
                items = [(w, v) for w, v in items if w <= W]
                if not items:
                    out.append(str(base))
                    continue
                n = len(items)
                tv = sum(v for w, v in items)
                if sum(w for w, v in items) <= W:
                    out.append(str(base + tv))
                    continue
        cap_score = n * (40 + (W + 1) * (tv.bit_length() + 1) // 30)
        val_f = W.bit_length() + 48
        val_score = n * (40 + (tv + 1) * val_f // 30)
        if n <= 34:
            mitm_score = (1 << (n // 2)) * 6
            if mitm_score <= cap_score and mitm_score <= val_score:
                out.append(str(base + _mitm(items, W)))
                continue
        if cap_score <= val_score:
            out.append(str(base + _swar_cap(items, W, tv, cache)))
        else:
            if n > 200:
                items = _prune_val(items, W)
                tv = sum(v for w, v in items)
            out.append(str(base + _swar_val(items, W, tv)))
    return out


def main():
    names = os.listdir("/input")
    name = names[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    out = solve_bytes(data)
    target = "/output/" + (name[:-3] + ".out" if name.endswith(".in") else name + ".out")
    with open(target, "w") as fh:
        fh.write("\n".join(out))
        if out:
            fh.write("\n")


if __name__ == "__main__":
    main()
