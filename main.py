import os

# Pair-incidence masks, built lazily once per process.
# _PM[i] has one bit for every unordered pair {i, j} (i <= j, j < 64),
# so the bitwise AND of _PM-style masks over elements keeps exactly the
# subset pairs that cover all of those elements.
_PM = None


def _pair_masks():
    global _PM
    pm = [0] * 64
    idx = 0
    for j in range(64):
        pj = 0
        for i in range(j + 1):
            bit = 1 << idx
            idx += 1
            pm[i] |= bit
            pj |= bit
        pm[j] |= pj
    _PM = pm
    return pm


def solve_one(U, raw):
    full = (1 << U) - 1
    masks = []
    seen = set()
    union = 0
    freq = [0] * U
    for m in raw:
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
            union |= m
            while m:
                b = m & -m
                freq[b.bit_length() - 1] += 1
                m ^= b
    if union != full:
        return -1
    if full in seen:
        return 1

    # Renumber elements: rarest element gets the highest bit, so the
    # rarest uncovered element is always bit_length(uncovered) - 1.
    order = sorted(range(U), key=freq.__getitem__)  # rarest first
    trans = [0] * U
    for rank, e in enumerate(order):
        trans[e] = 1 << (U - 1 - rank)
    rmasks = []
    for m in masks:
        nm = 0
        while m:
            b = m & -m
            nm |= trans[b.bit_length() - 1]
            m ^= b
        rmasks.append(nm)
    masks = rmasks
    masks.sort(key=int.bit_count, reverse=True)
    M = len(masks)

    # Per-element structures, in the renumbered space.
    cand = [[] for _ in range(U)]   # subset indices covering e, largest first
    cmask = [0] * U                 # bitmask of subset indices covering e
    neigh = [0] * U                 # union of subsets covering e
    for i, m in enumerate(masks):
        bit_i = 1 << i
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            cand[e].append(i)
            cmask[e] |= bit_i
            neigh[e] |= m
            mm ^= b

    # Element dominance: if every subset covering a also covers b
    # (cmask[a] subset of cmask[b]), covering a covers b, so b can be
    # dropped from the universe.  b is in the intersection of the
    # subsets covering a exactly when that holds.
    dominated_el = 0
    for a in range(U - 1, -1, -1):  # rarest (highest bit) first
        inter = full
        for i in cand[a]:
            inter &= masks[i]
            if inter == (1 << a):
                break
        inter &= ~(1 << a)
        ca = cmask[a]
        while inter:
            b = inter & -inter
            e = b.bit_length() - 1
            ce = cmask[e]
            if ca != ce or a > e:
                dominated_el |= b
            inter ^= b
    target = full & ~dominated_el
    if target == 0:
        return 1
    for m in masks:
        if m & target == target:
            return 1

    # Subset dominance: subset i is useless if some other subset covers
    # every (non-dominated) element of i, i.e. the intersection of
    # cmask[e] over those elements contains another subset.
    active = []
    dead = [False] * M
    seen_target = set()
    alive_mask = 0
    for i, m in enumerate(masks):
        mm = m & target
        if not mm or mm in seen_target:
            dead[i] = True
        else:
            seen_target.add(mm)
            alive_mask |= 1 << i
    for i, m in enumerate(masks):
        if dead[i]:
            continue
        mm = m & target
        inter = alive_mask
        while mm:
            b = mm & -mm
            inter &= cmask[b.bit_length() - 1]
            mm ^= b
            if inter == (1 << i):
                break
        if inter & ~(1 << i):
            dead[i] = True
        else:
            active.append(m)
    if any(dead):
        cand = [[i for i in c if not dead[i]] for c in cand]
    # Prefix capacities: sums of the largest target gains.
    prefix = [0]
    for g in sorted(((m & target).bit_count() for m in active), reverse=True):
        prefix.append(prefix[-1] + g)
    tpop = target.bit_count()

    # Greedy upper bound, then reverse deletion.
    unc = target
    chosen = []
    while unc:
        best = 0
        best_gain = -1
        for m in active:
            g = (m & unc).bit_count()
            if g > best_gain:
                best_gain = g
                best = m
        chosen.append(best)
        unc &= ~best
    ub = len(chosen)
    if ub > 1:
        for idx in range(ub - 1, -1, -1):
            rest = 0
            for j, m in enumerate(chosen):
                if j != idx:
                    rest |= m
            if rest & target == target:
                chosen.pop(idx)
                ub -= 1
                if ub == 1:
                    break
    if ub == 1:
        return 1

    # Lower bounds: capacity and a packing of elements no two of which
    # share a subset (rarest first, remove its neighbourhood, repeat).
    lb = 1
    while prefix[lb] < tpop:
        lb += 1
    pack = 0
    u = full
    while u:
        e = u.bit_length() - 1
        pack += 1
        u &= ~neigh[e]
    if pack > lb:
        lb = pack
    if lb >= ub:
        return ub

    # Lazy per-element pair masks: pe[e] = OR of _PM[i] over active
    # subsets i covering e.  AND of pe[e] over uncovered e is nonzero
    # iff two subsets cover the uncovered set.
    pe = [None] * U
    pm = None

    def pair_mask(e):
        nonlocal pm
        v = pe[e]
        if v is None:
            if pm is None:
                pm = _PM if _PM is not None else _pair_masks()
            v = 0
            for i in cand[e]:
                v |= pm[i]
            pe[e] = v
        return v

    failed = {}  # uncovered mask -> largest budget proven infeasible

    def dfs(unc, budget, cand=cand, masks=masks, neigh=neigh, prefix=prefix,
            failed=failed, pe=pe, cmask=cmask, pair_mask=pair_mask):
        if not unc:
            return True
        if budget == 1:
            inter = (1 << M) - 1
            u = unc
            while u:
                e = u.bit_length() - 1
                inter &= cmask[e]
                if not inter:
                    return False
                u ^= 1 << e
            return True
        if budget == 2:
            inter = None
            u = unc
            while u:
                e = u.bit_length() - 1
                v = pe[e] or pair_mask(e)
                inter = v if inter is None else inter & v
                if not inter:
                    return False
                u ^= 1 << e
            return True
        pop = unc.bit_count()
        if budget >= pop:
            return True
        if prefix[budget] < pop:
            return False
        prev = failed.get(unc, 0)
        if budget <= prev:
            return False
        # Packing lower bound.
        cnt = 0
        u = unc
        while u:
            e = u.bit_length() - 1
            cnt += 1
            if cnt > budget:
                if budget > prev:
                    failed[unc] = budget
                return False
            u &= ~neigh[e]
        pivot = unc.bit_length() - 1
        if budget == 3:
            # Residual outside the pivot neighbourhood must be covered
            # by the final pair no matter which pivot subset is taken;
            # intersect those pair masks once and share the result.
            rest = unc & ~neigh[pivot]
            shared = None
            u = rest
            while u:
                e = u.bit_length() - 1
                v = pe[e] or pair_mask(e)
                shared = v if shared is None else shared & v
                if not shared:
                    failed[unc] = budget
                    return False
                u ^= 1 << e
            for i in cand[pivot]:
                extra = unc & ~masks[i] & neigh[pivot]
                inter = shared
                u = extra
                ok = True
                while u:
                    e = u.bit_length() - 1
                    v = pe[e] or pair_mask(e)
                    inter = v if inter is None else inter & v
                    if not inter:
                        ok = False
                        break
                    u ^= 1 << e
                if ok:
                    return True
            failed[unc] = budget
            return False
        # General branch: pivot on rarest uncovered element,
        # candidates in static largest-first order.
        nb = budget - 1
        for i in cand[pivot]:
            if dfs(unc & ~masks[i], nb):
                return True
        if budget > prev:
            failed[unc] = budget
        return False

    for k in range(lb, ub):
        if dfs(target, k):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0] if nums else 0
    pos = 1
    answers = []
    for _ in range(t):
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        raw = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for _ in range(k):
                m |= 1 << nums[pos]
                pos += 1
            raw.append(m)
        answers.append(str(solve_one(U, raw)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
