"""SurroSel, SurroSel-0 and comparison methods on an observed view."""

import heapq
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from features import dyn_scores, node_input, seed
from numba import njit
from scipy.stats import binom

BASELINES = (
    "Random-20",
    "Random-Line",
    "Static-FL",
    "TopK-DynSub",
    "LinePool-DynSub",
    "DMSG-Raw",
    "TopK-StaticML(pool)",
    "TopK-StaticML(pooled)",
    "LinePool-StaticML(pool)",
    "LinePool-StaticML(pooled)",
)
CONTROLS = ("Joint", "Joint-S", "RootWeighted-0", "Direct-Root", "Direct-Cond", "LinePool(same pi)")
METHODS = ("SurroSel", "SurroSel-0", "SurroSel-S") + BASELINES + CONTROLS
UNTRAINED = {"SurroSel-0", "Random-20", "Random-Line", "TopK-DynSub", "LinePool-DynSub", "DMSG-Raw"}


def predict(model, x):
    booster, cols = model
    if isinstance(booster, float):
        return np.full(len(x), booster, dtype="f")
    return booster.predict(x[:, cols], num_threads=4).astype("f")


def dmsg(v, K):
    score, sub, g, mult = dyn_scores(v)
    k = v["co"].diagonal()
    root = (k > 0) & ~((sub & (k[:, None] < k)).any(axis=0))
    left = mult.copy()
    chosen = []
    allowed = root.copy()
    rep = np.full(len(k), len(g), int)
    np.minimum.at(rep, g, np.arange(len(g)))
    while np.any(allowed) and len(chosen) < K:
        gain = sub @ left
        gain[~allowed] = -1
        best = np.flatnonzero(gain == gain.max())
        h = best[np.argmin(rep[best])]
        chosen.append(int(rep[h]))
        allowed[h] = False
        left[sub[h]] = 0
    remaining = np.setdiff1d(np.arange(len(g)), chosen)
    # Remaining covered/uncovered ties are deterministic, with nonempty signatures first.
    order = np.lexsort(
        (
            remaining,
            -score[remaining],
            -(k[g[remaining]] > 0).astype(int),
            -(left[g[remaining]] > 0).astype(int),
        )
    )
    return np.array(chosen + remaining[order].tolist())[:K]


def groups(st, v):
    g = v["obs_groups"]
    pairs = {}
    ids = []
    inv = []
    for i in range(st.m):
        # Equal rows have identical directed pair features in every off-diagonal comparison.
        emb = st.unit[i] if st.unit is not None else st.cos[i]
        key = (
            st.host[i],
            st.classes[i],
            st.known[i],
            st.lines[i],
            st.ops[i],
            st.anchor[i],
            g[i],
            st.nodes[i].tobytes(),
            st.code[i].tobytes(),
            emb.tobytes(),
        )
        h = pairs.get(key)
        if h is None:
            h = len(ids)
            pairs[key] = h
            ids.append(i)
        inv.append(h)
    return np.array(ids), np.asarray(inv, dtype="i")


@njit(nogil=True, cache=True)
def marginal(r, h, best, remaining):
    total = 0.0
    for t in range(len(remaining)):
        d = best[t] - r[h, t]
        if d > 0:
            total += remaining[t] * d
    # One selected mutant covers itself at zero cost, even in a group of twins.
    return total + min(best[h], r[h, h])


@njit(nogil=True, cache=True)
def compressed_greedy(r, order, starts, count, k):
    g = len(count)
    best = np.ones(g, np.float64)
    remaining = count.copy()
    cursor = starts.copy()
    queue = [(-marginal(r, h, best, remaining), order[cursor[h]], h, 0) for h in range(g)]
    heapq.heapify(queue)
    sel = np.empty(k, np.int32)
    for step in range(k):
        while True:
            negative, _, h, stamp = heapq.heappop(queue)
            if stamp == step:
                sel[step] = order[cursor[h]]
                cursor[h] += 1
                remaining[h] -= 1
                for t in range(g):
                    best[t] = min(best[t], r[h, t])
                if remaining[h]:
                    heapq.heappush(queue, (negative, order[cursor[h]], h, step))
                break
            heapq.heappush(queue, (-marginal(r, h, best, remaining), order[cursor[h]], h, step))
    return sel


def geo(v, st, ix, sc, out=None):
    """Analytic risk with smoothed kill rates and within-method distance coupling."""
    k = v["co"].diagonal()[v["obs_groups"][ix]]
    n = int(v["n"])
    mu = (k + 0.5) / (n + 1)
    h = 4 * n if sc == "E1" else 500
    ko = k if sc == "E1" else np.zeros_like(k)
    p0 = (1 - mu) ** h
    g = v["obs_groups"][ix]
    inv = {}
    # Compare integer method IDs to avoid copying long descriptors for each ordered row.
    host = np.unique(st.host[ix], return_inverse=True)[1].ravel()
    lines = st.lines[ix]
    located = (st.known[ix] & (lines > 0)) if st.external_positions else np.ones(len(ix), bool)
    if out is None:
        out = np.empty((len(ix), len(ix)), np.float32)
    for ii in range(len(ix)):
        dist = np.where((host == host[ii]) & located & located[ii], np.abs(lines - lines[ii]), np.inf)
        c = 1 / (2 + dist)
        t = (1 - c) * (1 - mu) + c * (1 - np.minimum(mu[ii], mu) / mu[ii])
        if ko[ii]:
            cnt = int(k[ii])
            if cnt not in inv:
                y = np.arange(h + 1)
                inv[cnt] = np.sum(binom.pmf(y, h, mu[ii]) / (cnt + y))
            s = t + (k[ii] - v["co"][g[ii], g] - ko[ii] * t) * inv[cnt]
        else:
            s = p0[ii] + (1 - p0[ii]) * t
        out[ii] = np.clip(s - p0 * (ko == 0), 0, 1)
    return out


def rows_for_lines(st):
    d = {}
    for i, (name, line) in enumerate(zip(st.classes, st.lines)):
        key = (name.split("$")[0], int(line)) if line > 0 else ("unlocated", int(st.ids[i]))
        d.setdefault(key, []).append(i)
    return list(d.values())


def scored_lines(st, buckets, score):
    bs = [sorted(a, key=lambda i: (-float(score[i]), int(st.ids[i]))) for a in buckets]
    bs.sort(key=lambda a: (-float(score[a[0]]), int(st.ids[a[0]])))
    return roundrobin(bs)


def roundrobin(bs):
    return np.fromiter(
        (a[r] for r in range(max(map(len, bs))) for a in bs if r < len(a)), dtype=np.int32
    )


def assign_groups(R, S, inv):
    # Lowest ID breaks ties, except that selected mutants always represent themselves.
    ss = np.sort(S)
    represented, first = np.unique(inv[ss], return_index=True)
    order = np.argsort(first)
    src = ss[first[order]]
    h = represented[order]
    n = R.shape[1]
    leaders = np.empty(n, np.int32)
    for a in range(0, n, 1024):
        leaders[a : a + 1024] = src[np.argmin(R[h, a : a + 1024], axis=0)]
    out = leaders[inv]
    out[S] = S
    return out


def learned_costs(st, v, sc, ix, model, eta, method, out):
    """Fill one cost matrix in blocks. Group diagonals represent distinct twins."""
    heads, _, _, layout, norm = model
    n = len(ix)
    shared = st.shared
    e = 0 if shared or method in ("SurroSel-S", "Joint-S") else 1
    weighted = method in ("Joint", "Joint-S")
    prefix = ("root" if weighted else "unif") + f"-{e}/"
    if method == "Static-FL" and shared:
        mean, sd = norm
        u = ((st.nodes[ix] - mean) / sd).astype("f")
        scale = max(1.0, 2 * float(np.linalg.norm(u, axis=1).max()))
    for start in range(0, n * n, 49152):
        flat = np.arange(start, min(n * n, start + 49152))
        i, j = flat // n, flat % n
        dest = out.reshape(-1)[start : start + len(flat)]
        if method == "Static-FL":
            if shared:
                dest[:] = np.linalg.norm(u[i] - u[j], axis=1) / scale
            else:
                dest[:] = np.clip((1 - st.cos[ix[i], ix[j]].astype("f")) / 2, 0, 1)
            continue
        x = st.features(v, ix[i], ix[j], sc)
        if method == "Direct-Root":
            dest[:] = predict(heads["direct"], x)
        elif method == "Direct-Cond":
            dest[:] = predict(heads["conditional"], x) * eta[e][ix[j]]
        else:
            obs = x[:, layout["pd"][0]]
            s = np.ones_like(obs) if weighted else predict(heads[prefix + "kill"], x)
            q = predict(heads[prefix + "rep"], x)
            w = np.zeros_like(obs)
            if sc == "E1":
                # Only in E1 are observed tests a subset of the target pool.
                ki = x[:, layout["di"][1]] > 0
                kj = x[:, layout["dj"][1]] > 0
                s[kj] = 1
                q[ki] = 0
                w = predict(heads[prefix + "vis"], x)
                w[~ki] = 0
            delta = predict(heads[prefix + "delta"], x)
            risk = s * (q + (1 - q) * (w * obs + (1 - w) * delta))
            dest[:] = risk * eta[e][ix[j]] if weighted else risk
        if not np.isfinite(dest).all():
            raise ValueError("Non-finite pair scores")


def select(st, v, scene, model, project, bug, view, budgets, methods, scratch=None):
    """Yield method, budget %, draw, selection, native and common assignments.

    Candidate indices follow increasing mutant ID. All budgets use prefixes of one
    ordering. The common assignment always uses SurroSel-0.
    """
    methods = list(dict.fromkeys(methods))
    if scene.startswith("E3"):
        methods = [m for m in methods if m not in ("TopK-DynSub", "LinePool-DynSub", "DMSG-Raw")]
    if st.shared:
        methods = [m for m in methods if m not in ("SurroSel-S", "Joint-S")]
    if not methods:
        return
    n = st.m
    ix, inv = groups(st, v)
    mult = np.bincount(inv)
    starts = np.r_[0, np.cumsum(mult)[:-1]]
    order = np.argsort(inv, kind="stable")
    kmax = max(1, n * max(budgets) // 100)
    buckets = rows_for_lines(st)
    seq = {}
    if model is not None:
        _, node, line, layout, _ = model
        if st.layout() != layout:
            raise ValueError("Mismatched training and prediction features")
        eta = {
            e: predict(m, st.nodes if st.shared else node_input(st, v, scene, e))
            for e, m in node.items()
        }
        er = eta[0 if st.shared else 1]
        if "LinePool(same pi)" in methods:
            seq["LinePool(same pi)"] = scored_lines(st, buckets, er)
        for mode in ("pool", "pooled"):
            top, pool = f"TopK-StaticML({mode})", f"LinePool-StaticML({mode})"
            if not {top, pool}.intersection(methods):
                continue
            key = ("E1" if scene == "E3dev" else scene) if mode == "pool" else mode
            score = predict(line[key], st.nodes)
            seq[pool] = scored_lines(st, buckets, score)
            seq[top] = np.lexsort((st.ids, -score))
    if "DMSG-Raw" in methods:
        seq["DMSG-Raw"] = dmsg(v, kmax)
    if {"LinePool-DynSub", "TopK-DynSub"}.intersection(methods):
        dyn = dyn_scores(v)[0]
        seq["TopK-DynSub"] = np.lexsort((st.ids, -dyn))
        seq["LinePool-DynSub"] = scored_lines(st, buckets, dyn)
    with TemporaryDirectory(dir=scratch) as tmp:
        # Keep at most two dense costs, spilling large matrices to scratch space.
        def allocate(name):
            shape = (len(ix), len(ix))
            if len(ix) > 8000:
                return np.memmap(Path(tmp) / name, mode="w+", dtype="f", shape=shape)
            return np.empty(shape, dtype="f")

        r0 = allocate("analytic")
        work = None
        try:
            geo(v, st, ix, scene, r0)
            for method in methods:
                matrix = r0
                random = method in ("Random-20", "Random-Line")
                if method not in seq and not random:
                    if method != "SurroSel-0":
                        if work is None:
                            work = allocate("pair")
                        if method == "RootWeighted-0":
                            np.multiply(r0, er[ix], out=work)
                        else:
                            learned_costs(st, v, scene, ix, model, eta, method, work)
                        matrix = work
                    seq[method] = compressed_greedy(matrix, order, starts, mult, kmax)
                for rep in range(20 if random else 1):
                    if method == "Random-20":
                        ordering = np.random.default_rng(
                            seed(project, bug, view, "random", rep)
                        ).permutation(n)
                    elif method == "Random-Line":
                        rg = np.random.default_rng(seed(project, bug, view, "random-line", rep))
                        ordering = roundrobin(
                            [rg.permutation(buckets[q]) for q in rg.permutation(len(buckets))]
                        )
                    else:
                        ordering = seq[method]
                    for pct in budgets:
                        selected = np.asarray(ordering[: max(1, pct * n // 100)], np.int32)
                        common = assign_groups(r0, selected, inv)
                        native = common if matrix is r0 else assign_groups(matrix, selected, inv)
                        yield method, pct, rep, selected, native, common
        finally:
            for arr in (r0, work):
                if isinstance(arr, np.memmap):
                    arr._mmap.close()
