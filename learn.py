"""Fit directed surrogate risks and static rankers on source projects only."""

from collections import Counter, defaultdict
from functools import cache

import lightgbm as lgb
import numpy as np
from features import (
    SCENES,
    SEED,
    TRANSFER,
    Static,
    compact_rows,
    node_input,
    read,
    read_npz,
    seed,
)
from score import min_flags


def targets(co, v, i, j, scenario):
    ki = co[i, i]
    kj = co[j, j]
    cij = co[i, j]
    oi = v["obs_groups"][i]
    oj = v["obs_groups"][j]
    obs = v["co"]
    if scenario == "E1":
        vi = obs[oi, oi]
        vc = obs[oi, oj]
    else:
        vi = np.zeros_like(ki)
        vc = np.zeros_like(cij)
    both = (ki > 0) & (kj > 0)
    kh = ki - vi
    delta = (kh - (cij - vc)) / np.maximum(kh, 1)
    w = vi / np.maximum(ki, 1)
    q = (ki == 0) & (kj > 0)
    mass = np.stack((q, both * w, both * (1 - w), kj == 0), axis=-1)
    loss = np.where(kj == 0, 0, np.where(ki == 0, 1, 1 - cij / np.maximum(ki, 1)))
    return loss.astype("f"), mass.astype("f"), delta.astype("f"), (kh > 0)


def co_kills(bits, idx):
    if len(idx) == 0:
        return None
    pats, inv = compact_rows(bits, idx)
    freq = np.bincount(inv, minlength=len(pats))
    a = pats.astype("f")
    return np.rint((a.T * freq.astype("f")) @ a).astype(np.int32)


@cache
def samples(base, p, b, shared):
    """Draw 1,024 directed non-self pairs per view. Share samples across folds."""
    pub = base / "observed" / p / str(b)
    truth = base / "blind" / p / str(b)
    st = Static(pub, shared)
    meta = read(truth / "meta.json")
    n, N = meta["dev"], meta["total"]
    bits = np.load(truth / "bits.npy", mmap_mode="r")
    dev = co_kills(bits, np.arange(n))
    gen = co_kills(bits, np.arange(n, N))
    pools = {"E3dev": dev, "E1": dev, "E2": gen, "E3mix": gen if dev is None else dev + gen}
    groups = defaultdict(list)
    for v in read(pub / "views.json"):
        if v["scene"] == "E2" and v["view"] != "E2_PassDev":
            continue
        if not shared or v["scene"] == "E3mix":
            groups[v["scene"]].append(v["view"])
    pair = []
    nodes = []
    labels = {}
    # Retain the original source-row order for deterministic histogram training.
    for sc in SCENES if p in TRANSFER else groups:
        if sc not in groups:
            continue
        vs = groups[sc]
        co = pools[sc]
        root = min_flags(co).astype("f")
        omega = root / max(1, int(root.sum()))
        labels["E1" if sc == "E3dev" else sc] = root
        for ix, vn in enumerate(sorted(vs)):
            v = read_npz(pub / (vn + ".npz"))
            wt = 1 / (len(groups) * len(vs))
            wn = np.full(st.m, wt / st.m)
            if shared:
                nodes.append((st.nodes, omega, wn))
            else:
                nodes.append((node_input(st, v, sc, 1), node_input(st, v, sc, 0), omega, wn))
            if st.m < 2:
                continue
            # Keep the original pair-sampling seed namespace fixed across all folds.
            rg = np.random.default_rng(seed("m3_03", p, b, sc, ix, "pairs"))
            i = rg.integers(st.m, size=1024)
            j = rg.integers(st.m - 1, size=1024)
            j += j >= i
            loss, mass, delta, _ = targets(co, v, i, j, sc)
            pair.append(
                (st.features(v, i, j, sc), loss, mass, delta, omega[j], np.full(len(i), wt / len(i)))
            )

    def cat(rows):
        return tuple(np.concatenate(y) for y in zip(*rows)) if rows else None

    return cat(pair), cat(nodes), (st.nodes, labels), st.layout()


def tree_count(model):
    return 0 if isinstance(model[0], float) else model[0].num_trees()


def tree(x, y, w, cols, rounds=36):
    keep = np.flatnonzero(w > 0)
    if not len(keep):
        return 0.5, cols
    yy = y[keep]
    ww = w[keep]
    if np.ptp(yy) < 1e-8:
        return float(yy[0]), cols
    if not rounds:
        raise ValueError("Variable target but zero reference capacity")
    # Slice once, in row-major order, using only the nonzero-weight training fold.
    xx = np.ascontiguousarray(x[np.ix_(keep, cols)])
    params = {
        "objective": "cross_entropy",
        "verbosity": -1,
        "num_threads": 8,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 40,
        "learning_rate": 0.12,
        "seed": SEED,
        "force_col_wise": True,
        "deterministic": True,
    }
    d = lgb.Dataset(xx, label=yy, weight=ww / ww.mean(), free_raw_data=True)
    return lgb.train(params, d, num_boost_round=rounds), cols


def fit(base, ids, shared=False):
    """Weight projects equally, then defects and scenarios within each project."""
    cnt = Counter(p for p, b in ids)
    rows = []
    nodes = []
    pools = []
    for p, b in ids:
        z, n, labels, layout = samples(base, p, b, shared)
        den = len(cnt) * cnt[p]
        if z:
            rows.append((*z[:-1], z[-1] / den))
        nodes.append((*n[:-1], n[-1] / den))
        pools.append((p, *labels))
    if not rows:
        raise ValueError("Prepare source Major projects before fitting.")
    X, L, A, D, W, T = map(np.concatenate, zip(*rows))
    N = list(map(np.concatenate, zip(*nodes)))
    NW, NT = N[-2:]
    head = {}
    node = {}
    line = {}
    for e in (0,) if shared else (1, 0):
        nn = N[0] if shared or e == 1 else N[1]
        node[e] = tree(nn, NW, NT, list(range(nn.shape[1])))
        if shared:
            cols = layout["ni"] + layout["nj"] + layout["pair"][12:]
        else:
            cols = [
                c for name, idx in layout.items() if e or name not in ("ei", "ej", "ecos") for c in idx
            ]
        for kind in ("root", "unif"):
            w = T * W if kind == "root" else T
            pref = f"{kind}-{e}/"
            # Conditional probabilities factor the expected directed loss.
            for key, y, ww in [
                ("kill", 1 - A[:, 3], w),
                ("rep", A[:, 0], w * (1 - A[:, 3])),
                ("vis", A[:, 1] / np.maximum(1e-10, A[:, 1] + A[:, 2]), w * (A[:, 1] + A[:, 2])),
                ("delta", D, w * A[:, 2]),
            ]:
                if kind == "root" and key == "kill":
                    continue
                if shared and key == "vis":
                    continue
                head[pref + key] = tree(X, y, ww, cols)
        if e == 1 or shared:
            head["direct"] = tree(X, W * L, T, cols)
            fields = ["rep", "delta"] if shared else ["rep", "vis", "delta"]
            rounds = sum(tree_count(head[f"root-{e}/" + key]) for key in fields)
            head["conditional"] = tree(X, L, T * W, cols, rounds or 36)
    for sc in ("E3mix", "pooled") if shared else ("E1", "E2", "E3mix", "pooled"):
        sets = [
            (p, x, np.mean(list(yy.values()), axis=0) if sc == "pooled" else yy[sc])
            for p, x, yy in pools
            if sc == "pooled" or sc in yy
        ]
        if not sets:
            continue
        ns = Counter(p for p, x, y in sets)
        x = np.concatenate([x for p, x, y in sets])
        y = np.concatenate([y for p, x, y in sets])
        ww = np.concatenate([np.full(len(y), 1 / (len(ns) * ns[p] * len(y))) for p, x, y in sets])
        line[sc] = tree(x, y, ww, list(range(x.shape[1])))
    norm = None
    if shared:
        # Source-fold only. Defects and projects receive equal mass.
        vals = np.vstack([x for p, x, y in pools])
        vw = np.concatenate([np.full(len(x), 1 / (len(cnt) * cnt[p] * len(x))) for p, x, y in pools])
        mean = np.average(vals, axis=0, weights=vw)
        sd = np.sqrt(np.average((vals - mean) ** 2, axis=0, weights=vw))
        norm = (mean, np.where(sd > 1e-8, sd, 1))

    return head, node, line, layout, norm
