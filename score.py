"""Score fixed mutant selections and assignments. No label enters the selector."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from features import compact_rows, read, seed
from numba import njit


def cerebro_root_ids(path):
    with path.open(encoding="utf8") as stream:
        field = json.load(stream)["subsume"]
    if len(field) != 2 or not isinstance(field[1], list):
        raise ValueError(f"Unrecognized Cerebro label field in {path.name}")
    result = set()
    for cluster in field[1]:
        if not isinstance(cluster, list):
            raise TypeError(f"Unrecognized Cerebro cluster in {path.name}")
        for value in cluster:
            if type(value) not in (int, str):
                raise ValueError(f"Unrecognized Cerebro mutant ID in {path.name}")
            if value != "":
                result.add(int(str(value).rsplit(":", 1)[-1]))
    return result


def pack(a):
    b = np.packbits(a, axis=-1, bitorder="little")
    pad = (-b.shape[-1]) % 8
    if pad:
        b = np.pad(b, [(0, 0)] * (b.ndim - 1) + [(0, pad)])
    return np.ascontiguousarray(b).view(np.uint64)


def min_flags(co):
    k = co.diagonal()
    return (k > 0) & ~np.any((k[:, None] > 0) & (k[:, None] < k) & (co == k[:, None]), axis=0)


@njit(cache=True, nogil=True)
def trial_scores(S, priority, picks, triggered, patterns, roots, nroots):
    found = 0
    root_sum = 0
    for t in range(len(priority)):
        killed = np.zeros(patterns.shape[1], np.uint64)
        order = np.argsort(priority[t, S])
        did = False
        for z in order:
            i = S[z]
            r = picks[t, i]
            if r < 0 or ((killed[i // 64] >> np.uint64(i % 64)) & np.uint64(1)):
                continue
            if triggered[t, i]:
                did = True
            for k in range(len(killed)):
                killed[k] |= patterns[r, k]
        found += int(did)
        for k in range(len(roots)):
            v = killed[k] & roots[k]
            while v:
                v &= v - np.uint64(1)
                root_sum += 1
    return found / len(priority), root_sum / (len(priority) * nroots) if nroots else np.nan


def compact_pool(bits, ix, tr):
    if len(ix) == 0:
        return None
    pat, inv = compact_rows(bits, ix)
    return pat, np.bincount(inv, minlength=len(pat)), np.bincount(inv[tr[ix]], minlength=len(pat))


def join_pool(x, y):
    if x is None:
        return y
    if y is None:
        return x
    return tuple(np.concatenate([a, b]) for a, b in zip(x, y))


class Evaluation:
    def __init__(self, z, sd):
        rows, mult, tr = z
        rows = np.ascontiguousarray(rows)
        b = np.ascontiguousarray(np.packbits(rows.T, axis=1))
        _, one, g = np.unique(
            b.view(np.dtype((np.void, b.shape[1]))), return_index=True, return_inverse=True
        )
        self.g = g.ravel()
        x = rows[:, one].astype("f")
        self.co = np.rint((x.T * mult.astype("f")) @ x).astype("i")
        roots = min_flags(self.co)[self.g]
        self.roots = np.flatnonzero(roots)
        m = rows.shape[1]
        rr = np.random.default_rng(sd)
        nr = 100
        self.priority = rr.random((nr, m))
        self.picks = np.full((nr, m), -1, np.int32)
        self.trig = np.zeros((nr, m), bool)
        yes = {}
        freqs = {}
        for j, k in enumerate(self.g):
            if k not in yes:
                ids = np.flatnonzero(x[:, k])
                yes[k] = ids
                freqs[k] = mult[ids].cumsum()
            ids = yes[k]
            if not len(ids):
                continue
            freq = freqs[k]
            draw = rr.integers(freq[-1], size=nr)
            pos = freq.searchsorted(draw, side="right")
            self.picks[:, j] = ids[pos]
            self.trig[:, j] = (freq[pos] - draw) <= tr[ids[pos]]
        self.patterns = pack(rows)
        self.nroots = len(self.roots)
        self.root_mask = pack(roots)
        self.memo = {}

    def losses(self, a, js):
        if not len(js):
            return np.nan
        h = self.g[a[js]]
        j = self.g[js]
        k = self.co.diagonal()
        return float(np.where(k[j] == 0, 0.0, 1.0 - self.co[h, j] / np.maximum(1, k[h])).mean())

    def result(self, S):
        s = np.sort(S)
        k = s.tobytes()
        if k not in self.memo:
            self.memo[k] = trial_scores(
                s, self.priority, self.picks, self.trig, self.patterns, self.root_mask, self.nroots
            )
        return self.memo[k]


def score_case(truth_path, project, bug, ids, decisions):
    """Score all methods on common draws; use only unobserved tests for E1 FRR."""
    p, b = project, bug
    m = len(ids)
    cere = (truth_path / "labels.json").is_file()
    if cere:
        roots = cerebro_root_ids(truth_path / "labels.json")
        if not roots.issubset(set(ids.tolist())):
            raise ValueError("Cerebro label IDs missing from the candidate set")
        isroot = np.isin(ids, list(roots))
        root = np.flatnonzero(isroot)
    else:
        truth = read(truth_path / "meta.json")
        n, N = truth["dev"], truth["total"]
        bit = np.load(truth_path / "bits.npy", mmap_mode="r")
        tr = np.zeros(N, bool)
        tr[truth["triggers"]] = True
        di, gi = np.arange(n), np.arange(n, N)
        dev = compact_pool(bit, di, tr)
        gen = compact_pool(bit, gi, tr)
        pools = {
            k: Evaluation(z, seed(p, b, k, "100-common-trials"))
            for k, z in [("dev", dev), ("gen", gen), ("mix", join_pool(dev, gen))]
            if z is not None
        }
    for (vn, sc), bank in decisions.items():
        track = "E1" if sc == "E1" else vn
        if not cere:
            area = {"E1": "dev", "E2": "gen", "E3dev": "dev", "E3mix": "mix"}[sc]
            end = pools[area]
            root = end.roots
            isroot = np.zeros(m, bool)
            isroot[root] = True
            fr = end
            known = truth["known"]
            obs = np.array(truth["masks"][vn], int)
            complete = (
                known["dev"]
                if area == "dev"
                else known["auto_gen"]
                if area == "gen"
                else (known["dev"] or n == 0) and (known["auto_gen"] or N == n)
            )
            if sc == "E1":
                if tr[obs].any():
                    complete = False
                elif complete:
                    hold = np.setdiff1d(di, obs)
                    z = compact_pool(bit, hold, tr)
                    if z is None:
                        complete = False
                    else:
                        fr = Evaluation(z, seed(p, b, vn, "hidden-common-trials"))

        for method, pct, rep, S, a, c in bank:
            rec = {
                "project": p,
                "bug": b,
                "track": track,
                "view": vn,
                "pct": pct,
                "method": method,
                "rep": rep,
                "M": m,
                "K": len(S),
                "roots": len(root),
                "root_recall": isroot[S].sum() / len(root) if len(root) else np.nan,
            }
            if not cere:
                left = np.setdiff1d(np.arange(m), S)
                rec.update(
                    root_loss=end.losses(a, root),
                    ordinary_loss=end.losses(a, left),
                    common_root_loss=end.losses(c, root),
                    common_ordinary_loss=end.losses(c, left),
                    sms=end.result(S)[1],
                    frr=fr.result(S)[0] if complete else np.nan,
                )
            yield rec


def aggregate(path):
    """Average draws within views, views within defects, then defects within projects."""
    df = pd.read_csv(path, keep_default_na=False, na_values=["", "nan"], dtype={"project": str})
    metrics = [
        k
        for k in (
            "root_loss",
            "ordinary_loss",
            "common_root_loss",
            "common_ordinary_loss",
            "sms",
            "frr",
            "root_recall",
        )
        if k in df
    ]
    keys = ["domain", "cohort", "track", "pct", "method", "project", "bug", "view"]
    for _ in range(4):
        df = df.groupby(keys, as_index=False)[metrics].mean()
        keys.pop()
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print project-macro scores from a run CSV")
    parser.add_argument("csv", type=Path)
    print(aggregate(parser.parse_args().csv).to_csv(index=False, lineterminator="\n"), end="")
