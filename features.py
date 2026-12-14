"""Visible pair features, compact kill signatures and deterministic sampling."""

import hashlib
import json

import numpy as np

TRANSFER = ("Cli", "Csv", "Codec", "Gson")
PROJECTS = TRANSFER + (
    "Chart",
    "Closure",
    "Compress",
    "JacksonCore",
    "JacksonDatabind",
    "Jsoup",
    "JxPath",
    "Lang",
    "Math",
    "Mockito",
    "Time",
)

SEED = 20261208


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def seed(*parts):
    raw = "|".join(map(str, (SEED, *parts)))
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:4], "little")


def rng(*keys):
    seed = hashlib.sha256("\0".join(map(str, keys)).encode()).digest()[:16]
    return np.random.default_rng(int.from_bytes(seed, "little"))


def compact_rows(packed, sample):
    # Test IDs and their multiplicities survive lossless compression.
    row_bytes = np.empty((len(sample), (len(packed) + 7) // 8), dtype=np.uint8)
    for start in range(0, len(packed), 64):
        chunk = packed[start : start + 64]
        vals = ((chunk[:, sample // 8] >> (sample % 8).astype("uint8")) & 1).T
        row_bytes[:, start // 8 : (start + len(chunk) + 7) // 8] = np.packbits(
            vals, axis=1, bitorder="little"
        )
    rows = np.ascontiguousarray(row_bytes).view(np.dtype((np.void, row_bytes.shape[1]))).ravel()
    _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    return np.unpackbits(row_bytes[first], axis=1, count=len(packed), bitorder="little"), inverse.ravel()


def extract(packed, obs):
    return np.ascontiguousarray(((packed[:, obs // 8] >> (obs % 8).astype("uint8")) & 1).T)


def read_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def visible_stats(rows):
    n, m = rows.shape
    if not n:
        return {
            "n": np.int32(0),
            "obs_groups": np.zeros(m, np.int32),
            "co": np.zeros((1, 1), np.int32),
            "dyn": np.zeros((m, 6), np.float32),
        }

    def compress(x):
        a = np.ascontiguousarray(np.packbits(x, axis=1))
        v = a.view(np.dtype((np.void, a.shape[1]))).ravel()
        _, f, i, c = np.unique(v, return_index=True, return_inverse=True, return_counts=True)
        return f, i.ravel(), c

    cols, g, _ = compress(rows.T)
    unique, _, mult = compress(rows[:, cols])
    x = rows[unique][:, cols].astype(np.float32)
    co = ((x.T * mult.astype(np.float32)) @ x).round().astype(np.int32)
    k = co.diagonal()
    denom = np.maximum(k, 1)
    ent = np.log(denom) - (np.log(mult) * mult) @ x / denom
    dyn = np.column_stack(
        (
            1 - k / n,
            np.log1p(k) / 8.0,
            np.log1p(n) / 8.0 * np.ones(len(k)),
            np.log1p(x.sum(0)) / 8.0,
            ent / 8.0,
            np.ones(len(k)),
        )
    ).astype(np.float32)
    return {"n": np.int32(n), "obs_groups": g.astype(np.int32), "co": co, "dyn": dyn[g]}


def dyn_scores(v):
    g = v["obs_groups"]
    co = v["co"]
    k = co.diagonal()
    mult = np.bincount(g, minlength=len(k))
    sub = (co == k[:, None]) & (k[:, None] > 0)
    return (sub @ mult)[g], sub, g, mult


SCENES = ("E1", "E2", "E3dev", "E3mix")


def node_input(st, v, sc, emb):
    g = v["obs_groups"]
    k = v["co"].diagonal()
    if int(v["n"]):
        count, sub, _, mult = dyn_scores(v)
        root = ((k > 0) & ~(sub & (k[:, None] < k)).any(axis=0))[g]
        extra = np.column_stack([root, np.log1p(mult[g]) / 6, count / st.m, k[g] > 0])
    else:
        extra = np.zeros((st.m, 4))
    return np.column_stack(
        [
            st.nodes,
            *([st.code] if emb else []),
            v["dyn"],
            extra,
            np.broadcast_to(np.eye(4)[SCENES.index(sc)], (st.m, 4)),
        ]
    ).astype("f")


class Dot:
    def __init__(self, unit):
        self.unit = unit

    def __getitem__(self, ij):
        i, j = ij
        return np.einsum("ij,ij->i", self.unit[i], self.unit[j]).astype(np.float16)


class Static:
    def __init__(self, path, shared=False, *, embeddings=True):
        z = read_npz(path / "static.npz")
        self.ids = z["ids"]
        self.host = z["host"]
        self.lines = z["line"]
        self.ops = z["op"]
        self.classes = z.get("files", np.array([x.split("@")[0] for x in self.host]))
        self.known = z.get("method_known", np.array(["@" in x for x in self.host]))
        self.m = len(self.ids)
        assert self.m and np.all(np.diff(self.ids) > 0)
        self.shared = shared
        self.unit = None
        self.external_positions = "files" in z
        if shared:
            self.nodes = common_nodes(self.lines, self.ops, self.known)
            self.code = np.zeros((self.m, 0), np.float32)
            self.unit = np.zeros((self.m, 1), np.float32)
            self.cos = Dot(self.unit)
            self.anchor = np.zeros(self.m, np.int64)
            self.structure = np.zeros((1, 1, 12), np.float16)
        else:
            self.nodes = z["nodes"]
            self.anchor = z["anchors"]
            self.structure = z["pairs"] if "pairs" in z else np.load(path / "pairs.npy", mmap_mode="c")
            em = (
                read_npz(path / "embedding.npz")
                if embeddings
                else {"projection": np.empty((self.m, 0), "f"), "unit": np.zeros((self.m, 1), "f")}
            )
            self.code = em["projection"]
            if "unit" in em:
                self.unit = em["unit"]
                self.cos = Dot(self.unit)
            else:
                self.cos = em["cosine"]
        self.n0 = self.nodes.shape[1]
        self.d0 = self.code.shape[1]

    def layout(self):
        sizes = {
            "ni": self.n0,
            "nj": self.n0,
            "pair": 19,
            "ei": self.d0,
            "ej": self.d0,
            "ecos": 1,
            "dj": 6,
            "di": 6,
            "pd": 4,
            "scene": 4,
        }
        off = 0
        layout = {}
        for name, n in sizes.items():
            layout[name] = list(range(off, off + n))
            off += n
        return layout

    def features(self, v, i, j, scenario):
        """Rows describe directed surrogate i -> target j under one observed view."""
        ix, jx = v["obs_groups"][i], v["obs_groups"][j]
        c = v["co"]
        si = c[ix, ix]
        sj = c[jx, jx]
        both = c[ix, jx]
        union = si + sj - both
        obs = np.stack(
            (
                (si - both) / np.maximum(si, 1),
                np.log1p(sj - both) / 8,
                both / np.maximum(union, 1),
                union == 0,
            ),
            axis=1,
        )
        delta = self.lines[j] - self.lines[i]
        pair = np.column_stack(
            (
                self.structure[self.anchor[i], self.anchor[j]],
                self.host[i] == self.host[j],
                self.classes[i] == self.classes[j],
                self.ops[i] == self.ops[j],
                np.log1p(abs(delta)) / 8,
                np.sign(delta) * np.log1p(abs(delta)) / 8,
                (self.classes[i] != self.classes[j]) | (self.known[i] & self.known[j]),
                delta == 0,
            )
        )
        scene = np.broadcast_to(np.eye(4, dtype="f")[SCENES.index(scenario)], (len(i), 4))
        return np.column_stack(
            (
                self.nodes[i],
                self.nodes[j],
                pair,
                self.code[i],
                self.code[j],
                self.cos[i, j],
                v["dyn"][j],
                v["dyn"][i],
                obs,
                scene,
            )
        ).astype("f")


OPCATS = ("AOR", "LOR", "SOR", "COR", "ROR", "ORU", "LVR", "STD", "EVR", "OTHER")


def category(op):
    s = op.upper()
    if s in OPCATS:
        return s
    if (
        "MATHMUTATOR" in s
        or "ARITH" in s
        or (s.startswith(("ADD!", "SUB!", "MUL!", "DIV!", "REM!", "FADD!", "FSUB!", "FMUL!")))
    ):
        return "AOR"
    if "CONDITIONALSBOUNDARY" in s or "NEGATECONDITIONALS" in s or "CMP!" in s:
        return "ROR"
    if "REMOVECONDITIONAL" in s:
        return "COR"
    if "VOIDMETHODCALL" in s or "TRAPSTMT" in s or "DELSTMT" in s:
        return "STD"
    if "RETURN" in s or "CONSTANT" in s or s.startswith("CONST!"):
        return "LVR"
    if "INCREMENT" in s or "NEGATEMUTATOR" in s:
        return "ORU"
    return "OTHER"


def common_nodes(lines, ops, known):
    mapped = [OPCATS.index(category(s)) for s in ops]
    return np.column_stack(
        [np.eye(len(OPCATS), dtype="f")[mapped], np.log1p(np.maximum(lines, 0)) / 8, lines > 0, known]
    ).astype("f")
