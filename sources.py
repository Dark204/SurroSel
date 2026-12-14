"""Resolve fixed revisions, derive static features and encode source edits."""

import csv
import re
import subprocess
from collections import defaultdict
from itertools import pairwise

import numpy as np
import scipy.sparse as sp
from features import SEED, TRANSFER, category

REPO = {
    "Chart": "jfreechart",
    "Closure": "closure-compiler",
    "Compress": "commons-compress",
    "JacksonCore": "jackson-core",
    "JacksonDatabind": "jackson-databind",
    "Jsoup": "jsoup",
    "JxPath": "commons-jxpath",
    "Lang": "commons-lang",
    "Math": "commons-math",
    "Mockito": "mockito",
    "Time": "joda-time",
}
HOST = re.compile(r":((?:[\w$]+\.)+[\w$]+(?:@[^:\r\n]*)?):(\d+):")

REPO.update(Cli="commons-cli", Csv="commons-csv", Codec="commons-codec", Gson="gson")


class Snapshot:
    def __init__(self, d4j, p, b):
        self.svn = p == "Chart"
        pf = d4j / "framework/projects" / p
        # The archived Major cohort includes revisions later deprecated by Defects4J.
        with (pf / "commit-db").open(encoding="utf8") as f:
            self.rev = next(x[2] for x in csv.reader(f) if x[0] == str(b))
        with (pf / "dir-layout.csv").open(encoding="utf8") as f:
            self.prod, self.tests = next(x[1:3] for x in csv.reader(f) if x[0] == self.rev)
        self.prod = self.prod.strip("/")
        self.tests = self.tests.strip("/")
        self.repo = d4j / "project_repos" / (REPO[p] + ("" if self.svn else ".git"))
        if self.svn:
            self.tool = "svnlook"
            ls = subprocess.check_output(
                [self.tool, "tree", "--full-paths", "-r", self.rev, str(self.repo), "trunk"]
            )
            self.index = {
                x[6:]: x for x in ls.decode("utf8", "replace").splitlines() if x.endswith(".java")
            }
        else:
            git = ["git", "--git-dir=" + str(self.repo)]
            ls = subprocess.check_output([*git, "ls-tree", "-rz", self.rev])
            self.index = {}
            for entry in ls.split(b"\0"):
                if entry.endswith(b".java"):
                    meta, path = entry.split(b"\t", 1)
                    self.index[path.decode("utf8", "surrogateescape")] = meta.split()[2].decode()
            self.proc = subprocess.Popen(
                [*git, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        self.by_name = defaultdict(list)
        for path in self.index:
            self.by_name[path.rsplit("/", 1)[-1]].append(path)

    def raw(self, path):
        entry = self.index[path]
        if self.svn:
            return subprocess.check_output([self.tool, "cat", "-r", self.rev, str(self.repo), entry])
        self.proc.stdin.write((entry + "\n").encode())
        self.proc.stdin.flush()
        head = self.proc.stdout.readline().split()
        data = self.proc.stdout.read(int(head[-1]))
        if self.proc.stdout.read(1) != b"\n":
            raise ValueError("Invalid git cat-file response")
        return data

    def path(self, cls, root):
        rel = cls.split("$")[0].replace(".", "/") + ".java"
        exact = root + "/" + rel
        if exact in self.index:
            return exact
        options = [x for x in self.by_name[rel.rsplit("/", 1)[-1]] if x == rel or x.endswith("/" + rel)]
        under_layout = [x for x in options if x.endswith("/" + exact)]
        if len(under_layout) == 1:
            return under_layout[0]
        return options[0] if len(options) == 1 else None

    def close(self):
        if not self.svn:
            self.proc.stdin.close()
            self.proc.wait()
            self.proc.stdout.close()


EXC_NAME = re.compile(
    "exception|invalid|illegal|null|error|fail|throw|overflow|underflow|outofbounds|missing|empty|malformed|bad|corrupt|negative",
    re.IGNORECASE,
)
LEX = re.compile(rb'//[^\r\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.DOTALL)
EXC_BODY = re.compile(
    rb"\bassertThrows\s*\(|\btry\s*\{[\s\S]*?\}\s*catch\s*\(|@(?:[\w.]+\.)?Test\s*\([^)]*\bexpected\s*=|\bExpectedException\b"
)


def source_flags(src):
    parser = javaparse()
    found = {}
    for path in src.rglob("*.java"):
        raw = path.read_bytes()
        pkg_match = re.search(rb"(?m)^\s*package\s+([\w.]+)\s*;", raw)
        pkg = pkg_match[1].decode().replace(".", "/") + "/" if pkg_match else ""
        tree = parser.parse(raw)

        def visit_type(node, prefix):
            ident = node.child_by_field_name("name")
            body = node.child_by_field_name("body")
            if ident is None or body is None:
                return
            own = prefix + ident.text.decode(errors="replace")
            rules = []
            for sub in body.named_children:
                if sub.type == "field_declaration" and b"ExpectedException" in sub.text:
                    for child in sub.named_children:
                        if child.type == "variable_declarator":
                            rules.append(child.child_by_field_name("name").text)
            for sub in body.named_children:
                if sub.type in (
                    "class_declaration",
                    "enum_declaration",
                    "interface_declaration",
                    "record_declaration",
                ):
                    visit_type(sub, own + "$")
                elif sub.type == "method_declaration":
                    name = sub.child_by_field_name("name").text.decode(errors="replace")
                    clean = LEX.sub(b" ", sub.text)
                    found[own, name] = bool(
                        EXC_NAME.search(name)
                        or EXC_BODY.search(clean)
                        or any(re.search(rb"\b" + re.escape(rule) + rb"\s*\.", clean) for rule in rules)
                    )

        for node in tree.root_node.named_children:
            if node.type in (
                "class_declaration",
                "enum_declaration",
                "interface_declaration",
                "record_declaration",
            ):
                visit_type(node, pkg)
    return found


def product_and_flags(d4j, p, b, devnames, data, local):
    """Read just the relevant classes. Resolve inherited developer test methods."""
    snap = Snapshot(d4j, p, b)
    try:
        for cls in sorted({host.split("@")[0].split("$")[0] for _, host, _, _ in data}):
            path = snap.path(cls, snap.prod)
            if path:
                target = local / "src/product" / (cls.replace(".", "/") + ".java")
                target.parent.mkdir(parents=True, exist_ok=True)
                data_bytes = snap.raw(path)
                # Preserve the line endings of the four source projects used to fit transfer models.
                if p in TRANSFER:
                    data_bytes = data_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                target.write_bytes(data_bytes)
        parents = {}
        pending = list({s.rsplit(".", 1)[0].split("$")[0] for s in devnames})
        seen = set()
        testfolder = local / "src/development"
        while pending:
            cls = pending.pop()
            if cls in seen:
                continue
            seen.add(cls)
            path = snap.path(cls, snap.tests)
            if path is None:
                continue
            raw = snap.raw(path)
            target = testfolder / (cls.replace(".", "/") + ".java")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            clean = LEX.sub(b" ", raw).decode("utf8", "replace")
            pkg = cls.rpartition(".")[0]
            imports = re.findall(r"\bimport\s+([\w.]+(?:\.\*)?)\s*;", clean)
            for child, par in re.findall(
                r"\bclass\s+(\w+)(?:\s*<[^>{}]*>)?\s+extends\s+([\w.]+)", clean
            ):
                key = cls if child == cls.split(".")[-1] else cls + "$" + child
                candidates = (
                    [par]
                    if "." in par
                    else [s for s in imports if s.endswith("." + par)]
                    + [pkg + "." + par]
                    + [s[:-1] + par for s in imports if s.endswith(".*")]
                )
                parent = next((c for c in candidates if snap.path(c, snap.tests)), None)
                if parent:
                    parents[key] = parent
                    pending.append(parent)
        flags = source_flags(testfolder)
        result = []
        for s in devnames:
            cls, name = s.rsplit(".", 1)
            name = re.sub(r"\[.*\]$", "", name)
            visited = set()
            flag = None
            while cls and cls not in visited:
                visited.add(cls)
                flag = flags.get((cls.replace(".", "/"), name))
                if flag is not None:
                    break
                cls = parents.get(cls)
            if flag is None:
                # Treat tests whose source cannot be resolved as exception-related.
                flag = True
            result.append("EXC" if flag else "NORM")
        return result
    finally:
        snap.close()


OPS = ("AOR", "LOR", "SOR", "COR", "ROR", "ORU", "LVR", "STD", "EVR")
TYPES = (
    "identifier",
    "binary_expression",
    "unary_expression",
    "assignment_expression",
    "method_invocation",
    "field_access",
    "array_access",
    "return_statement",
    "if_statement",
    "update_expression",
    "variable_declarator",
    "expression_statement",
    "decimal_integer_literal",
    "string_literal",
    "true",
    "false",
    "throw_statement",
)
CONTROL = {
    "if_statement",
    "for_statement",
    "enhanced_for_statement",
    "while_statement",
    "do_statement",
    "switch_expression",
    "switch_statement",
    "try_statement",
    "catch_clause",
}
LOOPS = {"for_statement", "enhanced_for_statement", "while_statement", "do_statement"}
TOKENS = ("<", "<=", ">", ">=", "==", "!=", "+", "-", "*", "/", "true", "false", "0", "1", "<NO-OP>")


def onehot(s, labels):
    return [int(s == item) for item in labels] + [int(s not in labels)]


def javaparse():
    import tree_sitter_java
    from tree_sitter import Language, Parser

    return Parser(Language(tree_sitter_java.language()))


class ProductSource:
    def __init__(self, path, parser, serial):
        self.raw = path.read_bytes()
        self.lines = self.raw.splitlines(keepends=True)
        self.offsets = np.cumsum([0] + [len(s) for s in self.lines])
        self.root = parser.parse(self.raw).root_node
        self.serial = serial

    def identifier(self, node):
        return (self.serial, node.start_byte, node.end_byte, node.type)

    def variables(self, node):
        reads, writes = set(), set()
        if node is None:
            return reads, writes
        todo = [(node, False)]
        while todo:
            child, store = todo.pop()
            if child.type == "identifier":
                name = self.raw[child.start_byte : child.end_byte].decode("utf8", "replace")
                (writes if store else reads).add(name)
                continue
            for n, sub in enumerate(child.children):
                field = child.field_name_for_child(n)
                if not sub.is_named or (child.type == "method_invocation" and field == "name"):
                    continue
                lhs = (
                    child.type == "assignment_expression"
                    and field == "left"
                    or child.type == "variable_declarator"
                    and field == "name"
                )
                if child.type == "update_expression":
                    todo.append((sub, True))
                todo.append((sub, store or lhs))
        return reads, writes

    def anchor(self, line, before, after):
        k = line - 1
        if not 0 <= k < len(self.lines):
            return None
        raw_line = self.lines[k]
        text = raw_line.decode("utf8", "replace")
        literal = before.encode()
        pos = raw_line.find(literal) if literal else -1
        exact = pos >= 0
        if not exact:
            pos = len(raw_line) - len(raw_line.lstrip())
        start = min(int(self.offsets[k]) + pos, len(self.raw) - 1)
        end = min(len(self.raw), start + (len(literal) if exact else 1))
        node = self.root.named_descendant_for_byte_range(start, max(start, end))
        if node is None:
            return None
        chain = []
        while node is not None:
            chain.append(node)
            node = node.parent
        chain.reverse()
        method = next(
            (x for x in reversed(chain) if x.type in ("method_declaration", "constructor_declaration")),
            None,
        )
        stmt = next(
            (
                x
                for x in reversed(chain)
                if x.type.endswith("_statement") or x.type == "local_variable_declaration"
            ),
            chain[-1],
        )
        # For a leading if/loop, use the condition rather than the entire method body.
        scope = stmt.child_by_field_name("condition") or stmt
        r, w = self.variables(scope)
        branch = {}
        for parent, child in pairwise(chain):
            if parent.type == "if_statement":
                for sign, field in ((1, "consequence"), (-1, "alternative")):
                    if parent.child_by_field_name(field) == child:
                        branch[self.identifier(parent)] = sign
        blocks = [
            self.identifier(x)
            for x in chain
            if x.type in ("block", "constructor_body", "switch_block_statement_group")
        ]
        loops = [self.identifier(x) for x in chain if x.type in LOOPS]
        tries = [self.identifier(x) for x in chain if x.type in ("try_statement", "catch_clause")]
        lo = method.start_point.row if method else k
        hi = method.end_point.row if method else k
        snippet = "".join(s.decode("utf8", "replace") for s in self.lines[max(0, k - 2) : k + 3])
        replacement = "" if after == "<NO-OP>" else after
        mutated_line = (
            text.replace(before, replacement, 1)
            if exact
            else text.rstrip() + " /* replacement: " + after + " */\n"
        )
        edited = (
            "".join(s.decode("utf8", "replace") for s in self.lines[max(0, k - 2) : k]) + mutated_line
        )
        edited += "".join(s.decode("utf8", "replace") for s in self.lines[k + 1 : k + 3])
        return {
            "chain": [self.identifier(x) for x in chain],
            "type": chain[-1].type,
            "ctrl": sum(x.type in CONTROL for x in chain),
            "branch": branch,
            "block": blocks[-1:] or [],
            "loops": loops,
            "tries": tries,
            "reads": r,
            "writes": w,
            "exact": exact,
            "rel": (k - lo) / max(1, hi - lo),
            "stmt": self.identifier(stmt),
            "old": snippet + "\n" + before,
            "new": edited + "\n" + after,
        }


def major_build(log, records, product, base):
    mutations = log.read_text(encoding="utf8", errors="replace").splitlines()
    assert len(records) == len(mutations)
    parser, files, anchors, by_anchor, nodes, index, contexts = javaparse(), {}, [], {}, [], [], []
    for (mid, host, line, op), description in zip(records, mutations):
        cls = host.split("@")[0].split("$")[0]
        if cls not in files:
            path = product / (cls.replace(".", "/") + ".java")
            files[cls] = ProductSource(path, parser, len(files)) if path.is_file() else None
        prefix, sep, change = description.partition(" |==> ")
        keytext = f":{host}:{line}:"
        assert keytext in prefix and int(description.split(":", 1)[0]) == mid
        before, after = prefix.split(keytext, 1)[1], change if sep else ""
        info = files[cls].anchor(line, before, after) if files[cls] else None
        if info is None:
            info = {
                "chain": [],
                "type": "",
                "ctrl": 0,
                "branch": {},
                "block": [],
                "loops": [],
                "tries": [],
                "reads": set(),
                "writes": set(),
                "exact": False,
                "rel": 0.0,
                "stmt": None,
                "old": before,
                "new": after,
            }
        contexts.append([info["old"], info["new"]])
        identity = (cls, line, tuple(info["chain"]))
        if identity not in by_anchor:
            by_anchor[identity] = len(anchors)
            anchors.append(info)
        index.append(by_anchor[identity])
        ops = prefix.split(keytext, 1)[0].split(":", 2)[-1]
        nodes.append(
            [
                *onehot(op, OPS),
                *onehot(info["type"], TYPES),
                *onehot(before.strip().lower(), TOKENS),
                *onehot(after.strip().lower(), TOKENS),
                int(any(x in ops for x in ("LE", "GE", "NE", ">=", "<=", "!="))),
                info["rel"],
                np.log1p(line) / 8.0,
                info["ctrl"] / 8.0,
                len(info["chain"]) / 32.0,
                bool(info["loops"]),
                bool(info["tries"]),
                info["exact"],
                bool(info["chain"]),
            ]
        )
    u = len(anchors)
    pairs = np.zeros((u, u, 12), np.float16)
    for a, x in enumerate(anchors):
        vx = x["reads"] | x["writes"]
        for h, y in enumerate(anchors):
            vy = y["reads"] | y["writes"]
            common = 0
            for left, right in zip(x["chain"], y["chain"]):
                if left != right:
                    break
                common += 1
            both = x["branch"].keys() & y["branch"].keys()
            pairs[a, h] = (
                common / 32.0,
                (len(x["chain"]) + len(y["chain"]) - 2 * common) / 32.0,
                bool(x["block"] and x["block"] == y["block"]),
                any(x["branch"][k] == y["branch"][k] for k in both),
                any(x["branch"][k] != y["branch"][k] for k in both),
                bool(set(x["loops"]) & set(y["loops"])),
                bool(set(x["tries"]) & set(y["tries"])),
                len(vx & vy) / max(1, len(vx | vy)),
                bool(x["writes"] & y["reads"]),
                bool(y["writes"] & x["reads"]),
                bool(x["stmt"] and x["stmt"] == y["stmt"]),
                (x["ctrl"] - y["ctrl"]) / 8.0,
            )
    np.savez(
        base / "static.npz",
        nodes=np.asarray(nodes, np.float32),
        anchors=np.array(index),
        pairs=pairs,
        ids=np.array([x[0] for x in records]),
        host=np.array([x[1] for x in records]),
        line=np.array([x[2] for x in records]),
        op=np.array([x[3] for x in records]),
    )
    return contexts


def fam(raw):
    op = raw.split(".")[-1]
    s = op.upper()
    for pre, group in [
        ("AOR", "AOR"),
        ("AOD", "AOR"),
        ("CRCR", "LVR"),
        ("INLINECONSTANT", "LVR"),
        ("ROR", "ROR"),
        ("UOI", "ORU"),
        ("OBBN", "LOR"),
        ("EQ$", "ROR"),
        ("NE$", "ROR"),
        ("GE$", "ROR"),
        ("LE$", "ROR"),
        ("GT$", "ROR"),
        ("LT$", "ROR"),
        ("C!CONST", "LVR"),
        ("C!ADD", "LVR"),
        ("@!ABS", "ORU"),
    ]:
        if s.startswith(pre):
            return group
    g = category(op)
    return op if g == "OTHER" else g


def edit(text, op):
    """An unambiguous source token for two specified PIT condition mutations."""
    name = op.rsplit(".", 1)[-1]
    a = {"<": "<=", ">": ">=", "<=": "<", ">=": ">"}
    if name == "NegateConditionalsMutator":
        a = {"==": "!=", "!=": "==", "<": ">=", ">": "<=", "<=": ">", ">=": "<"}
    elif name != "ConditionalsBoundaryMutator":
        return "", name
    hits = re.findall(r"<=|>=|==|!=|(?<!<)<(?!<)|(?<!>)>(?!>)", text)
    if len(hits) == 1 and hits[0] in a:
        return hits[0], a[hits[0]]
    return "", name


def ids(values):
    d = {}
    return np.array([-1 if x is None else d.setdefault(x, len(d)) for x in values], int)


def matrix(rows):
    enc = {}
    ix = []
    ip = [0]
    for row in rows:
        ix.extend(enc.setdefault(x, len(enc)) for x in set(row))
        ip.append(len(ix))
    return sp.csr_matrix(
        (np.ones(len(ix), np.float32), np.asarray(ix, dtype=int), np.asarray(ip)),
        shape=(len(rows), len(enc)),
    )


def structures(anchors, path):
    u = len(anchors)
    dst = path / "pairs.npy"
    temp = path / "pairs.partial.npy"
    out = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(u, u, 12))
    mats = {
        key: matrix(rows)
        for key, rows in {
            "chain": [a["chain"] for a in anchors],
            "pos": [a["branch"].items() for a in anchors],
            "branch": [a["branch"].keys() for a in anchors],
            "all": [a["writes"] | a["reads"] for a in anchors],
        }.items()
    }
    common_vocab = {x for a in anchors for x in a["reads"] | a["writes"]}
    vocab = {v: i for i, v in enumerate(sorted(common_vocab))}

    def vars_matrix(mode):
        indices = []
        ip = [0]
        for a in anchors:
            indices.extend(vocab[x] for x in a[mode])
            ip.append(len(indices))
        return sp.csr_matrix(
            (np.ones(len(indices), np.float32), np.asarray(indices, int), ip), shape=(u, len(vocab))
        )

    reads = vars_matrix("reads")
    writes = vars_matrix("writes")
    dd = {k: ids([a[k][0] if a[k] else None for a in anchors]) for k in ["block", "tries", "loops"]}
    dd["stmt"] = ids([a["stmt"] for a in anchors])
    lengths = np.array([len(a["chain"]) for a in anchors])
    ctrl = np.array([a["ctrl"] for a in anchors])
    vl = mats["all"].getnnz(1)
    for s in range(0, u, 180):
        ix = slice(s, min(s + 180, u))
        o = out[ix]

        def prod(a, b, ix=ix):
            return (a[ix] @ b.T).toarray()

        c = prod(mats["chain"], mats["chain"])
        br = prod(mats["pos"], mats["pos"])
        v = prod(mats["all"], mats["all"])
        o[:, :, 0] = c / 32
        o[:, :, 1] = (lengths[ix, None] + lengths - 2 * c) / 32
        for key, k in [("block", 2), ("loops", 5), ("tries", 6), ("stmt", 10)]:
            f = dd[key]
            o[:, :, k] = (f[ix, None] >= 0) & (f[ix, None] == f)
        o[:, :, 3] = br > 0
        o[:, :, 4] = prod(mats["branch"], mats["branch"]) > br
        o[:, :, 7] = v / np.maximum(1, vl[ix, None] + vl - v)
        o[:, :, 8] = prod(writes, reads) > 0
        o[:, :, 9] = prod(reads, writes) > 0
        o[:, :, 11] = (ctrl[ix, None] - ctrl) / 8
    del o
    out.flush()
    out._mmap.close()
    del out
    temp.replace(dst)


def java_build(entries, path, source):
    parser = javaparse()
    files = {}
    empty = {
        "chain": [],
        "type": "",
        "ctrl": 0,
        "branch": {},
        "block": [],
        "loops": [],
        "tries": [],
        "reads": set(),
        "writes": set(),
        "exact": False,
        "rel": 0.0,
        "stmt": None,
        "old": "",
        "new": "",
    }
    nodes = []
    locs = []
    anchors = []
    idx = {}
    contexts = []
    hosts = []
    ops = []
    lines = []
    fileids = []
    known = []
    cache = {}
    native = []
    for ident, cls, method, line, raw in entries:
        outer = cls.split("$")[0]
        if outer not in files:
            file = source(outer)
            files[outer] = (
                ProductSource(file, parser, len(files)) if file is not None and file.is_file() else None
            )
        f = files[outer]
        op = fam(raw)
        before, after = "", raw
        if f and 0 < line <= len(f.lines):
            text = f.lines[line - 1].decode("utf8", "replace")
            before, after = edit(text, raw)
        key = outer, line, before, after
        if key not in cache:
            cache[key] = f.anchor(line, before, after) if f else None
        a = cache[key]
        if a is None:
            a = {**empty, "old": before, "new": after}
        nodes.append(
            [
                *onehot(op, OPS),
                *onehot(a["type"], TYPES),
                *onehot(before.strip().lower(), TOKENS),
                *onehot(after.strip().lower(), TOKENS),
                int(any(x in raw for x in ("LE", "GE", "NE", ">=", "<=", "!="))),
                a["rel"],
                np.log1p(max(line, 0)) / 8,
                a["ctrl"] / 8,
                len(a["chain"]) / 32,
                bool(a["loops"]),
                bool(a["tries"]),
                a["exact"],
                bool(a["chain"]),
            ]
        )
        k = outer, line, tuple(a["chain"])
        if k not in idx:
            idx[k] = len(anchors)
            anchors.append(a)
        locs.append(idx[k])
        contexts.append([a["old"], a["new"]])
        native.append(int(ident))
        hosts.append(cls + "@" + method if method else cls)
        ops.append(op)
        lines.append(line)
        fileids.append(outer)
        known.append(bool(method))
    structures(anchors, path)
    np.savez(
        path / "static.npz",
        ids=np.array(native),
        nodes=np.asarray(nodes, np.float32),
        host=np.array(hosts),
        line=np.array(lines),
        op=np.array(ops),
        anchors=np.array(locs),
        files=np.array(fileids),
        method_known=np.array(known),
    )
    return contexts


class Encoder:
    """Frozen UniXcoder, mean pooling and a fixed 16-dimensional projection."""

    def __init__(self, name):
        import torch
        from transformers import RobertaModel, RobertaTokenizerFast

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        options = (
            {"revision": "5604afdc964f6c53782a6813140ade5216b99006"}
            if name == "microsoft/unixcoder-base"
            else {}
        )
        self.pending = []
        self.cache = defaultdict(dict)
        self.net = RobertaModel.from_pretrained(name, **options).eval().to(self.device)
        if self.device == "cuda":
            self.net.half()
        self.tok = RobertaTokenizerFast.from_pretrained(name, **options)
        self.proj = np.random.default_rng(SEED).normal(size=(768, 16)).astype("f") / 4

    def encode(self, path, contexts, *, cosine=False, domain="java"):
        if cosine:
            self.pending.append((path, contexts))
            return
        self.flush()
        self._encode([(path, contexts)], False, domain)

    def flush(self):
        if self.pending:
            self._encode(self.pending, True, "transfer")
            self.pending.clear()
            self.cache.pop("transfer")

    def _encode(self, batches, cosine, domain):
        import torch

        vectors = self.cache[domain]
        todo = list(
            dict.fromkeys(
                s for _, contexts in batches for pair in contexts for s in pair if s not in vectors
            )
        )
        tok = self.tok
        bos, eos, mode = tok.bos_token_id, tok.eos_token_id, tok.convert_tokens_to_ids("<encoder-only>")
        with torch.inference_mode():
            for start in range(0, len(todo), 48):
                batch = todo[start : start + 48]
                tokens = tok(batch, add_special_tokens=False, truncation=True, max_length=124)[
                    "input_ids"
                ]
                seq = [[bos, mode, eos, *t, eos] for t in tokens]
                enc = tok.pad({"input_ids": seq}, padding=True, return_tensors="pt").to(self.device)
                mask = enc["attention_mask"].unsqueeze(-1)
                h = self.net(**enc).last_hidden_state.float()
                a = (
                    torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1))
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                for s, v in zip(batch, a):
                    vectors[s] = v
        for path, contexts in batches:
            self._save(path, contexts, cosine, vectors)

    def _save(self, path, contexts, cosine, vectors):
        old = np.array([vectors[x] for x, y in contexts], dtype="f")
        new = np.array([vectors[y] for x, y in contexts], dtype="f")
        diff = new - old
        unit = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)
        code = np.c_[old @ self.proj, new @ self.proj, unit @ self.proj]
        direction = {"cosine": (unit @ unit.T).astype(np.float16)} if cosine else {"unit": unit}
        np.savez(path / "embedding.npz", projection=code, **direction)
