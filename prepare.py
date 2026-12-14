"""Build observed inputs and held-out scoring data from the public archives."""

import argparse
import csv
import html
import io
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from features import PROJECTS, TRANSFER, extract, read, rng, visible_stats, write
from sources import HOST, Encoder, fam, java_build, major_build, product_and_flags


def canonical(s):
    return s.strip().replace("::", ".").removesuffix("()")


def names(path):
    owner = None
    for s in path.read_text(encoding="utf8").splitlines():
        x = s.strip()
        if x.endswith("()"):
            if owner is None:
                raise ValueError(path)
            yield owner + "." + x[:-2]
        elif x:
            owner = x


def records(path):
    entries = []
    for s in path.read_text(encoding="utf8", errors="replace").splitlines():
        mt = HOST.search(s)
        if not mt:
            raise ValueError((path, s[:90]))
        mid, op = s.split(":", 2)[:2]
        entries.append([int(mid), mt[1], int(mt[2]), op])
    return entries


def folders(root, domain, p, b):
    paths = [root / domain / k / p / str(b) for k in ("observed", "blind")]
    for path in paths:
        path.mkdir(exist_ok=True, parents=True)
    return paths


def major_case(root, laurent, d4j, p, b, encoder, local):
    pub, blind = folders(root, "major", p, b)
    pre = f"{p}-{b}f"
    raw = laurent / "merged_valid_maps/MAJOR_valid_maps" / p / f"{b}f"
    log = raw / (pre + "-mutants.log")
    rows_file = raw / (pre + "-MAJOR-merged.csv")
    suites = sorted(
        {
            tuple(x.strip().removeprefix(pre + "-").split("-"))
            for x in (laurent / "important_log_files/4gte_suite_bugs" / (pre + "-suites"))
            .read_text()
            .splitlines()
            if x.strip()
        }
    )
    rows = []
    seen = set()
    area = []
    for g, r in suites:
        path = laurent / "MAJOR_suites_test_methods"
        path = (
            path / "dev_suites_all_test_methods" / p / f"{b}f"
            if g == "dev"
            else path / "auto_gen_suites_all_test_methods" / p / g / r / f"{b}f"
        ) / "test_methods.txt"
        for s in names(path):
            key = f"{g}-{r}-{s}"
            if key not in seen:
                rows.append(key)
                seen.add(key)
                area.append(g)
    devnames = [s.removeprefix("dev-dev-") for s, g in zip(rows, area) if g == "dev"]
    n = len(devnames)
    assert all(g == "dev" for g in area[:n]) and all(g != "dev" for g in area[n:])

    records_i = records(log)
    flags = product_and_flags(d4j, p, b, devnames, records_i, local)
    product = local / "src/product"
    contexts = major_build(log, records_i, product, pub)
    if encoder is not None:
        encoder.encode(pub, contexts, cosine=p in TRANSFER)
    m = len(records_i)
    idmap = {rec[0]: i for i, rec in enumerate(records_i)}
    if len(idmap) != m:
        raise ValueError("Duplicate Major ID")
    ix = {s: i for i, s in enumerate(rows)}
    lookup = {}
    seen_mid = set()
    bits = np.zeros((m, (len(rows) + 7) // 8), np.uint8)
    base = (str(b) + "f-").encode()
    with rows_file.open("rb") as f:
        for line in f:
            cells = line.rstrip(b"\r\n,").split(b",")
            i = idmap[int(cells[0])]
            if i in seen_mid:
                raise ValueError("Duplicate matrix row")
            seen_mid.add(i)
            hit = []
            for x in cells[1:]:
                if not x.strip():
                    continue
                if x not in lookup:
                    if not x.startswith(base):
                        raise ValueError("Major version mismatch")
                    test = canonical(x[len(base) :].decode("utf8"))
                    lookup[x] = ix[test]
                hit.append(lookup[x])
            col = np.zeros(len(rows), np.uint8)
            col[hit] = 1
            bits[i] = np.packbits(col, bitorder="little")
    if len(seen_mid) != m:
        raise ValueError(f"Incomplete Major matrix for {pre}")
    np.save(blind / "bits.npy", bits)
    official_path = d4j / "framework/projects" / p / "trigger_tests" / str(b)
    if n and not official_path.is_file():
        raise ValueError(("missing official list", pre))
    official = (
        {
            canonical(s[4:])
            for s in official_path.read_text(encoding="utf8", errors="replace").splitlines()
            if s.startswith("--- ")
        }
        if n
        else set()
    )
    passrows = np.array([i for i, s in enumerate(devnames) if s not in official], np.int32)
    tr = set()
    known = {}
    unmatched = {}
    for group in ("dev", "auto_gen"):
        path = (
            laurent
            / f"triggering_tests/{group}_triggering_tests"
            / p
            / f"{b}f"
            / (pre + "-triggering_tests")
        )
        ids = (
            [canonical(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
            if path.is_file()
            else []
        )
        ids = ["dev-dev-" + s if group == "dev" else s.removeprefix(str(b) + "f-") for s in ids]
        unmatched[group] = [s for s in ids if s not in ix and tuple(s.split("-", 2)[:2]) in suites]
        known[group] = path.is_file() and not unmatched[group]
        tr.update(ix[s] for s in ids if s in ix)
    views = []
    masks = {}
    allrows = np.arange(n, dtype="i")
    empty = allrows[:0]

    def publish(tag, sc, obs):
        v = visible_stats(extract(bits, obs))
        np.savez_compressed(pub / (tag + ".npz"), **v)
        views.append({"view": tag, "scene": sc})
        masks[tag] = obs.tolist()

    if n and len(rows) > n:
        publish("E2_PassDev", "E2", passrows)
    if n:
        publish("E3dev", "E3dev", empty)
        groups = [(s.rsplit(".", 1)[0], v) for s, v in zip(devnames, flags)]
        levels = {x: i for i, x in enumerate(sorted(set(groups)))}
        L = len(levels)
        fam = np.array([levels[x] for x in groups], np.int32)
        if L >= 5:
            for s in range(5):
                rr = rng(p, b, "dev", s, "M2")
                k = L // 5 + int(rr.random() < (L % 5) / 5)
                idx = allrows[np.isin(fam, rr.choice(L, size=k, replace=False))]
                publish("B1b_M2_" + str(s), "E1", idx)

    publish("E3mix", "E3mix", empty)
    meta = {"dev": n, "total": len(rows), "triggers": sorted(tr), "known": known, "masks": masks}
    write(blind / "meta.json", meta)
    write(pub / "views.json", views)
    return rows, meta, views, product


ID = re.compile(r"^([^-]+)-(.+?)-(-?\d+)-([A-Za-z0-9_.$]+)-(-?\d+)-(-?\d+)$")


def published(laurent):
    def upstream_text(name):
        return (laurent / name).read_text(encoding="utf8")

    op = {
        r["Bug-ID"]: r for r in csv.DictReader(io.StringIO(upstream_text("csv_data/pit_mutators.csv")))
    }
    totals = {
        r["Bug-ID"]: int(r["PIT # mutants"])
        for r in csv.DictReader(io.StringIO(upstream_text("csv_data/report.csv")))
        if r["PIT # mutants"].strip().isdigit()
    }
    suites = set(upstream_text("important_log_files/PIT/PIT_all_valid_suites").splitlines())
    return op, totals, suites


def reconcile(record, ops):
    cat = Counter()
    for name, n in record.items():
        if name != "Bug-ID":
            cat[name.split("-")[0]] += int(n)
    mapped = Counter()
    extra = Counter()
    for name, n in ops.items():
        fam = re.sub(r"Mutator.*$", "", name)
        fam = re.sub(r"\d+$", "", fam)
        if fam in cat:
            mapped[fam] += n
        else:
            extra[name] += n
    return {k: (v, mapped[k]) for k, v in cat.items() if mapped[k] != v}, dict(extra)


def pit_case(root, laurent, p, b, encoder, reference, major):
    """Reuse the Major suite roster and masks, with PIT-specific validity checks."""
    rows, meta, obs, product = major
    prefix = f"{p}-{b}f"
    ref, totals, valid_suites = reference
    ref, expected = ref.get(prefix), totals.get(prefix)
    f = laurent / "merged_valid_maps/PIT_valid_maps" / p / f"{b}f" / (prefix + "-PITmerged.csv")
    if not f.is_file():
        raise FileNotFoundError(f)
    pub, blind = folders(root, "pit", p, b)
    lookup = {s: i for i, s in enumerate(rows)}
    n, N = meta["dev"], len(rows)
    failed = {
        tuple(s.split("-", 2)[:2])
        for s in rows
        if prefix + "-" + "-".join(s.split("-", 2)[:2]) not in valid_suites
    }
    selected_suites = {tuple(s.split("-", 2)[:2]) for s in rows}
    ids = []
    ops = Counter()
    statics = []
    with f.open("rb") as src:
        for line in src:
            k = line.partition(b",")[0].rstrip().decode("utf8")
            mt = ID.fullmatch(html.unescape(k))
            if mt is None:
                raise ValueError(("unrecognized PIT candidate", p, b, k))
            cls, method, ln, op, idx, _block = mt.groups()
            op = op.rsplit(".", 1)[-1]
            ids.append(k)
            ops[op] += 1
            statics.append([k, cls, method, int(ln), op])
    assert len(set(ids)) == len(ids)
    order = sorted(range(len(ids)), key=ids.__getitem__)
    irow = np.argsort(order)
    m = len(order)
    nominal_mismatch, other = reconcile(ref, ops) if ref else ({"reference_missing": 1}, {})
    roster_ok = (
        bool(ref)
        and expected is not None
        and not nominal_mismatch
        and m == expected + sum(other.values())
    )
    # A mismatch is reported by operator; a row in the published map is never silently discarded.
    index_cache = {}
    unknown = set()
    bits = np.zeros((m, (N + 7) // 8), np.uint8)
    basebytes = str(b).encode() + b"f-"
    with f.open("rb") as stream:
        for pos, line in enumerate(stream):
            k, _, tail = line.rstrip(b"\r\n,").partition(b",")
            if not tail:
                continue
            used = []
            # Parameterized JUnit display names can contain commas inside a quoted CSV field.
            tokens = (
                [s.encode("utf8") for s in next(csv.reader([tail.decode("utf8")], strict=True))]
                if b'"' in tail
                else tail.split(b",")
            )
            for token in tokens:
                if not token:
                    continue
                if token not in index_cache:
                    if not token.startswith(basebytes):
                        raise ValueError(("PIT version mismatch", p, b))
                    s = canonical(html.unescape(token[len(basebytes) :].decode("utf8")))
                    idx = lookup.get(s, -1)
                    if idx == -1:
                        group = tuple(s.split("-", 2)[:2])
                        if group in selected_suites:
                            unknown.add(s)
                    index_cache[token] = idx
                value = index_cache[token]
                if value >= 0:
                    used.append(value)
            if used:
                a = np.array(used, np.int32)
                np.bitwise_or.at(bits[irow[pos]], a // 8, (1 << (a % 8)).astype("u1"))
    dev_ok = not any(s.startswith("dev-") for s in unknown) and not any(q[0] == "dev" for q in failed)
    gen_ok = not any(not s.startswith("dev-") for s in unknown) and not any(
        q[0] != "dev" for q in failed
    )
    views = []
    masks = {}
    if roster_ok:
        for item in obs:
            tag = item["view"]
            sc = item["scene"]
            if sc in ("E1", "E3dev", "E2", "E3mix") and n and not dev_ok:
                continue
            if sc in ("E2", "E3mix") and not gen_ok:
                continue
            idx = np.asarray(meta["masks"][tag], np.int32)
            masks[tag] = idx.tolist()
            np.savez_compressed(pub / (tag + ".npz"), **visible_stats(extract(bits, idx)))
            views.append(item)

    if not views:
        return False
    entries = [(k + 1, r[1], r[2], r[3], r[4]) for k, r in enumerate(sorted(statics))]
    contexts = java_build(entries, pub, lambda cls: product / (cls.replace(".", "/") + ".java"))
    if encoder is not None:
        encoder.encode(pub, contexts, domain="pit")
    np.save(blind / "bits.npy", bits)
    write(
        blind / "meta.json",
        {"dev": n, "total": N, "masks": masks, "known": meta["known"], "triggers": meta["triggers"]},
    )
    write(pub / "views.json", views)
    return True


def cerebro_case(root, src, lang, encoder):
    p = src.name
    pub, blind = folders(root, "cerebro_" + lang, p, 1)
    meta = read(next(src.glob("*_info.json")))
    entries = []
    pos = []
    functions = []
    ops = []
    files = []
    mid = []
    for ident in sorted(meta, key=int):
        x = meta[ident]
        mt = re.search(r"^(.*?):(\d+)(?::\d+)?$", x["SrcLoc"] or "")
        ln = int(mt[2]) if mt else -1
        file = mt[1].split("/")[-1] if mt else ""
        fn = x.get("FuncName") or ""
        if lang == "java":
            full = x["FullID"]
            cls = full.split(":", 1)[0]
            entries.append((int(ident), cls, fn + full.rsplit(":", 1)[-1] if fn else "", ln, x["Type"]))
        else:
            mid.append(int(ident))
            pos.append(ln)
            ops.append(fam(x["Type"]))
            files.append(file or p + ".c")
            functions.append((file or p + ".c") + "@" + fn if fn else (file or p + ".c"))
    if lang == "java":
        contexts = java_build(entries, pub, lambda cls: src / (cls.rsplit(".", 1)[-1] + ".java"))
        if encoder is not None:
            encoder.encode(pub, contexts)
        m = len(entries)
    else:
        m = len(mid)
        np.savez(
            pub / "static.npz",
            ids=np.array(mid),
            line=np.array(pos),
            host=np.array(functions),
            files=np.array(files),
            op=np.array(ops),
            method_known=np.array(["@" in h for h in functions]),
        )

    np.savez(pub / "E3mix.npz", **visible_stats(np.empty((0, m), dtype="u1")))
    shutil.copyfile(next(src.glob("*_label.json")), blind / "labels.json")
    write(pub / "views.json", [{"view": "E3mix", "scene": "E3mix"}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("major", "cerebro_java", "cerebro_c"))
    parser.add_argument("--out", type=Path, required=True, help="Prepared data directory")
    parser.add_argument("--laurent", type=Path, help="Laurent et al. repository with extracted archives")
    parser.add_argument("--defects4j", type=Path, help="Initialized Defects4J root")
    parser.add_argument(
        "--with-pit", action="store_true", help="Also prepare PIT for the eleven transfer projects"
    )
    parser.add_argument("--cerebro", type=Path, help="Cerebro replication repository")
    parser.add_argument(
        "--case", help="Restrict to one Major defect (e.g. Cli-40) or one Cerebro subject"
    )
    parser.add_argument(
        "--encoder", default="microsoft/unixcoder-base", help="Hugging Face ID or local model directory"
    )
    parser.add_argument(
        "--no-encoder", action="store_true", help="Skip UniXcoder for training-free evaluation"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.domain == "major":
        if not args.laurent or not args.defects4j:
            parser.error("Major requires --laurent and --defects4j")
        roster = args.laurent / "important_log_files/valid_bugs"
        cases = []
        for entry in roster.read_text(encoding="utf8").splitlines():
            path = Path(entry.strip())
            m = re.fullmatch(r"([A-Za-z]+)-(\d+)f-suites", path.name)
            if (
                m
                and m[1] in PROJECTS
                and (not args.case or args.case == path.name.removesuffix("f-suites"))
            ):
                cases.append((m[1], int(m[2])))
        if not cases:
            parser.error("No matching Major defects. Check the archive root and --case.")
        reference = published(args.laurent) if args.with_pit else None
        encoder = None if args.no_encoder else Encoder(args.encoder)
        for p, b in sorted(cases, key=lambda pair: (PROJECTS.index(pair[0]), pair[1])):
            print(f"Preparing {p}-{b}", flush=True)
            with TemporaryDirectory(dir=args.out) as local:
                major = major_case(args.out, args.laurent, args.defects4j, p, b, encoder, Path(local))
                if (
                    args.with_pit
                    and p not in TRANSFER
                    and not pit_case(args.out, args.laurent, p, b, encoder, reference, major)
                ):
                    print(f"PIT {p}-{b} has no eligible views")
        if encoder is not None:
            encoder.flush()
    else:
        if not args.cerebro:
            parser.error("Cerebro requires --cerebro")
        lang = args.domain.split("_")[1]
        folder = (
            args.cerebro / f"dataset/subsuming-mutant-prediction-{lang}/source-code-with-mutant-info"
        )
        subjects = sorted(
            {
                f.parent
                for f in folder.glob("*/*_info.json")
                if not args.case or f.parent.name == args.case
            }
        )
        if not subjects:
            parser.error("No matching Cerebro subjects. Check the archive root and --case.")
        encoder = None if args.no_encoder or lang == "c" else Encoder(args.encoder)
        for src in subjects:
            print(f"Preparing {src.name}", flush=True)
            cerebro_case(args.out, src, lang, encoder)


if __name__ == "__main__":
    main()
