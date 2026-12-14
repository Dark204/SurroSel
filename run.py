"""Select representatives on observed data, then score the fixed decisions."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

from features import PROJECTS, TRANSFER, Static, read, read_npz
from learn import fit
from score import score_case

from surrosel import METHODS, UNTRAINED, select


def cases(base):
    results = []
    for path in (base / "observed").glob("*/*/views.json"):
        p = path.parent.parent.name
        b = int(path.parent.name)
        results.append((p, b))
    return sorted(
        results, key=lambda r: (PROJECTS.index(r[0]) if r[0] in PROJECTS else len(PROJECTS), *r)
    )


def evaluate(args):
    """Fit once per fold. Materialize decisions before opening the case's outcomes."""
    domain = args.domain
    target = args.data / domain
    subjects = cases(target)
    shared = domain == "cerebro_c"
    if args.case:
        subjects = [
            (p, b)
            for p, b in subjects
            if args.case == (p if domain.startswith("cerebro") else f"{p}-{b}")
        ]
    if not subjects:
        raise ValueError("No matching inputs. Run prepare.py first.")
    needs_fit = bool(set(args.methods) - UNTRAINED)
    training = args.data / "major"
    source = cases(training) if needs_fit else []
    budgets = (
        tuple(dict.fromkeys(args.budgets))
        if args.budgets
        else ((2, 5, 10) if domain == "major" else (2, 5))
    )
    if any(not 0 < pct <= 100 for pct in budgets):
        raise ValueError("Budget percentages must be in (0,100].")

    def cohort(p):
        if domain != "cerebro_java":
            return domain
        return "unseen" if p in {"collections", "text", "io", "net"} else "overlap"

    # Major holds out an entire project. No target labels are used for transfer.
    for heldout, group in groupby(subjects, key=lambda item: item[0] if domain == "major" else None):
        model = None
        if needs_fit:
            train_projects = set(PROJECTS) - {heldout} if heldout else set(TRANSFER)
            ids = [(p, b) for p, b in source if p in train_projects]
            if not ids:
                raise ValueError("No source projects. Prepare Major first.")
            print(
                f"Fitting on {len(ids)} Major defects from {len({p for p, b in ids})} projects",
                flush=True,
            )
            model = fit(training, ids, shared)
        for p, b in group:
            pub = target / "observed" / p / str(b)
            st = Static(pub, shared, embeddings=needs_fit)
            decisions = {}
            for item in read(pub / "views.json"):
                vn, sc = item["view"], item["scene"]
                v = read_npz(pub / (vn + ".npz"))
                decisions[vn, sc] = list(
                    select(st, v, sc, model, p, b, vn, budgets, args.methods, args.out.parent)
                )
            for row in score_case(target / "blind" / p / str(b), p, b, st.ids, decisions):
                yield dict(domain=domain, cohort=cohort(p), **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("major", "pit", "cerebro_java", "cerebro_c"))
    parser.add_argument("--data", type=Path, required=True, help="Root produced by prepare.py")
    parser.add_argument("--out", type=Path, required=True, help="Per-view CSV file")
    parser.add_argument("--case", help="One evaluation defect (e.g. Cli-40) or Cerebro subject")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--budgets", type=int, nargs="+", help="Integer percentages")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = evaluate(args)
    first = next(rows, None)
    if first is None:
        parser.error("No applicable selectors for this view and domain.")
    with args.out.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
