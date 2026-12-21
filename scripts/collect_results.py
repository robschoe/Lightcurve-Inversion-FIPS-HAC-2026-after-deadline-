"""Write result tables from finished evaluations, without recomputing anything.

The script reads summary.json and per_sample.csv below each --results folder, as written by
evaluate_all_checkpoints.py and evaluate_meshes.py, and the inventory.csv of the batch evaluation.
It writes into --out (default: <first results folder>/tables):
    summary_all.csv        one line per evaluation
    by_object.csv          every measure per challenge object, with the skill against the ellipsoid
    val_stats.csv          mean, median, P10 and P90 of every measure on the validation set
    families.csv           measures per shape family, with and without the convention step
    paired.csv             paired comparisons with 95 % bootstrap intervals
    runs_overview.csv      one line per training run from inventory.csv
    val_examples_<id>.txt  validation shapes at the 90th, 50th and 10th percentile of the Dice
Dice = shared_box_dice, unit-box Dice = voxel_score, official side view = official_projection,
side view along 13 axes = side_view_similarity.

Usage:
    python scripts/collect_results.py
    python scripts/collect_results.py --families families.txt --pair "Name=^RUN__best:^REFERENCE__best"

A families file holds one family per line with its batch numbers, e.g. "Polyhedra: 23-102, 128".
Unlisted batches form "Other families".
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

MEASURES = [
    "shared_box_dice",
    "voxel_score",
    "official_projection",
    "official_projection_theta0",
    "side_view_similarity",
    "boundary_distance_norm",
    "shared_box_iou",
    "official_voxel_m1",
    "official_voxel_m2",
    "rmax_over_R",
    "half_height",
]
DICE, UNIT_BOX, SIDE_OFFICIAL, SIDE13 = (
    "shared_box_dice",
    "voxel_score",
    "official_projection",
    "side_view_similarity",
)
DEFAULT_FAMILIES = [("Polyhedra", [(23, 102)]), ("Mithra rotations", [(128, 128)])]
#Pairs on the checkpoint ids: label, regex of the run, regex of the reference. Delta = run - reference.
DEFAULT_PAIRS = [
    ("Augmentation", r"^B_(augment__best|final__final)", r"^A_kontrolle__best"),
    ("Augmentation, same epoch", r"^B_augment__ep290$", r"^A_kontrolle__best"),
    ("Fine-tuning", r"^C0_control__best", r"^B_(augment__best|final__final)"),
    ("F=6 frequencies", r"^D_freq6__best", r"^B_(augment__best|final__final)"),
    ("From scratch", r"^G_blender__best", r"^F_blender__best"),
    ("Camera augmentation", r"^H_cammix__best", r"^G_blender__best"),
    ("Fourier decoder", r"^H_fourier__best", r"^G_blender__best"),
    ("Fourier, 660 epochs", r"^H_fourier2__best", r"^G_blender__best"),
    ("Fourier, from scratch", r"^H_fourier_scratch__best", r"^G_blender__best"),
    ("1470 shapes vs G", r"^DataFractionTest__best", r"^G_blender__best"),
    ("1470 shapes vs B", r"^DataFractionTest__best", r"^B_(augment__best|final__final)"),
    ("Second seed of G", r"^G_blender_seed2__best", r"^G_blender__best"),
    ("Second seed of G, epoch 400", r"^G_blender_seed2__(ep|best)400$", r"^G_blender__best400$"),
    ("Last vs best epoch of G", r"^G_blender__ep599$", r"^G_blender__best"),
]


def number(text):
    """Convert a CSV field to a float, None if it is not a finite number."""
    try:
        value = float(text)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def load_results(roots):
    """Read summary.json and per_sample.csv of all evaluations below the roots, keyed by (set, convention, id)."""

    results = {}
    for root in roots:
        for summary_path in sorted(Path(root).glob("*/*/*/summary.json")):
            run_dir = summary_path.parent
            if not (run_dir / "per_sample.csv").exists():
                continue
            line = json.loads(summary_path.read_text(encoding="utf-8")).get("line", {})
            key = (
                line.get("set", run_dir.parts[-3]),
                line.get("convention", run_dir.parts[-2]),
                line.get("checkpoint_id", run_dir.name),
            )
            with open(run_dir / "per_sample.csv", newline="", encoding="utf-8") as handle:
                rows = [
                    {k: (v if k in ("sample", "status") else number(v)) for k, v in row.items()}
                    for row in csv.DictReader(handle)
                ]
            if key in results:
                print(f"Note: {key} twice, using {run_dir}")
            results[key] = {"rows": rows, "dir": run_dir, "line": line}
    return results


def ok_values(rows, measure):
    """Return the values of a measure for all samples with status ok."""
    return np.array(
        [r[measure] for r in rows if r.get("status") == "ok" and r.get(measure) is not None], float
    )


def stats(values):
    """Return the number, mean, median, 10th and 90th percentile of the values."""

    if not len(values):
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": len(values),
        "mean": values.mean(),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
    }


def batch_number(sample):
    """Return the batch number of a sample name, None if there is none."""

    match = re.search(r"batch(\d+)", str(sample))
    return int(match.group(1)) if match else None


def read_families(path):
    """Read the shape families and their batch ranges from a file, or return the defaults."""

    if path is None:
        return DEFAULT_FAMILIES
    families = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if ":" in line:
            name, spans = line.split(":", 1)
            ranges = []
            for part in filter(None, (p.strip() for p in spans.split(","))):
                a, _, b = part.partition("-")
                ranges.append((int(a), int(b or a)))
            families.append((name.strip(), ranges))
    #A family may be listed on several lines.
    merged = {}
    for name, ranges in families:
        merged.setdefault(name, []).extend(ranges)
    return list(merged.items())


def family_of(sample, families):
    """Return the family of a sample by its batch number."""

    b = batch_number(sample)
    for name, ranges in families:
        if b is not None and any(lo <= b <= hi for lo, hi in ranges):
            return name
    return "Other families"


def object_number(sample):
    """Return the challenge object number of a sample name, None if there is none."""

    match = re.search(
        r"AsteroidModel0*(\d+)|asteroid0*(\d+)|object0*(\d+)", Path(str(sample)).name, re.I
    )
    return int(next(g for g in match.groups() if g)) if match else None


def fmt(value, digits=6):
    """Format a number for a CSV file, empty if it is missing."""

    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return f"{value:.{digits}g}" if isinstance(value, float) else value


def f3(value):
    """Format a number with three decimals for the console, '-' if it is missing."""
    return "-" if value is None or not np.isfinite(value) else f"{value:.3f}"


def write_csv(path, rows):
    """Write rows to a CSV file with the union of their keys as columns."""

    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in row.items()} for row in rows)
    print(f"  {path} ({len(rows)} rows)")


def skill(dice, dice_ellipsoid):
    """Return S = (Dice - Dice_ell) / (1 - Dice_ell): 0 for the ellipsoid (R, R, 1), 1 for a perfect shape."""

    if dice is None or dice_ellipsoid is None or dice_ellipsoid >= 1:
        return None
    return (dice - dice_ellipsoid) / (1.0 - dice_ellipsoid)


def by_object(results):
    """Return every measure per challenge object and evaluation, with the skill against the ellipsoid."""

    rows, ell = [], {}
    for (set_name, conv, cid), result in results.items():
        if cid == "ellipsoid":
            ell.update({(conv, object_number(r["sample"])): r.get(DICE) for r in result["rows"]})
    for (set_name, conv, cid), result in sorted(results.items()):
        if set_name == "val":
            continue
        for r in result["rows"]:
            obj = object_number(r["sample"])
            rows.append(
                {
                    "set": set_name,
                    "convention": conv,
                    "checkpoint_id": cid,
                    "object": obj,
                    "status": r.get("status"),
                    "radius": r.get("radius"),
                    **{m: r.get(m) for m in MEASURES},
                    "S_vs_ellipsoid": skill(r.get(DICE), ell.get((conv, obj))),
                }
            )
    return sorted(
        rows, key=lambda r: (r["set"], r["convention"], r["checkpoint_id"], r["object"] or 0)
    )


def val_stats(results):
    """Return mean, median, P10 and P90 of every measure per checkpoint and convention on the validation set."""

    rows = []
    for (set_name, conv, cid), result in sorted(results.items()):
        if set_name != "val":
            continue
        n_all = len(result["rows"])
        row = {
            "convention": conv,
            "checkpoint_id": cid,
            "n_samples": n_all,
            "n_ok": sum(r.get("status") == "ok" for r in result["rows"]),
        }
        for m in MEASURES:
            s = stats(ok_values(result["rows"], m))
            row.update({f"{m}_{k}": s[k] for k in ("mean", "median", "p10", "p90")})
        dice = [
            r[DICE] if r.get("status") == "ok" and r.get(DICE) is not None else 0.0
            for r in result["rows"]
        ]
        row["shared_box_dice_mean_failures_as_0"] = float(np.mean(dice)) if dice else None
        rows.append(row)
    ell = {
        r["convention"]: r["shared_box_dice_mean"]
        for r in rows
        if r["checkpoint_id"] == "ellipsoid"
    }
    for row in rows:
        row["S_vs_ellipsoid_from_means"] = skill(
            row["shared_box_dice_mean"], ell.get(row["convention"])
        )
    return rows


def families_table(results, families):
    """Return the measures of every checkpoint per shape family on the validation set."""

    rows = []
    ids = sorted({cid for (s, _, cid) in results if s == "val"})
    for cid in ids:
        enforce, raw = results.get(("val", "enforce", cid)), results.get(("val", "raw", cid))
        by_family = defaultdict(lambda: {"enforce": {}, "raw": {}})
        for conv, result in (("enforce", enforce), ("raw", raw)):
            for r in (result or {}).get("rows", []):
                if r.get("status") == "ok":
                    by_family[family_of(r["sample"], families)][conv][r["sample"]] = r
                    by_family["All"][conv][r["sample"]] = r
        for family in [name for name, _ in families] + ["Other families", "All"]:
            data = by_family.get(family)
            if not data:
                continue
            e, w = data["enforce"], data["raw"]
            common = sorted(set(e) & set(w))
            gain = np.array(
                [
                    e[s][DICE] - w[s][DICE]
                    for s in common
                    if e[s].get(DICE) is not None and w[s].get(DICE) is not None
                ]
            )
            de, dw = stats(ok_values(e.values(), DICE)), stats(ok_values(w.values(), DICE))
            size_rows = list(w.values()) or list(e.values())
            rows.append(
                {
                    "checkpoint_id": cid,
                    "family": family,
                    "shapes": max(len(e), len(w)),
                    "dice_mean": de["mean"],
                    "dice_median": de["median"],
                    "dice_p10": de["p10"],
                    "dice_without_step_mean": dw["mean"],
                    "dice_without_step_p10": dw["p10"],
                    "step_gain_mean": gain.mean() if len(gain) else None,
                    "step_helps_share": float((gain > 0).mean()) if len(gain) else None,
                    "unit_box_mean": stats(ok_values(e.values(), UNIT_BOX))["mean"],
                    "side_official_mean": stats(ok_values(e.values(), SIDE_OFFICIAL))["mean"],
                    "side13_mean": stats(ok_values(e.values(), SIDE13))["mean"],
                    "rmax_over_R_mean": stats(ok_values(size_rows, "rmax_over_R"))["mean"],
                    "half_height_mean": stats(ok_values(size_rows, "half_height"))["mean"],
                }
            )
    return rows


def find_id(results, pattern, conv="enforce"):
    """Return the validation checkpoint ids that match a pattern."""

    ids = sorted(
        {cid for (s, c, cid) in results if s == "val" and c == conv and re.search(pattern, cid)}
    )
    return ids


def paired(results, pairs, families, n_boot):
    """Compare pairs of checkpoints shape by shape, with bootstrap intervals of the differences."""

    rows = []
    for label, run_pattern, ref_pattern in pairs:
        runs, refs = find_id(results, run_pattern), find_id(results, ref_pattern)
        if len(runs) != 1 or len(refs) != 1:
            print(
                f"  Pair '{label}' skipped: {run_pattern} -> {runs or 'none'}, {ref_pattern} -> {refs or 'none'}"
            )
            continue
        for conv in ("enforce", "raw"):
            a, b = results.get(("val", conv, runs[0])), results.get(("val", conv, refs[0]))
            if a is None or b is None:
                continue
            ra = {r["sample"]: r for r in a["rows"] if r.get("status") == "ok"}
            rb = {r["sample"]: r for r in b["rows"] if r.get("status") == "ok"}
            common = sorted(set(ra) & set(rb))
            d = np.array([ra[s][DICE] - rb[s][DICE] for s in common], float)
            if not len(d):
                continue
            boot = np.sort(np.random.default_rng(0).choice(d, (n_boot, len(d))).mean(axis=1))
            row = {
                "aspect": label,
                "run": runs[0],
                "reference": refs[0],
                "convention": conv,
                "shapes": len(d),
                "dice_run": float(np.mean([ra[s][DICE] for s in common])),
                "dice_reference": float(np.mean([rb[s][DICE] for s in common])),
                "delta_dice": d.mean(),
                "ci_low": boot[int(0.025 * n_boot)],
                "ci_high": boot[int(0.975 * n_boot) - 1],
                "better": int((d > 0).sum()),
                "worse": int((d < 0).sum()),
            }
            for m in (UNIT_BOX, SIDE_OFFICIAL, SIDE13, "rmax_over_R"):
                dm = [
                    ra[s][m] - rb[s][m]
                    for s in common
                    if ra[s].get(m) is not None and rb[s].get(m) is not None
                ]
                row[f"delta_{m}"] = float(np.mean(dm)) if dm else None
            for family in [name for name, _ in families] + ["Other families"]:
                df = [ra[s][DICE] - rb[s][DICE] for s in common if family_of(s, families) == family]
                row[f"delta_dice_{family}"] = float(np.mean(df)) if df else None
                row[f"shapes_{family}"] = len(df)
            row["bootstrap"] = n_boot
            rows.append(row)
    return rows


def runs_overview(roots, results):
    """Return one line per training run from inventory.csv."""

    rows_in = []
    for root in roots:
        path = Path(root) / "inventory.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as handle:
                rows_in = list(csv.DictReader(handle))
            break
    runs = defaultdict(list)
    for r in rows_in:
        runs[r["run"]].append(r)
    out = []
    for run, files in runs.items():
        epochs = [int(float(r["epoch"])) for r in files if number(r.get("epoch")) is not None]
        bests = [
            (number(r.get("best_voxel_score")), r)
            for r in files
            if number(r.get("best_voxel_score")) is not None
        ]
        best_file = next((r for r in files if r["kind"] == "best"), None)
        first = lambda key: next((r[key] for r in files if r.get(key) not in (None, "")), "")
        out.append(
            {
                "group": files[0]["group"],
                "run": run,
                "files": len(files),
                "epoch_min": min(epochs) if epochs else None,
                "epoch_max": max(epochs) if epochs else None,
                "best_voxel_score": max(b for b, _ in bests) if bests else None,
                "epoch_of_best_checkpoint": best_file["epoch"] if best_file else "",
                "train_size": first("train_size"),
                "val_size": first("val_size"),
                "decoder": first("decoder"),
                "num_freqs": first("num_freqs"),
                "latent_dim": first("latent_dim"),
                "temporal_blocks": first("temporal_blocks"),
                "frames": first("frames"),
                "lc_domain": first("lc_domain"),
                #Checkpoints of this run with results; inventory.csv only has the last run.
                "evaluated": len(
                    {k[2] for k, res in results.items() if res["line"].get("run") == run}
                ),
            }
        )
    return sorted(out, key=lambda r: (r["group"], r["run"]))


def val_examples(results, pattern, out_dir):
    """Write the validation shapes at the 90th, 50th and 10th percentile of the Dice."""
    for cid in find_id(results, pattern):
        rows = [
            r
            for r in results[("val", "enforce", cid)]["rows"]
            if r.get("status") == "ok" and r.get(DICE) is not None
        ]
        if not rows:
            continue
        dice = np.array([r[DICE] for r in rows])
        picks = []
        for q in (90, 50, 10):
            target = np.percentile(dice, q)
            r = rows[int(np.argmin(np.abs(dice - target)))]
            picks.append((q, r))
        path = out_dir / f"val_examples_{cid}.txt"
        path.write_text("".join(f"{r['sample']}\n" for _, r in picks), encoding="utf-8")
        print(
            f"  {path}: "
            + ", ".join(
                f"P{q} {Path(str(r['sample'])).parent.name}/{Path(str(r['sample'])).name} "
                f"Dice {r[DICE]:.3f}"
                for q, r in picks
            )
        )


def print_summary(results, val_rows, fam_rows, pair_rows, object_rows):
    """Print the main tables to the console."""

    print("\nVal (enforce = with convention step): mean / median / P10")
    for row in val_rows:
        if row["convention"] == "enforce" and re.search(r"__best|__final", row["checkpoint_id"]):
            print(
                f"  {row['checkpoint_id']:<36} Dice {f3(row['shared_box_dice_mean'])} / "
                f"{f3(row['shared_box_dice_median'])} / {f3(row['shared_box_dice_p10'])}   "
                f"official side view {f3(row['official_projection_mean'])} / {f3(row['official_projection_median'])}"
                f" / {f3(row['official_projection_p10'])}"
            )
    if pair_rows:
        print("\nPaired comparisons (enforce): delta Dice [95 % CI] better/shapes")
        for r in pair_rows:
            if r["convention"] == "enforce":
                print(
                    f"  {r['aspect']:<28} {r['run']} - {r['reference']}: {r['delta_dice']:+.4f} "
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['better']}/{r['shapes']}"
                )
    hac = [r for r in object_rows if r["convention"] == "enforce" and r["status"] == "ok"]
    if hac:
        print("\nObjects (enforce): Dice | official side view")
        table = defaultdict(dict)
        for r in hac:
            table[(r["set"], r["checkpoint_id"])][r["object"]] = (r.get(DICE), r.get(SIDE_OFFICIAL))
        for (set_name, cid), objs in sorted(table.items()):
            print(
                f"  [{set_name}] {cid:<32} "
                + "  ".join(f"{o}: {f3(v[0])} | {f3(v[1])}" for o, v in sorted(objs.items()))
            )


def main():
    """Read all evaluations and write the tables."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--results",
        nargs="+",
        default=["evaluation_results/all_checkpoints", "evaluation_results/meshes"],
    )
    p.add_argument("--out", help="output folder (default: <first results folder>/tables)")
    p.add_argument("--families", help="file with the batch numbers of each family (see above)")
    p.add_argument(
        "--pair", action="append", default=[], help='"LABEL=RUN_REGEX:REF_REGEX" (repeat)'
    )
    p.add_argument("--no-default-pairs", action="store_true")
    p.add_argument(
        "--n-boot", type=int, default=4000, help="bootstrap resamples (compare_runs.py: 4000)"
    )
    p.add_argument(
        "--examples-for",
        default=r"^G_blender__best",
        help="checkpoint id regex for val_examples_*.txt",
    )
    args = p.parse_args()
    roots = [Path(r) for r in args.results if Path(r).is_dir()]
    if not roots:
        raise SystemExit(f"None of the folders {args.results} exists.")
    out = Path(args.out) if args.out else roots[0] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results = load_results(roots)
    print(f"{len(results)} evaluations read from {', '.join(map(str, roots))}")
    families = read_families(args.families)
    pairs = ([] if args.no_default_pairs else DEFAULT_PAIRS) + [
        (s.split("=", 1)[0], *s.split("=", 1)[1].split(":", 1)) for s in args.pair
    ]
    val_samples = {
        r["sample"] for (s, _, _), res in results.items() if s == "val" for r in res["rows"]
    }
    census = defaultdict(int)
    for sample in val_samples:
        census[batch_number(sample)] += 1
    if census:
        print(
            "Validation shapes per batch (for --families): "
            + ", ".join(
                f"{b}:{n}"
                for b, n in sorted(census.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))
            )
        )
        write_csv(
            out / "val_batches.csv",
            [
                {"batch": b, "shapes": n, "family": family_of(f"batch{b}", families)}
                for b, n in sorted(census.items(), key=lambda kv: kv[0] or 0)
            ],
        )
    object_rows, val_rows = by_object(results), val_stats(results)
    fam_rows, pair_rows = families_table(results, families), paired(
        results, pairs, families, args.n_boot
    )
    merged = sorted(
        (res["line"] for res in results.values() if res["line"]),
        key=lambda r: (r.get("set", ""), r.get("convention", ""), r.get("checkpoint_id", "")),
    )
    for name, rows in (
        ("summary_all.csv", merged),
        ("by_object.csv", object_rows),
        ("val_stats.csv", val_rows),
        ("families.csv", fam_rows),
        ("paired.csv", pair_rows),
        ("runs_overview.csv", runs_overview(roots, results)),
    ):
        if rows:
            write_csv(out / name, rows)
    val_examples(results, args.examples_for, out)
    print_summary(results, val_rows, fam_rows, pair_rows, object_rows)
    print(f"\nAlles in {out}")


if __name__ == "__main__":
    main()
