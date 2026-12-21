"""Store the lightcurves of all samples in data/lc_cache.npy and their order in data/lc_cache.txt.

Run it again whenever samples are added or removed. The optional arguments are a folder with the
curves of render_blender_like.py --out-dir (only samples complete there) and the output file name.

Usage:
    python scripts/build_lc_cache.py
    python scripts/build_lc_cache.py data/curves_ortho lc_cache_ortho.npy
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lightcurve_fips.data.datasets import AsteroidSDFPointDatasetCombined
from lightcurve_fips.data.lightcurves import load_lightcurve


def load(args):
    """Load the binary and intensity lightcurves of one sample."""

    folder, bin_name, intens_name = args
    folder = Path(folder)
    return np.stack(
        [load_lightcurve(folder / bin_name), load_lightcurve(folder / intens_name)], axis=0
    )


if __name__ == "__main__":
    dataset = AsteroidSDFPointDatasetCombined("data/dataset", n_points=8192)
    curves = ROOT / sys.argv[1] if len(sys.argv) > 1 else None
    samples = dataset.samples
    if curves is not None:
        samples = [
            s
            for s in samples
            if (curves / s["folder"].relative_to(dataset.root) / "lc_blender.json").is_file()
        ]
    jobs = [
        (
            str(curves / s["folder"].relative_to(dataset.root) if curves else s["folder"]),
            s["lc_bin"],
            s["lc_intens"],
        )
        for s in samples
    ]
    first = load(jobs[0])
    out = ROOT / "data" / (sys.argv[2] if len(sys.argv) > 2 else "lc_cache.npy")
    cache = np.lib.format.open_memmap(
        out, mode="w+", dtype=np.float32, shape=(len(jobs), *first.shape)
    )
    with ProcessPoolExecutor(max_workers=32) as pool:
        for n, lc in enumerate(pool.map(load, jobs, chunksize=64)):
            cache[n] = lc
            if n % 10000 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    cache.flush()
    out.with_suffix(".txt").write_text(
        "\n".join(str(s["folder"].relative_to(dataset.root)) for s in samples), encoding="utf-8"
    )
    print(f"Saved {out} ({cache.nbytes / 1e9:.1f} GB, {len(jobs)} samples)")
