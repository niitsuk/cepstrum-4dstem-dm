#!/usr/bin/env python3
"""
Construct half pole figures from cepstrum-DM structure/orientation/rotation maps.

This is a cleaned public implementation of the final pole-figure convention
used in the associated manuscript.

Coordinate convention
---------------------
+z : electron-beam direction
+y : film-growth direction / pole-figure center
+x : in-plane direction in the cross-sectional specimen

For each probe position:
1. A reference crystallographic pole vector v0 = (x0, y0, z0) is obtained
   from the orientation reference table.
2. The measured in-plane rotation is applied about +z.
3. Opposite crystallographic directions are folded to the upper hemisphere:
       if y < 0: v -> -v
4. Because the cepstrum analysis cannot distinguish the sign of the
   beam-direction component:
       z -> |z|
5. Pole coordinates are calculated as
       alpha = arccos(y)
       phi   = atan2(-x, z)
       r     = sqrt(2) * sin(alpha / 2)
   and
       Xpf = r * sin(phi)
       Ypf = r * cos(phi)

The resulting half pole figure spans phi = -90 to +90 degrees.

Axis-reference CSV
------------------
Always required:
    structure, orientation,
    c_x0,  c_y0,  c_z0,
    a1_x0, a1_y0, a1_z0,
    a2_x0, a2_y0, a2_z0

Required only for the hexagonal a-axis family (--family a):
    a3_x0, a3_y0, a3_z0

Thus, a3 may be blank/NaN for cubic/RS-derived structures.

Examples
--------
WZ <0001>:
python pole_figure_analysis.py \
    --structure structure.tif \
    --orientation orientation.tif \
    --rotation rotation.tif \
    --axis-table axis_reference_table.csv \
    --phase wu --phase-id 4 --family c \
    --output-dir PF_WZ_c

WZ <11-20>-type a-axis family:
python pole_figure_analysis.py ... --phase wu --phase-id 4 --family a

RS <100> family:
python pole_figure_analysis.py ... --phase ro --phase-id 1 --family 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from tifffile import imread


EPS = 1.0e-12


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def rotate_about_z(vectors, rotation_deg):
    """Right-hand rotation of one or more vectors about global +z."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    a = np.deg2rad(rotation_deg)
    ca, sa = np.cos(a), np.sin(a)

    x0, y0, z0 = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    x = x0 * ca - y0 * sa
    y = x0 * sa + y0 * ca
    z = z0
    return normalize(np.column_stack((x, y, z)))


def unique_directions(vectors, decimals=10):
    """Remove duplicate parallel vectors while retaining opposite poles."""
    v = normalize(np.asarray(vectors, dtype=np.float64))
    rounded = np.round(v, decimals=decimals)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    return v[np.sort(idx)]


def pole_family_from_row(row, family):
    """
    Construct crystallographically equivalent reference poles from c/a axes.

    Supported families:
      c       : ±c
      a       : ±a1, ±a2, ±a3
      100     : ±c, ±a1, ±a2  (three orthogonal cubic <100> axes)
      110     : all ± normalized pairwise sums/differences of c,a1,a2
      111     : all ± normalized combinations ±c ±a1 ±a2
    """
    c = normalize(np.array([row.c_x0, row.c_y0, row.c_z0], dtype=float))
    a1 = normalize(np.array([row.a1_x0, row.a1_y0, row.a1_z0], dtype=float))
    a2 = normalize(np.array([row.a2_x0, row.a2_y0, row.a2_z0], dtype=float))

    if family == "c":
        vecs = [c, -c]

    elif family == "a":
        a3 = np.array([row.a3_x0, row.a3_y0, row.a3_z0], dtype=float)
        if not np.all(np.isfinite(a3)):
            raise ValueError(
                f"a3 is missing for structure={row.structure}, "
                f"orientation={row.orientation}; --family a requires a3."
            )
        a3 = normalize(a3)

        vecs = []
        for a in (a1, a2, a3):
            vecs.extend([a, -a])

    elif family == "100":
        # The orientation-reference table uses c/a1/a2 as the three
        # orthogonal cubic axes for RS-derived structures.
        vecs = []
        for a in (c, a1, a2):
            vecs.extend([a, -a])

    elif family == "110":
        axes = (c, a1, a2)
        vecs = []
        for i in range(3):
            for j in range(i + 1, 3):
                for s in (-1.0, 1.0):
                    v = axes[i] + s * axes[j]
                    vecs.extend([v, -v])

    elif family == "111":
        vecs = []
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    vecs.append(s0 * c + s1 * a1 + s2 * a2)

    else:
        raise ValueError(f"Unsupported pole family: {family}")

    return unique_directions(vecs)


def build_axis_lookup(axis_table, phase, family):
    df = pd.read_csv(axis_table)
    df["structure"] = df["structure"].astype(str).str.lower()
    df["orientation"] = df["orientation"].astype(int)

    required = [
        "structure", "orientation",
        "c_x0", "c_y0", "c_z0",
        "a1_x0", "a1_y0", "a1_z0",
        "a2_x0", "a2_y0", "a2_z0",
    ]
    if family == "a":
        required += ["a3_x0", "a3_y0", "a3_z0"]

    missing = [x for x in required if x not in df.columns]
    if missing:
        raise ValueError(f"Axis table is missing columns: {missing}")

    sub = df[df["structure"] == phase.lower()]
    if sub.empty:
        raise ValueError(f"No axis-table rows found for phase '{phase}'.")

    if family == "a":
        a3_cols = ["a3_x0", "a3_y0", "a3_z0"]
        bad = sub[a3_cols].isna().any(axis=1)
        if bad.any():
            examples = sub.loc[bad, ["structure", "orientation"]].head()
            raise ValueError(
                "--family a requires finite a3 vectors. Missing values found, e.g.:\n"
                + examples.to_string(index=False)
            )

    return {
        int(row.orientation): pole_family_from_row(row, family)
        for row in sub.itertuples(index=False)
    }


def collect_vectors(structure, orientation, rotation, phase_id, lookup, y_min=None, y_max=None):
    """Collect rotated crystallographic poles from selected map pixels."""
    if not (structure.shape == orientation.shape == rotation.shape):
        raise ValueError("structure/orientation/rotation map shapes do not match.")

    h, w = structure.shape
    yy = np.arange(h)[:, None]

    mask = structure == phase_id
    if y_min is not None:
        mask &= yy >= y_min
    if y_max is not None:
        mask &= yy <= y_max

    ys, xs = np.nonzero(mask)
    vectors = []

    for iy, ix in zip(ys, xs):
        ori = int(orientation[iy, ix])
        if ori not in lookup:
            continue

        vectors.append(
            rotate_about_z(lookup[ori], float(rotation[iy, ix]))
        )

    if not vectors:
        raise ValueError("No valid pole vectors were found for the selected region.")

    return np.vstack(vectors), len(ys)


def half_fold(vectors):
    """
    Apply the final folding convention used in the manuscript.

    First invert the complete pole vector when y < 0. Then fold only z
    to represent the unresolved +z/-z beam-direction ambiguity.
    """
    v = normalize(vectors).copy()

    lower = v[:, 1] < 0
    v[lower] *= -1.0

    v[:, 2] = np.abs(v[:, 2])
    return normalize(v)


def lambert_projection(vectors):
    """Convert folded unit vectors to half-pole-figure Lambert coordinates."""
    v = half_fold(vectors)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]

    alpha = np.arccos(np.clip(y, -1.0, 1.0))
    phi = np.arctan2(-x, z)
    r = np.sqrt(2.0) * np.sin(alpha / 2.0)

    valid = (
        np.isfinite(r) &
        np.isfinite(phi) &
        (y >= -1e-9) &
        (r >= 0.0) &
        (r <= 1.0 + 1e-9) &
        (phi >= -np.pi / 2.0 - 1e-9) &
        (phi <=  np.pi / 2.0 + 1e-9)
    )

    r, phi, alpha = r[valid], phi[valid], alpha[valid]
    xpf = r * np.sin(phi)
    ypf = r * np.cos(phi)

    return xpf, ypf, r, phi, alpha


def density_map(xpf, ypf, bins=60, smooth_sigma=1.4):
    """Generate a smoothed population-density map on the half PF."""
    edges = np.linspace(-1.0, 1.0, bins + 1)
    hist, xedges, yedges = np.histogram2d(xpf, ypf, bins=(edges, edges))

    # Remove bins outside the upper half unit disk.
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    valid = (xx * xx + yy * yy <= 1.0 + EPS) & (yy >= -EPS)
    hist[~valid] = 0.0

    if smooth_sigma > 0:
        hist = gaussian_filter(hist, sigma=smooth_sigma)
        hist[~valid] = np.nan

    return hist, xedges, yedges


def save_points_csv(path, xpf, ypf, r, phi, alpha):
    pd.DataFrame({
        "Xpf": xpf,
        "Ypf": ypf,
        "r": r,
        "phi_deg": np.degrees(phi),
        "alpha_deg": np.degrees(alpha),
    }).to_csv(path, index=False)


def plot_pf(hist, xedges, yedges, output, gamma=2.0, dpi=300):
    """Save a simple half-pole-figure density image."""
    fig, ax = plt.subplots(figsize=(6, 3.6))

    data = np.array(hist, copy=True)
    finite = np.isfinite(data)
    if np.any(finite) and np.nanmax(data) > 0:
        data[finite] = (data[finite] / np.nanmax(data)) ** (1.0 / gamma)

    ax.imshow(
        data.T,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        aspect="equal",
        interpolation="nearest",
    )

    theta = np.linspace(0, np.pi, 500)
    ax.plot(np.cos(theta), np.sin(theta), linewidth=1.0)
    ax.plot([-1, 1], [0, 0], linewidth=1.0)

    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description="Construct half pole figures from cepstrum-DM maps."
    )
    p.add_argument("--structure", type=Path, required=True)
    p.add_argument("--orientation", type=Path, required=True)
    p.add_argument("--rotation", type=Path, required=True)
    p.add_argument("--axis-table", type=Path, required=True)
    p.add_argument("--phase", required=True, help="Axis-table phase label, e.g. wu, ro, te, tc.")
    p.add_argument("--phase-id", type=int, required=True, help="Integer phase ID in structure.tif.")
    p.add_argument(
        "--family", choices=["c", "a", "100", "110", "111"], required=True,
        help="Crystallographic pole family."
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--y-min", type=int, default=None)
    p.add_argument("--y-max", type=int, default=None)
    p.add_argument("--bins", type=int, default=60)
    p.add_argument("--smooth-sigma", type=float, default=1.4)
    p.add_argument("--gamma", type=float, default=2.0)
    args = p.parse_args()

    structure = np.squeeze(imread(args.structure)).astype(np.int16)
    orientation = np.squeeze(imread(args.orientation)).astype(np.int32)
    rotation = np.squeeze(imread(args.rotation)).astype(np.float64)

    if structure.ndim != 2 or orientation.ndim != 2 or rotation.ndim != 2:
        raise ValueError("Input TIFFs must be 2D numerical maps.")

    lookup = build_axis_lookup(args.axis_table, args.phase, args.family)

    vectors, selected_pixels = collect_vectors(
        structure, orientation, rotation,
        args.phase_id, lookup,
        y_min=args.y_min, y_max=args.y_max,
    )

    xpf, ypf, r, phi, alpha = lambert_projection(vectors)
    hist, xedges, yedges = density_map(
        xpf, ypf, bins=args.bins, smooth_sigma=args.smooth_sigma
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.phase}_{args.family}"

    save_points_csv(
        args.output_dir / f"{prefix}_pole_points.csv",
        xpf, ypf, r, phi, alpha
    )
    np.save(args.output_dir / f"{prefix}_density.npy", hist)
    plot_pf(
        hist, xedges, yedges,
        args.output_dir / f"{prefix}_pole_figure.png",
        gamma=args.gamma,
    )

    print("Selected map pixels:", selected_pixels)
    print("Projected pole points:", len(xpf))
    print("Output:", args.output_dir)


if __name__ == "__main__":
    main()
