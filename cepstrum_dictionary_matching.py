#!/usr/bin/env python3
"""
Cepstrum-based dictionary matching using cosine-similarity screening
followed by non-negative LASSO sparse reconstruction.

This script is a cleaned public version of the core dictionary-matching
workflow used in the associated study. The matching algorithm itself is
kept unchanged from the analysis notebook:

    experimental cepstrum
        -> zero-mean + L2 normalization
        -> cosine similarity against the full dictionary
        -> retain Top-K candidates
        -> non-negative LASSO on the Top-K dictionary
        -> select the entry with the largest LASSO coefficient
        -> output structure, orientation, rotation, confidence, and error

Default parameters used in the manuscript:
    TOPK = 30
    LASSO alpha = 6.0e-5
    positive coefficients = True
    max_iter = 5000

Expected files
--------------
1. Dictionary (.npy)
   Shape: (N_dictionary, N_pixels)

2. Dictionary metadata (.csv)
   One row per dictionary entry, with columns:
       structure, orientation, rotation

3. Experimental 4D cepstrum (.npy)
   Shape:
       (cep_y, cep_x, scan_y, scan_x)

   For the manuscript workflow:
       (81, 81, scan_y, scan_x)

Outputs
-------
NumPy:
    structure.npy       object/string structure labels
    orientation.npy
    rotation.npy
    confidence.npy
    error.npy
    best_dict_index.npy

TIFF:
    structure.tif       integer-coded structure map
    orientation.tif
    rotation.tif
    confidence.tif
    error.tif
    best_dict_index.tif

A structure-label lookup table is also written as:
    structure_id_table.csv

Example
-------
python cepstrum_dictionary_matching.py \
    --dictionary dictionary.npy \
    --metadata dictionary_index_table.csv \
    --experiment cepstrum_4d.npy \
    --output-dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from tifffile import imwrite
from tqdm import tqdm


TOPK_DEFAULT = 30
ALPHA_DEFAULT = 6.0e-5
MAX_ITER_DEFAULT = 5000
EPS = 1.0e-12


def normalize_dictionary(dictionary: np.ndarray) -> np.ndarray:
    """
    Zero-center and L2-normalize each dictionary entry, then transpose to
    shape (N_pixels, N_dictionary) for efficient cosine-similarity evaluation.
    """
    d = np.asarray(dictionary, dtype=np.float64).copy()

    if d.ndim != 2:
        raise ValueError(
            "Dictionary must have shape (N_dictionary, N_pixels); "
            f"got {d.shape}"
        )

    d -= np.mean(d, axis=1, keepdims=True)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + EPS

    return d.T


def normalize_experimental_vector(vector: np.ndarray) -> np.ndarray:
    """Zero-center and L2-normalize one flattened experimental cepstrum."""
    c = np.asarray(vector, dtype=np.float64).copy()
    c -= np.mean(c)
    c /= np.linalg.norm(c) + EPS
    return c


def make_structure_id_map(structure_labels: np.ndarray) -> dict[str, int]:
    """
    Create the integer structure mapping used for TIFF output.

    The historical labels used in the analysis are retained when present:
        si=0, ro=1, te=2, tc=3, wu=4, hx=5

    Any additional labels are assigned subsequent integer IDs.
    """
    preferred = {
        "si": 0,
        "ro": 1,
        "te": 2,
        "tc": 3,
        "wu": 4,
        "hx": 5,
    }

    labels = [str(v).lower() for v in structure_labels]
    unique_labels = list(dict.fromkeys(labels))

    mapping: dict[str, int] = {}
    used_ids: set[int] = set()

    for label in unique_labels:
        if label in preferred:
            mapping[label] = preferred[label]
            used_ids.add(preferred[label])

    next_id = 0
    for label in unique_labels:
        if label in mapping:
            continue
        while next_id in used_ids:
            next_id += 1
        mapping[label] = next_id
        used_ids.add(next_id)

    return mapping


def run_matching(
    dictionary_path: Path,
    metadata_path: Path,
    experiment_path: Path,
    output_dir: Path,
    topk: int = TOPK_DEFAULT,
    alpha: float = ALPHA_DEFAULT,
    max_iter: int = MAX_ITER_DEFAULT,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Load and normalize dictionary
    # ---------------------------------------------------------
    print("Loading dictionary...")
    dictionary_raw = np.load(dictionary_path)
    print("Dictionary shape:", dictionary_raw.shape)

    n_dict, n_pix = dictionary_raw.shape
    d = normalize_dictionary(dictionary_raw)
    # d shape: (N_pixels, N_dictionary)

    # ---------------------------------------------------------
    # Load metadata
    # ---------------------------------------------------------
    print("Loading dictionary metadata...")
    metadata = pd.read_csv(metadata_path)

    required_columns = {"structure", "orientation", "rotation"}
    missing = required_columns.difference(metadata.columns)
    if missing:
        raise ValueError(
            "Metadata CSV is missing required column(s): "
            + ", ".join(sorted(missing))
        )

    if len(metadata) != n_dict:
        raise ValueError(
            f"Metadata contains {len(metadata)} rows but dictionary "
            f"contains {n_dict} entries."
        )

    structure_lookup = metadata["structure"].values
    orientation_lookup = metadata["orientation"].values
    rotation_lookup = metadata["rotation"].values

    # ---------------------------------------------------------
    # Load experimental cepstrum
    # ---------------------------------------------------------
    print("Loading experimental cepstrum data...")
    cep_exp = np.load(experiment_path)
    print("Original shape:", cep_exp.shape)

    if cep_exp.ndim != 4:
        raise ValueError(
            "Experimental cepstrum must have shape "
            "(cep_y, cep_x, scan_y, scan_x); "
            f"got {cep_exp.shape}"
        )

    # Same axis reorder as the original analysis notebook:
    # (cep_y, cep_x, scan_y, scan_x)
    #     -> (scan_y, scan_x, cep_y, cep_x)
    cep_exp = np.transpose(cep_exp, (2, 3, 0, 1))

    scan_y, scan_x, cep_y, cep_x = cep_exp.shape
    n_exp_pix = cep_y * cep_x

    print("Reordered shape:", cep_exp.shape)
    print("scan_y:", scan_y)
    print("scan_x:", scan_x)
    print("cepstrum pixels:", n_exp_pix)
    print("dictionary pixels:", d.shape[0])

    if n_exp_pix != d.shape[0]:
        raise ValueError(
            "Experimental cepstrum size and dictionary feature size do not match: "
            f"{n_exp_pix} vs {d.shape[0]}."
        )

    if topk <= 0:
        raise ValueError("topk must be positive.")

    topk = min(topk, n_dict)

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------
    structure_map = np.empty((scan_y, scan_x), dtype=object)
    structure_map[:] = ""

    orientation_map = np.zeros((scan_y, scan_x), dtype=np.int16)
    rotation_map = np.zeros((scan_y, scan_x), dtype=np.int16)

    confidence_map = np.zeros((scan_y, scan_x), dtype=np.float32)
    error_map = np.zeros((scan_y, scan_x), dtype=np.float32)

    best_dict_index_map = np.full(
        (scan_y, scan_x), -1, dtype=np.int32
    )

    # ---------------------------------------------------------
    # Matching loop
    # ---------------------------------------------------------
    print("Start matching...")

    for iy in tqdm(range(scan_y), desc="scan rows"):

        for ix in range(scan_x):

            # Experimental cepstrum
            c_exp = cep_exp[iy, ix].flatten()
            c_exp = normalize_experimental_vector(c_exp)

            # Cosine similarity against the entire dictionary
            similarity = d.T @ c_exp

            # Top-K candidate screening.
            # np.argsort is intentionally retained to reproduce
            # the original analysis workflow.
            idx_topk = np.argsort(similarity)[-topk:]

            d_topk = d[:, idx_topk]

            # Non-negative LASSO sparse reconstruction
            lasso = Lasso(
                alpha=alpha,
                positive=True,
                max_iter=max_iter,
            )

            lasso.fit(d_topk, c_exp)
            weights = lasso.coef_

            # Original workflow: if all coefficients are zero,
            # leave this scan position unmatched.
            if np.sum(weights) == 0:
                continue

            # Final solution = largest LASSO coefficient
            best_local = int(np.argmax(weights))
            best_global = int(idx_topk[best_local])

            structure_map[iy, ix] = structure_lookup[best_global]
            orientation_map[iy, ix] = orientation_lookup[best_global]
            rotation_map[iy, ix] = rotation_lookup[best_global]
            best_dict_index_map[iy, ix] = best_global

            # Reconstruction error
            reconstruction = d_topk @ weights
            error = np.linalg.norm(c_exp - reconstruction)

            # Normalized maximum coefficient used as confidence
            confidence = np.max(weights) / np.sum(weights)

            error_map[iy, ix] = error
            confidence_map[iy, ix] = confidence

    # ---------------------------------------------------------
    # Save NumPy outputs
    # ---------------------------------------------------------
    print("Saving NumPy outputs...")

    np.save(output_dir / "structure.npy", structure_map)
    np.save(output_dir / "orientation.npy", orientation_map)
    np.save(output_dir / "rotation.npy", rotation_map)
    np.save(output_dir / "confidence.npy", confidence_map)
    np.save(output_dir / "error.npy", error_map)
    np.save(output_dir / "best_dict_index.npy", best_dict_index_map)

    # ---------------------------------------------------------
    # Integer structure map for TIFF output
    # ---------------------------------------------------------
    structure_id_map = make_structure_id_map(structure_lookup)

    structure_map_int = np.full(
        (scan_y, scan_x), -1, dtype=np.int16
    )

    for label, structure_id in structure_id_map.items():
        mask = np.vectorize(
            lambda value: str(value).lower() == label
        )(structure_map)
        structure_map_int[mask] = structure_id

    structure_table = pd.DataFrame(
        sorted(structure_id_map.items(), key=lambda x: x[1]),
        columns=["structure", "structure_id"],
    )
    structure_table.to_csv(
        output_dir / "structure_id_table.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Save TIFF outputs
    # ---------------------------------------------------------
    print("Saving TIFF outputs...")

    imwrite(
        output_dir / "structure.tif",
        structure_map_int.astype(np.int16),
    )
    imwrite(
        output_dir / "orientation.tif",
        orientation_map.astype(np.int16),
    )
    imwrite(
        output_dir / "rotation.tif",
        rotation_map.astype(np.int16),
    )
    imwrite(
        output_dir / "confidence.tif",
        confidence_map.astype(np.float32),
    )
    imwrite(
        output_dir / "error.tif",
        error_map.astype(np.float32),
    )
    imwrite(
        output_dir / "best_dict_index.tif",
        best_dict_index_map.astype(np.int32),
    )

    # ---------------------------------------------------------
    # Final report
    # ---------------------------------------------------------
    matched_pixels = np.sum(best_dict_index_map >= 0)

    print("Matching finished successfully.")
    print(
        "Matched pixels:",
        matched_pixels,
        "/",
        best_dict_index_map.size,
    )
    print("Results saved to:", output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cepstrum dictionary matching using cosine-similarity "
            "Top-K screening and non-negative LASSO."
        )
    )

    parser.add_argument(
        "--dictionary",
        type=Path,
        required=True,
        help="Dictionary .npy file, shape (N_dictionary, N_pixels).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help=(
            "Dictionary metadata CSV with columns: "
            "structure, orientation, rotation."
        ),
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        required=True,
        help=(
            "Experimental 4D cepstrum .npy file, shape "
            "(cep_y, cep_x, scan_y, scan_x)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory in which output maps will be saved.",
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=TOPK_DEFAULT,
        help=f"Number of cosine-similarity candidates retained (default: {TOPK_DEFAULT}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA_DEFAULT,
        help=f"LASSO regularization parameter (default: {ALPHA_DEFAULT:g}).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=MAX_ITER_DEFAULT,
        help=f"Maximum LASSO iterations (default: {MAX_ITER_DEFAULT}).",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    for path, label in (
        (args.dictionary, "dictionary"),
        (args.metadata, "metadata"),
        (args.experiment, "experiment"),
    ):
        if not path.exists():
            parser.error(f"{label} file does not exist: {path}")

    run_matching(
        dictionary_path=args.dictionary,
        metadata_path=args.metadata,
        experiment_path=args.experiment,
        output_dir=args.output_dir,
        topk=args.topk,
        alpha=args.alpha,
        max_iter=args.max_iter,
    )


if __name__ == "__main__":
    main()
