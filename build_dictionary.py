#!/usr/bin/env python3
"""
Assemble individual cepstrum templates into the dictionary matrix used by
cepstrum_dictionary_matching.py.

The original analysis workflow sorted all template .npy files by filename,
flattened each 2D cepstrum image, stacked them into one matrix, and generated
a metadata table from the filenames. This script reproduces that procedure.

Expected filename convention
----------------------------
    <structure><orientation>_<rotation>.npy

Examples:
    ro100_000.npy
    ro100_001.npy
    wu212_037.npy
    hx100_179.npy

The structure label is two characters (ro, te, tc, wu, hx, si, ...).
The orientation is the remaining integer part of the first token.
The rotation is the final underscore-separated integer token.

Files may be stored directly in --input-dir or in subdirectories; recursive
search is used by default so that output from generate_dictionary_cepstra.py
can be assembled directly.

Outputs
-------
dictionary.npy
    Shape: (N_dictionary, N_pixels)

dictionary_index_table.csv
    Columns: index, structure, orientation, rotation, filename

Example
-------
python build_dictionary.py \
    --input-dir ./dictionary_templates \
    --output-dir ./dictionary
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


FILENAME_RE = re.compile(
    r"^(?P<structure>[A-Za-z]{2})(?P<orientation>\d+)_(?P<rotation>\d+)$"
)


def parse_template_name(path: Path) -> tuple[str, int, int]:
    """Parse structure, orientation, and rotation from one template filename."""
    stem = path.stem
    match = FILENAME_RE.match(stem)

    if match is None:
        raise ValueError(
            f"Cannot parse dictionary template filename '{path.name}'. "
            "Expected e.g. ro100_000.npy or wu212_037.npy."
        )

    structure = match.group("structure").lower()
    orientation = int(match.group("orientation"))
    rotation = int(match.group("rotation"))

    return structure, orientation, rotation


def find_template_files(input_dir: Path, recursive: bool = True) -> list[Path]:
    """Return a deterministically sorted list of template .npy files."""
    iterator = input_dir.rglob("*.npy") if recursive else input_dir.glob("*.npy")

    files = []
    for path in iterator:
        # Skip common intermediate products if they are inside the same tree.
        if "_intermediate" in path.parts:
            continue

        # Only include files that match the dictionary-template naming convention.
        # This prevents dictionary.npy or unrelated arrays from being re-ingested.
        if FILENAME_RE.match(path.stem):
            files.append(path)

    # Match the historical workflow as closely as possible:
    # sort primarily by basename, then by full path as deterministic tie-breaker.
    files.sort(key=lambda p: (p.name, str(p)))

    return files


def build_dictionary(
    input_dir: Path,
    output_dir: Path,
    recursive: bool = True,
) -> tuple[Path, Path]:
    files = find_template_files(input_dir, recursive=recursive)

    if not files:
        raise FileNotFoundError(
            f"No dictionary-template .npy files matching "
            f"'<structure><orientation>_<rotation>.npy' were found in {input_dir}"
        )

    print(f"Found {len(files)} dictionary templates.")

    first = np.load(files[0])
    if first.ndim != 2:
        raise ValueError(
            f"Dictionary template must be a 2D image; "
            f"{files[0]} has shape {first.shape}"
        )

    image_shape = first.shape
    n_pixels = first.size

    dictionary = np.empty((len(files), n_pixels), dtype=np.float32)
    metadata_rows = []

    for index, path in enumerate(files):
        image = np.load(path)

        if image.ndim != 2:
            raise ValueError(
                f"Dictionary template must be 2D; "
                f"{path} has shape {image.shape}"
            )

        if image.shape != image_shape:
            raise ValueError(
                "All dictionary templates must have identical image dimensions. "
                f"Expected {image_shape}, but {path} has {image.shape}."
            )

        if not np.all(np.isfinite(image)):
            raise ValueError(f"Non-finite values found in {path}.")

        structure, orientation, rotation = parse_template_name(path)

        dictionary[index] = image.astype(np.float32, copy=False).ravel()

        metadata_rows.append(
            {
                "index": index,
                "structure": structure,
                "orientation": orientation,
                "rotation": rotation,
                "filename": path.name,
            }
        )

    metadata = pd.DataFrame(metadata_rows)

    output_dir.mkdir(parents=True, exist_ok=True)

    dictionary_path = output_dir / "dictionary.npy"
    metadata_path = output_dir / "dictionary_index_table.csv"

    np.save(dictionary_path, dictionary)
    metadata.to_csv(metadata_path, index=False)

    print("Dictionary saved:", dictionary_path)
    print("Dictionary shape:", dictionary.shape)
    print("Template image shape:", image_shape)
    print("Metadata saved:", metadata_path)

    return dictionary_path, metadata_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Assemble individual 2D cepstrum templates into dictionary.npy."
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing individual dictionary-template .npy files.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for dictionary.npy and dictionary_index_table.csv.",
    )
    p.add_argument(
        "--non-recursive",
        action="store_true",
        help="Search only --input-dir itself instead of all subdirectories.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {args.input_dir}")

    build_dictionary(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        recursive=not args.non_recursive,
    )


if __name__ == "__main__":
    main()
