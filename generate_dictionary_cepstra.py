#!/usr/bin/env python3
"""
Generate cepstral dictionary templates from simulated CBED patterns.

Pipeline
--------
1. Read a simulated CBED pattern (TIFF).
2. Clip low intensities and apply a logarithmic transform.
3. Remove low-frequency background with a Gaussian filter.
4. Apply a Gaussian window.
5. Zero-pad and calculate the 2D cepstrum.
6. Crop the central cepstrum region.
7. Rescale the cepstrum.
8. Apply a Fermi-type radial envelope.
9. Crop to the final template size.
10. Apply an annular mask, subtract the masked-region mean, and L2-normalize.
11. Generate in-plane rotations from 0 to 179 degrees.

The default parameters reproduce the 81 x 81 dictionary-template workflow
used in the associated manuscript. Parameters can be changed from the
command line for other acquisition/simulation settings.

Example
-------
python generate_dictionary_cepstra.py \
    --input-dir ./simulated_cbed \
    --output-dir ./dictionary \
    --save-intermediate

Input files are expected to be 2D TIFF images. Output dictionary templates
are saved as NumPy .npy files with suffixes "_000.npy" ... "_179.npy".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, rotate, zoom
from tifffile import imread, imwrite


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    """Return a square center crop with an odd or even side length."""
    ny, nx = img.shape
    if size > ny or size > nx:
        raise ValueError(f"crop size {size} exceeds image shape {img.shape}")

    y0 = (ny - size) // 2
    x0 = (nx - size) // 2
    return img[y0:y0 + size, x0:x0 + size]


def make_fermi_envelope(shape: tuple[int, int], r0: float, dr: float) -> np.ndarray:
    """Create a Fermi-type radial envelope."""
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    y, x = np.indices((ny, nx))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    return 1.0 / (1.0 + np.exp((r - r0) / dr))


def cbed_to_cepstrum(
    diff: np.ndarray,
    clip_min: float = 0.0,
    sigma_low: float = 10.0,
    sigma_window_div: float = 3.0,
    pad_size: int = 2048,
    cepstrum_crop_size: int = 256,
) -> np.ndarray:
    """
    Convert a simulated CBED pattern to a cropped 2D cepstrum.

    The implementation follows the preprocessing used for dictionary
    construction in the associated study.
    """
    diff = np.asarray(diff, dtype=np.float64).squeeze()
    if diff.ndim != 2:
        raise ValueError(f"expected a 2D CBED image, got shape {diff.shape}")

    # 1. Low-intensity clipping
    diff = diff.copy()
    diff[diff < clip_min] = clip_min

    # 2. Log transform
    log_i = np.log(diff + 1e-15)

    # 3. Remove low-frequency background
    low_freq = gaussian_filter(log_i, sigma=sigma_low)
    log_i_hf = log_i - low_freq

    # 4. Gaussian window
    ny, nx = log_i_hf.shape
    cy, cx = ny // 2, nx // 2
    y, x = np.indices((ny, nx))
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    sigma_win = (min(nx, ny) / 2.0) / sigma_window_div
    gauss = np.exp(-r2 / (2.0 * sigma_win ** 2))
    log_i_ready = log_i_hf * gauss

    # 5. Zero padding
    if pad_size < max(ny, nx):
        raise ValueError(
            f"pad_size ({pad_size}) must be >= CBED dimensions ({ny}, {nx})"
        )
    pad_y0 = (pad_size - ny) // 2
    pad_x0 = (pad_size - nx) // 2
    log_i_pad = np.pad(
        log_i_ready,
        (
            (pad_y0, pad_size - ny - pad_y0),
            (pad_x0, pad_size - nx - pad_x0),
        ),
        mode="constant",
    )

    # 6. 2D cepstrum
    cep = np.abs(np.fft.fftshift(np.fft.ifft2(log_i_pad)))

    # 7. Center crop
    return center_crop(cep, cepstrum_crop_size)


def rescale_square(img: np.ndarray, target_size: int) -> np.ndarray:
    """Rescale a square image to target_size x target_size using cubic interpolation."""
    if img.shape[0] != img.shape[1]:
        raise ValueError(f"expected square image, got {img.shape}")
    scale = target_size / img.shape[0]
    out = zoom(img, scale, order=3)

    # scipy.ndimage.zoom can occasionally differ by one pixel because of rounding.
    if out.shape != (target_size, target_size):
        out = center_crop(out, target_size)
    return out


def apply_envelope_and_crop(
    img: np.ndarray,
    final_crop_size: int = 81,
    envelope_r0: float = 30.5,
    envelope_dr: float = 1.5,
) -> np.ndarray:
    """Apply the Fermi radial envelope and crop to the final template size."""
    envelope = make_fermi_envelope(img.shape, envelope_r0, envelope_dr)
    return center_crop(img * envelope, final_crop_size)


def annular_zero_mean_l2_normalize(
    img: np.ndarray,
    r_min: float = 8.0,
    r_max: float = 40.0,
) -> np.ndarray:
    """
    Apply an annular mask, subtract the mean inside the mask, and L2-normalize.

    Pixels outside the annulus are set to zero.
    """
    img = np.asarray(img, dtype=np.float64).copy()
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2

    y, x = np.indices((ny, nx))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    mask = (r >= r_min) & (r <= r_max)

    if not np.any(mask):
        raise ValueError("annular mask contains no pixels")

    img[~mask] = 0.0
    img[mask] -= np.mean(img[mask])

    norm = np.linalg.norm(img)
    if norm == 0:
        raise ValueError("template has zero L2 norm after masking")

    return (img / norm).astype(np.float32)


def generate_rotations(
    template: np.ndarray,
    output_dir: Path,
    stem: str,
    angle_start: int = 0,
    angle_stop: int = 180,
    angle_step: int = 1,
) -> None:
    """
    Save rotated templates.

    As in the original analysis notebook, interpolation is cubic (order=3),
    image size is preserved, and no additional renormalization is applied
    after rotation.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for angle in range(angle_start, angle_stop, angle_step):
        rotated = rotate(
            template,
            angle=angle,
            reshape=False,
            order=3,
            mode="constant",
            cval=0.0,
        ).astype(np.float32)

        np.save(output_dir / f"{stem}_{angle:03d}.npy", rotated)


def process_file(
    input_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    """Process one simulated CBED TIFF and generate its rotated dictionary templates."""
    diff = imread(input_path)

    cep = cbed_to_cepstrum(
        diff,
        clip_min=args.clip_min,
        sigma_low=args.sigma_low,
        sigma_window_div=args.sigma_window_div,
        pad_size=args.pad_size,
        cepstrum_crop_size=args.cepstrum_crop_size,
    )

    cep_scaled = rescale_square(cep, args.target_size)

    cep_env = apply_envelope_and_crop(
        cep_scaled,
        final_crop_size=args.final_crop_size,
        envelope_r0=args.envelope_r0,
        envelope_dr=args.envelope_dr,
    )

    template = annular_zero_mean_l2_normalize(
        cep_env,
        r_min=args.r_min,
        r_max=args.r_max,
    )

    stem = input_path.stem
    template_dir = output_dir / stem

    if args.save_intermediate:
        intermediate_dir = output_dir / "_intermediate"
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        imwrite(
            intermediate_dir / f"{stem}_cepstrum.tif",
            cep.astype(np.float32),
        )
        imwrite(
            intermediate_dir / f"{stem}_template.tif",
            template.astype(np.float32),
        )
        np.save(
            intermediate_dir / f"{stem}_template.npy",
            template,
        )

    generate_rotations(
        template,
        template_dir,
        stem,
        angle_start=0,
        angle_stop=180,
        angle_step=args.angle_step,
    )

    print(f"Processed: {input_path.name} -> {template_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate cepstral dictionary templates from simulated CBED TIFF files."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--clip-min", type=float, default=0.0)
    parser.add_argument("--sigma-low", type=float, default=10.0)
    parser.add_argument("--sigma-window-div", type=float, default=3.0)
    parser.add_argument("--pad-size", type=int, default=2048)
    parser.add_argument("--cepstrum-crop-size", type=int, default=256)

    # Defaults corresponding to the 81 x 81 workflow.
    parser.add_argument("--target-size", type=int, default=210)
    parser.add_argument("--envelope-r0", type=float, default=30.5)
    parser.add_argument("--envelope-dr", type=float, default=1.5)
    parser.add_argument("--final-crop-size", type=int, default=81)
    parser.add_argument("--r-min", type=float, default=8.0)
    parser.add_argument("--r-max", type=float, default=40.0)

    parser.add_argument("--angle-step", type=int, default=1)
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Save cropped cepstrum and normalized unrotated template.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.input_dir.exists():
        parser.error(f"input directory does not exist: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in args.input_dir.iterdir()
        if p.suffix.lower() in {".tif", ".tiff"}
    )

    if not files:
        parser.error(f"no TIFF files found in {args.input_dir}")

    print(f"Found {len(files)} CBED file(s).")
    for input_path in files:
        process_file(input_path, args.output_dir, args)

    print("Done.")


if __name__ == "__main__":
    main()
