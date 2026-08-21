#!/usr/bin/env python3
"""
Convert a 4D-STEM diffraction dataset into an 81 x 81 cepstrum dataset.

This script is a cleaned, publication-ready version of the "completed"
workflow used in the accompanying notebook. The original notebook was later
adapted to a 53 x 53 crop for subsequent tests; the parameters here are
restored to the 81 x 81 workflow used in the manuscript.

Expected input array shape
--------------------------
(diff_y, diff_x, scan_y, scan_x)

Processing pipeline
-------------------
1. Low-count clipping
2. Logarithmic intensity transform
3. Low-frequency background removal by Gaussian filtering
4. Gaussian windowing
5. Zero-padding to 512 x 512
6. 2D inverse FFT and magnitude calculation
7. Central 81 x 81 crop
8. Annular ("donut") mask: r = 8-40 pixels
9. Mean subtraction within the annulus
10. L2 normalization

Output array shape
------------------
(81, 81, scan_y, scan_x)

Example
-------
python generate_experimental_cepstra.py \
    --input 4dstem.npy \
    --output cepstrum_4d.npy

The input and output are NumPy .npy files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


# Parameters used for the manuscript workflow
CLIP_MIN = 50.0
SIG_LOW = 10.0
SIG_WIN_DIV = 3.0
PAD_SIZE = 512
R_MIN = 8
R_MAX = 40
FINAL_SIZE = 2 * R_MAX + 1  # 81


def cepstrum_from_diff(
    diff: np.ndarray,
    clip_min: float = CLIP_MIN,
    sig_low: float = SIG_LOW,
    sig_win_div: float = SIG_WIN_DIV,
    pad_size: int = PAD_SIZE,
    r_min: int = R_MIN,
    r_max: int = R_MAX,
) -> np.ndarray:
    """
    Convert one 2D diffraction pattern into a masked, zero-mean,
    L2-normalized cepstrum image.

    Parameters
    ----------
    diff
        2D diffraction pattern.
    clip_min
        Intensities below this value are clipped before the log transform.
    sig_low
        Gaussian sigma used to estimate the low-frequency background.
    sig_win_div
        Gaussian-window sigma is defined as (min(image_size)/2)/sig_win_div.
    pad_size
        Side length used for zero-padding before the inverse FFT.
    r_min, r_max
        Inner and outer radii of the annular cepstrum mask, in pixels.

    Returns
    -------
    np.ndarray
        Cepstrum image of shape (2*r_max+1, 2*r_max+1), dtype float32.
    """
    diff = np.asarray(diff, dtype=np.float64)

    if diff.ndim != 2:
        raise ValueError(f"Expected a 2D diffraction pattern, got {diff.shape}")

    ny, nx = diff.shape
    if pad_size < max(ny, nx):
        raise ValueError(
            f"pad_size={pad_size} is smaller than diffraction image shape {diff.shape}"
        )

    # 1. Low-count clipping
    diff_clip = diff.copy()
    diff_clip[diff_clip < clip_min] = clip_min

    # 2. Logarithmic intensity transform
    log_i = np.log(diff_clip + 1e-15)

    # 3. Remove low-frequency background
    low_freq = gaussian_filter(log_i, sigma=sig_low)
    log_i_hf = log_i - low_freq

    # 4. Gaussian window
    cy, cx = ny // 2, nx // 2
    y, x = np.indices((ny, nx))
    r2 = (x - cx) ** 2 + (y - cy) ** 2

    sigma_win = (min(nx, ny) / 2.0) / sig_win_div
    gauss = np.exp(-r2 / (2.0 * sigma_win ** 2))
    log_i_ready = log_i_hf * gauss

    # 5. Zero-padding
    pad_y = (pad_size - ny) // 2
    pad_x = (pad_size - nx) // 2
    log_i_pad = np.pad(
        log_i_ready,
        (
            (pad_y, pad_size - ny - pad_y),
            (pad_x, pad_size - nx - pad_x),
        ),
        mode="constant",
    )

    # 6. Cepstrum
    cep = np.abs(np.fft.fftshift(np.fft.ifft2(log_i_pad)))

    # 7. Central crop
    c = pad_size // 2
    cep_crop = cep[
        c - r_max : c + r_max + 1,
        c - r_max : c + r_max + 1,
    ].copy()

    # 8. Annular mask
    nyc, nxc = cep_crop.shape
    cyc, cxc = nyc // 2, nxc // 2
    yy, xx = np.indices((nyc, nxc))
    rr = np.sqrt((xx - cxc) ** 2 + (yy - cyc) ** 2)
    mask = (rr >= r_min) & (rr <= r_max)

    cep_crop[~mask] = 0.0

    # 9. Zero-mean within the annulus
    vals = cep_crop[mask]
    if vals.size == 0:
        raise ValueError("Annular mask contains no pixels.")
    cep_crop[mask] -= vals.mean()

    # 10. L2 normalization
    norm = np.linalg.norm(cep_crop)
    if norm > 0:
        cep_crop /= norm

    return cep_crop.astype(np.float32)


def convert_4dstem(
    data: np.ndarray,
    clip_min: float = CLIP_MIN,
    sig_low: float = SIG_LOW,
    sig_win_div: float = SIG_WIN_DIV,
    pad_size: int = PAD_SIZE,
    r_min: int = R_MIN,
    r_max: int = R_MAX,
    progress_every: int = 16,
) -> np.ndarray:
    """
    Convert a complete 4D-STEM array to a 4D cepstrum array.

    Expected input shape:
        (diff_y, diff_x, scan_y, scan_x)

    Output shape:
        (cep_y, cep_x, scan_y, scan_x)
    """
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            "Expected a 4D array with shape "
            "(diff_y, diff_x, scan_y, scan_x), "
            f"got {data.shape}"
        )

    _, _, scan_y, scan_x = data.shape
    crop_size = 2 * r_max + 1

    cep4d = np.zeros(
        (crop_size, crop_size, scan_y, scan_x),
        dtype=np.float32,
    )

    for iy in range(scan_y):
        if progress_every > 0 and (iy % progress_every == 0 or iy == scan_y - 1):
            print(f"Processing scan row {iy + 1}/{scan_y}")

        for ix in range(scan_x):
            cep4d[:, :, iy, ix] = cepstrum_from_diff(
                data[:, :, iy, ix],
                clip_min=clip_min,
                sig_low=sig_low,
                sig_win_div=sig_win_div,
                pad_size=pad_size,
                r_min=r_min,
                r_max=r_max,
            )

    return cep4d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert 4D-STEM diffraction data to an 81 x 81 cepstrum dataset."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input .npy file with shape (diff_y, diff_x, scan_y, scan_x).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .npy file for the 4D cepstrum dataset.",
    )

    parser.add_argument("--clip-min", type=float, default=CLIP_MIN)
    parser.add_argument("--sig-low", type=float, default=SIG_LOW)
    parser.add_argument("--sig-win-div", type=float, default=SIG_WIN_DIV)
    parser.add_argument("--pad-size", type=int, default=PAD_SIZE)
    parser.add_argument("--r-min", type=int, default=R_MIN)
    parser.add_argument("--r-max", type=int, default=R_MAX)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input file does not exist: {args.input}")

    print(f"Loading: {args.input}")
    data = np.load(args.input, mmap_mode="r")
    print(f"Input shape: {data.shape}")

    cep4d = convert_4dstem(
        data,
        clip_min=args.clip_min,
        sig_low=args.sig_low,
        sig_win_div=args.sig_win_div,
        pad_size=args.pad_size,
        r_min=args.r_min,
        r_max=args.r_max,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, cep4d)

    print(f"Output shape: {cep4d.shape}")
    print(f"Saved to: {args.output}")
    print(
        "NaN:", np.isnan(cep4d).any(),
        "| Inf:", np.isinf(cep4d).any(),
    )


if __name__ == "__main__":
    main()
