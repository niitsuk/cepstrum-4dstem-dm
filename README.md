# Cepstrum-based Dictionary Matching for 4D-STEM

Python scripts for cepstrum-based dictionary matching (DM) of 4D-STEM datasets, including dictionary construction, conversion of experimental diffraction patterns to cepstra, crystal-structure/orientation matching, and pole-figure analysis.

The workflow was developed for crystallographic analysis of sputter-deposited ScAlN thin films and accompanies the associated manuscript. The code is provided primarily to document and reproduce the analysis methodology; the same framework can be adapted to other material systems by supplying appropriate simulated diffraction patterns and crystallographic reference tables.

## Workflow

The analysis consists of five steps:

```text
Simulated CBED patterns
        |
        v
generate\_dictionary\_cepstra.py
        |
        v
Individual 81 x 81 cepstrum templates
        |
        v
build\_dictionary.py
        |
        +--------------------+
        | dictionary.npy     |
        | metadata CSV       |
        +--------------------+
                 |
                 |                 Experimental 4D-STEM
                 |                         |
                 |                         v
                 |          generate\_experimental\_cepstra.py
                 |                         |
                 |                         v
                 |                4D cepstrum dataset
                 |                         |
                 +------------+------------+
                              |
                              v
              cepstrum\_dictionary\_matching.py
                              |
                              v
        structure / orientation / rotation / confidence / error
                              |
                              v
                  pole\_figure\_analysis.py
                              |
                              v
                     Half pole figures
```

For the manuscript workflow, both simulated and experimental cepstra are represented by an **81 x 81** central region with an annular mask of **r = 8-40 pixels**.

## Repository contents

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── generate\_dictionary\_cepstra.py
├── build\_dictionary.py
├── generate\_experimental\_cepstra.py
├── cepstrum\_dictionary\_matching.py
├── pole\_figure\_analysis.py
└── axis\_reference\_table.csv
```

### `generate\_dictionary\_cepstra.py`

Converts simulated CBED patterns into normalized cepstrum templates. The processing includes logarithmic transformation, low-frequency background removal, Gaussian windowing, zero-padding, cepstrum calculation, cropping, radial-envelope application, annular masking, mean subtraction, and L2 normalization.

The script also generates a set of in-plane rotated templates.

### `build\_dictionary.py`

Collects the individual 2D cepstrum templates, flattens them, and assembles:

* `dictionary.npy` — array of shape `(N\_dictionary, N\_pixels)`
* `dictionary\_index\_table.csv` — dictionary-entry metadata containing structure, orientation, rotation, and source filename

Template filenames must follow:

```text
<structure><orientation>\_<rotation>.npy
```

For example:

```text
ro100\_000.npy
wu212\_036.npy
hx100\_178.npy
```

### `generate\_experimental\_cepstra.py`

Converts a complete 4D-STEM diffraction dataset into the experimental 4D cepstrum dataset.

Expected input shape:

```text
(diff\_y, diff\_x, scan\_y, scan\_x)
```

Output shape for the manuscript settings:

```text
(81, 81, scan\_y, scan\_x)
```

### `cepstrum\_dictionary\_matching.py`

Performs the core cepstrum-DM procedure:

1. zero-mean and L2-normalize each experimental cepstrum;
2. calculate cosine similarity against the full dictionary;
3. retain the Top-K candidates;
4. perform non-negative LASSO sparse reconstruction on those candidates;
5. assign the dictionary entry with the largest LASSO coefficient.

Manuscript parameters:

```text
Top-K = 30
LASSO alpha = 6.0e-5
positive coefficients = True
max\_iter = 5000
```

The output includes structure, crystallographic orientation, in-plane rotation, confidence, reconstruction error, and the selected dictionary index.

### `pole\_figure\_analysis.py`

Constructs half pole figures from the structure/orientation/rotation maps and `axis\_reference\_table.csv`.

Coordinate convention:

```text
+z : electron-beam direction
+y : film-growth direction / pole-figure center
+x : in-plane direction in the cross-sectional specimen
```

The analysis applies the measured rotation about +z, folds crystallographically opposite directions to the upper hemisphere, folds the unresolved beam-direction sign, and uses a Lambert equal-area projection.

## Installation

Python 3.10 or later is recommended.

Create an environment and install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\\Scripts\\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Then install:

```bash
pip install -r requirements.txt
```

## Usage

### 1\. Generate dictionary cepstra from simulated CBED patterns

Place simulated 2D CBED TIFF files in a directory. The filename stem must encode the structure and orientation in the form expected by `build\_dictionary.py`, for example:

```text
ro100.tif
wu212.tif
hx100.tif
```

Run:

```bash
python generate\_dictionary\_cepstra.py \\
    --input-dir ./simulated\_cbed \\
    --output-dir ./dictionary\_templates
```

For the manuscript dictionary, a **1 degree rotation interval (0-179 degrees)** was used. This is the default setting of `generate\_dictionary\_cepstra.py`.

The simulated CBED patterns themselves are not generated by this repository. In the associated work they were prepared separately and supplied as TIFF images.

### 2\. Assemble the dictionary

```bash
python build\_dictionary.py \\
    --input-dir ./dictionary\_templates \\
    --output-dir ./dictionary
```

This generates:

```text
dictionary/dictionary.npy
dictionary/dictionary\_index\_table.csv
```

### 3\. Convert experimental 4D-STEM data to cepstra

The input NumPy array must have shape:

```text
(diff\_y, diff\_x, scan\_y, scan\_x)
```

Run:

```bash
python generate\_experimental\_cepstra.py \\
    --input ./data/4dstem.npy \\
    --output ./data/cepstrum\_4d.npy
```

The default manuscript settings use an 81 x 81 cepstrum crop and an annular mask of r = 8-40 pixels.

### 4\. Run cepstrum dictionary matching

```bash
python cepstrum\_dictionary\_matching.py \\
    --dictionary ./dictionary/dictionary.npy \\
    --metadata ./dictionary/dictionary\_index\_table.csv \\
    --experiment ./data/cepstrum\_4d.npy \\
    --output-dir ./results
```

The principal output maps are:

```text
structure.tif
orientation.tif
rotation.tif
confidence.tif
error.tif
best\_dict\_index.tif
```

Equivalent NumPy arrays and `structure\_id\_table.csv` are also saved.

### 5\. Construct pole figures

Example for the WZ c-axis pole figure:

```bash
python pole\_figure\_analysis.py \\
    --structure ./results/structure.tif \\
    --orientation ./results/orientation.tif \\
    --rotation ./results/rotation.tif \\
    --axis-table ./axis\_reference\_table.csv \\
    --phase wu \\
    --phase-id 4 \\
    --family c \\
    --output-dir ./PF\_WZ\_c
```

Supported pole families are:

```text
c
a
100
110
111
```

A spatial range along the scan-y direction can optionally be selected using `--y-min` and `--y-max`.

## Structure labels

The analysis scripts use the following short labels in the associated dataset:

|Label|Structure|
|-|-|
|`si`|Si|
|`ro`|rock-salt (RS)|
|`te`|tetragonally elongated RS variant|
|`tc`|tetragonally compressed RS variant|
|`wu`|wurtzite (WZ)|
|`hx`|hexagonal / h-BN-type structure|

The exact structural models and lattice parameters used to generate the simulated CBED patterns should be taken from the associated manuscript and Supporting Information.

## Orientation reference table

`axis\_reference\_table.csv` contains the reference crystallographic vectors associated with each discrete orientation used for pole-figure construction.

The table links each `(structure, orientation)` pair to reference axes such as `c`, `a1`, `a2`, and, where applicable, `a3`. These vectors are subsequently rotated by the in-plane rotation determined by dictionary matching.

## Notes on reproducibility

The scripts preserve the core numerical workflow used in the associated analysis, but several points should be kept in mind:

* Simulated CBED patterns must be generated with acquisition/simulation parameters appropriate to the experimental dataset.
* Dictionary and experimental cepstra must have identical feature dimensions.
* The manuscript workflow uses 81 x 81 cepstra with the r = 8-40 annular region.
* The manuscript dictionary uses 1 degree in-plane rotation increments from 0 to 179 degrees (the default setting).
* Pole-figure interpretation depends on the coordinate convention and orientation definitions encoded in `axis\_reference\_table.csv`.
* Large 4D-STEM datasets can require substantial memory and computation time.

## Citation

If you use this code, please cite the associated publication. The full citation and DOI can be added here after publication:

```text
K. Niitsu et al., "\[Article title]," Nano Letters, year, volume, pages, DOI.
```

## License

This project is released under the MIT License. See `LICENSE` for details.

