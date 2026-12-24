# PlaneUDF

**Patch-Valued Self-Supervision for Seafloor Reconstruction From Multibeam Bathymetry**

PlaneUDF learns an unsigned distance field from a single gridded bathymetric
window. A sounding alone says little about the surface between observations.
PlaneUDF fits a small plane around each reliable input point, samples a
location within that patch, and places two probes on opposite sides. Both
probes have the same target distance. Their field gradients should align
with the same normal axis, regardless of its sign.

This repository provides the training and extraction code, a deterministic
synthetic input generator and tests. The input to training is a three-column
XYZ file. No reference surface, labels, pretrained weights or external
source checkout are required.

## Run the example

Use Python 3.10 or 3.11 in a fresh environment. The commands below are for
Linux or macOS. Run all Python commands from the repository root.

```bash
git clone https://github.com/zhaochang22/PlaneUDF.git
cd PlaneUDF
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m planeudf demo --device cpu --output runs/demo
```

Open [`runs/demo/mesh.obj`](#output-files) in a mesh viewer and compare it
with `runs/demo/synthetic.xyz`. The example generates 2,304 points on a
sloping seabed with a ridge and a depression, fits a new field and extracts
its surface. It uses a short schedule and a coarser grid to keep CPU testing
practical. Use a fresh output directory for each run.

For CUDA, install the [PyTorch build appropriate for your system](https://pytorch.org/get-started/locally/)
before installing the remaining requirements, then use `--device cuda`.
The implementation was tested with Python 3.10, NumPy 1.26.4, SciPy 1.15.3,
PyTorch 2.1.0 and PyMCubes 0.1.6 on Linux. No custom CUDA extension is needed.

## Reconstruct a window

Supply a whitespace-delimited file without a header. Each row contains
easting, northing and elevation, in metres. Use projected coordinates.
For positive-down depth, negate the depth column to obtain elevation.
Keep the input point order fixed when comparing runs.

```bash
python -m planeudf train --input window.xyz --variant G-PN --seed 2026 --device cuda --output runs/full
python -m planeudf extract --run runs/full --resolution 256 --threshold 0.003 --output runs/replay
```

The first command trains and exports a mesh. The second loads the saved
field and extracts a mesh without retraining. A GPU is recommended for the
full schedule. Training fits one network per window. Use a reasonably dense
2D sampling of the surface. Patch variants require at least 1,000 valid
patches and at least 5% of the input count, rounded down.

### Output files

| File | Contents |
| --- | --- |
| `mesh.obj` | Triangles in the original metric coordinate system |
| `mesh.json` | Grid resolution, actual extraction threshold, vertex and face counts |
| `run.json` | Training settings, seed, data counts, bounding-box centre and scale |
| `weights.npz` | Field parameters for the `extract` command |
| `synthetic.xyz` | Generated XYZ coordinates, only for `demo` |

Keep `run.json` and `weights.npz` together. Extraction writes only the two mesh
files. If no candidate threshold yields a surface, the command reports the
failure and the trained field remains available.

## Compare the losses

The same network, point queries, data term and late projection constraint
are used throughout. Both added losses are weighted by patch reliability.
The normal term treats opposite directions as the same axis.

| Variant | Distance weight | Normal weight |
| --- | ---: | ---: |
| `BASE` | 0 | 0 |
| `G-P` | 0.05 | 0 |
| `G-N` | 0 | 0.005 |
| `G-PN` (PlaneUDF) | 0.05 | 0.005 |

To try a paired comparison on the synthetic input, hold the seed and device
fixed across the four variants. For a full comparison, replace `demo` with
`train --input window.xyz` and use a new output directory for each run.

```bash
for variant in BASE G-P G-N G-PN; do
    python -m planeudf demo --variant "$variant" --seed 2026 --device cpu --output "runs/paired/$variant"
done
```

| Setting | `train` | `demo` |
| --- | ---: | ---: |
| Iterations | 50,000 | 600 |
| Linear warm-up steps | 1,000 | 60 |
| Point queries per step | 5,000 | 256 |
| Patch pairs per step when enabled | 4,096 | 256 |
| Nominal point query pool size | 1,000,000 | 50,000 |
| Extraction grid | 256³ | 64³ |
| Initial threshold in normalized units | 0.003 | 0.01 |

The demo uses a wider threshold because its grid spacing is four times
larger. It exercises the method and is unsuitable for benchmarking survey
accuracy. [Reproduction notes](REPRODUCING.md) detail the survey preparation,
sampling, objective and extraction conventions.

## Implementation and attribution

- [Local PCA, projected anchors and paired probes](planeudf/priors.py)
- [Point queries](planeudf/queries.py) and [distance network](planeudf/model.py)
- [Losses](planeudf/losses.py) and [training schedule](planeudf/train.py)
- [Local pseudo-sign extraction and vertex welding](planeudf/mesh.py)

PlaneUDF builds on [MB-UDF, Zhang et al.](https://doi.org/10.1016/j.jag.2025.105056)
and [CAP-UDF, Zhou et al.](https://doi.org/10.1109/TPAMI.2024.3392364).
The network architecture follows the MLP used in the
[MB-UDF implementation](https://github.com/Parallelopiped/MB-UDF/tree/1642023906291f5937aabab73d78a739bf53a89c).
The portable training and extraction path uses PyTorch, SciPy and PyMCubes.
It does not bundle those projects' source trees or compiled extensions.
