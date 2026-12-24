# PlaneUDF

PyTorch implementation of *PlaneUDF: Patch-Valued Self-Supervision for Seafloor Reconstruction From Multibeam Bathymetry*.

We fit local planes to the input grid and sample both sides of each plane.
Each sample gives us a target distance and a normal direction.

Try the synthetic example with Python 3.10 or 3.11.

```bash
pip install -r requirements.txt
python -m planeudf demo --device cpu --output runs/demo
```

The result is in `runs/demo/mesh.obj`.

For your own data, use three columns in metres (easting, northing, elevation), without a header.

```bash
python -m planeudf train --input window.xyz --device cuda --output runs/full
```

See [reproduction notes](REPRODUCING.md) for data preparation, training settings and [ablations](REPRODUCING.md#ablations).
