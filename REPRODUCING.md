# Reproducing a PlaneUDF reconstruction

The public entry point starts at a gridded XYZ window and ends with a
triangle mesh in the same metric frame. A complete synthetic run is available
with `python -m planeudf demo --device cpu --output runs/demo`. The survey
observations, original run records and trained weights are outside this
release. Reconstructing a new window and verifying individual published
table entries are different tasks. The latter also requires the original
window selections, processed references, run seeds and evaluation protocol.

## Prepare an XYZ window

Use a common horizontal and vertical unit, with elevation positive upward.
Preserve the grid node order and use the same XYZ input for all variants.
The following conventions describe the upstream survey preparation. The
Python code expects that gridding and coordinate projection are complete.

| Source | Beams for the input grid | Nominal spacing | Square side | Metric projection |
| --- | --- | ---: | ---: | --- |
| [NOAA EX1707](https://www.ngdc.noaa.gov/ships/okeanos_explorer/EX1707_mb.html) | Raw vendor beams | 20 m | 10,400 m | Local transverse Mercator |
| [Foglini, Jamme Gaia22](https://doi.org/10.60521/331589) | Retained and manually rejected beams | 2 m | 1,040 m | UTM 33N relative to the window centre |

Use MB-System `mbgrid` with Gaussian weighting (`-F1`) and spline filling
(`-C1000/3`). For Jamme, export the selected soundings to a generic
longitude, latitude and depth file (MB-System format 162) before gridding
so that the reader does not silently skip manually rejected beams. Project
the resulting grid to metres, clip to the square, then export one XYZ row
per finite node. No additional denoising is applied.

For comparison, the study grids processed soundings separately with GMT
`blockmedian` and `surface` at zero tension on the same geographic nodes,
then applies the same projection and clipping. This reference measures
agreement with processed bathymetry and is never used by the optimizer.

## Input and stochastic sampling

1. Subtract the midpoint of the axis-aligned bounding box. Divide all
   coordinates by the length of its longest side, with no separate vertical
   rescaling. Retain the centre and scale to transform vertices back to metres.
2. Fit the patches on all normalized float32 points. Each local fit uses
   32 nearest neighbours including the anchor. Its Gaussian bandwidth is
   half the farthest neighbour distance. Project the input point onto the
   weighted PCA plane. Reject degenerate patches and weight the remaining
   patches by their local eigenvalue structure.
3. Limit the initial radius to the smaller of 0.05 and 0.75 times the
   farthest neighbour distance. Shrink it by a factor of
   `1 / (1 + 0.1 * curvature_score)` using neighbouring normal axes. The
   adaptive pass updates validity sequentially in input order.
4. Independently prepare the point-query pool with NumPy seed 2026. The
   nine-decimal rounding in [queries.py](planeudf/queries.py) follows the
   intermediate XYZ precision. Randomly retain a multiple of 60 points.
   Perturbations use local 51st-neighbour spacing, with additional samples
   near sparse boundaries and uniform samples in the extraction cube.
   Each target is the nearest retained point. The pool size depends on the
   number of complete passes and the added samples.
5. Draw patch indices from a separate NumPy generator seeded with 2026.
   Sample without replacement when possible. Draw the two tangent offsets
   from a Gaussian and shorten any displacement beyond the disk radius.
   Draw a common normal distance uniformly from 0.0001 to the smaller of
   0.03 and half the patch radius. Place the probes on opposite sides.
   The training seed controls network initialization, point-query batches
   and the random tangent and normal offsets.

## Objective and optimizer

The field is an eight-hidden-layer ReLU MLP with weight normalization
and absolute scalar output. The fourth hidden layer produces 253 features.
Concatenating the three input coordinates and dividing by the square root
of two restores width 256 before layer five.

The data term moves a query toward the surface by its predicted distance
along the negative unit gradient. It averages the two directed mean
nearest-neighbour distances between the moved queries and their target
point set. The distances are Euclidean and unsquared.

Each pair contributes the average absolute error against the shared
distance and the average of `1 - abs(dot(unit_gradient, unit_normal))`.
Average each term over patches with the same reliability weights. The
two coefficients in [train.py](planeudf/train.py) select the variant.
The projected-query consistency term first applies at zero-based step
40,001. Its multiplier is 0.001. The per-query weight is `exp(10 * d)`
for predicted distance `d < 0.03`, and 1 otherwise.

Training uses float32 Adam for one stage. The learning rate increases
linearly from zero to 0.001 over 1,000 steps and then follows cosine decay
to the end of the 50,000-step schedule. There is no Eikonal term.

## Extraction and repeatability

Evaluate the field and gradient on a 256³ grid in `[-0.55, 0.55]³`.
Keep cells with at least one corner at or below the distance threshold.
Within each cell, flip the sign of distances whose gradients have negative
dot product with the first corner gradient. Run Marching Cubes locally
at zero. Weld coincident vertices using a tolerance of one millionth of
the grid spacing, then remove collapsed faces and unreferenced vertices.

The first threshold is 0.003. If extraction is empty, try eligible larger
thresholds in increasing order from 0.01, 0.02, 0.05 and, when the field
minimum exceeds the initial threshold, `minimum + max(0.001 * minimum, 1e-6)`.
The output records the threshold that produced the mesh.

Use the same device, software versions, point order and seed for paired
runs. The example seed is a reproducible choice for new runs. This
implementation uses eager PyTorch and direct nearest-neighbour distances
instead of the original CUDA graph execution and custom Chamfer extension.
Different numerical kernels, devices and random number streams can change
the optimization trajectory. A rerun need not be bitwise identical to the
original experiments.
