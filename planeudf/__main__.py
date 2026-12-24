import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .mesh import extract, sample_field, write_mesh
from .model import DistanceField
from .train import COEFFICIENTS, DEMO, Schedule, fit, normalize


def synthetic():
    """A small tilted seabed with a ridge, a depression and measurement noise."""
    axis = np.linspace(-50, 50, 48)
    east, north = np.meshgrid(axis, axis, indexing="ij")
    ridge = 5 * np.exp(-((east - 0.25 * north) / 12) ** 2)
    basin = 3 * np.exp(-((east + 18) ** 2 + (north + 12) ** 2) / 350)
    noise = np.random.default_rng(2026).normal(0, 0.08, east.shape)
    elevation = -60 + 0.06 * north + ridge - basin + noise
    return np.column_stack([east.ravel(), north.ravel(), elevation.ravel()])


def reconstruct(model, center, scale, resolution, threshold, output, device):
    field, normals = sample_field(model, resolution, device)
    vertices, faces, threshold = extract(field, normals, threshold)
    write_mesh(output / "mesh.obj", vertices * scale + center, faces)
    stats = dict(resolution=resolution, threshold=threshold, vertices=len(vertices), faces=len(faces))
    (output / "mesh.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"{output / 'mesh.obj'}  {len(vertices)} vertices, {len(faces)} faces, threshold {threshold:g}")


def main():
    parser = argparse.ArgumentParser(description="PlaneUDF reconstruction from gridded metric XYZ")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run a short synthetic example")
    train = commands.add_parser("train", help="Fit the 50,000-step model and extract a mesh")
    train.add_argument("--input", type=Path, required=True, help="Three whitespace-separated columns")
    extract_only = commands.add_parser("extract", help="Re-extract a saved field at a chosen resolution")
    extract_only.add_argument("--run", type=Path, required=True)
    extract_only.add_argument("--resolution", type=int)
    extract_only.add_argument("--threshold", type=float)
    for command in (demo, train, extract_only):
        command.add_argument("--output", type=Path, required=True, help="New output directory")
        command.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    for command in (demo, train):
        command.add_argument("--variant", choices=COEFFICIENTS, default="G-PN")
        command.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory. {args.output} already exists.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or install a compatible PyTorch build.")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "extract":
        info = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        resolution = args.resolution if args.resolution is not None else info["schedule"]["resolution"]
        threshold = args.threshold if args.threshold is not None else info["schedule"]["threshold"]
        if not 0 < threshold < float("inf"):
            parser.error("Threshold must be positive and finite.")
        if resolution < 2:
            parser.error("Resolution must be at least two.")
        center, scale = np.asarray(info["center"]), info["scale"]
        model = DistanceField(args.device)
        with np.load(args.run / "weights.npz", allow_pickle=False) as weights:
            model.load_state_dict({name: torch.from_numpy(array) for name, array in weights.items()})
        model.eval()
        args.output.mkdir(parents=True)
    else:
        if not 0 <= args.seed < 2**32:
            parser.error("Seed must be an unsigned 32-bit integer.")
        example = args.command == "demo"
        schedule = DEMO if example else Schedule()
        resolution = schedule.resolution
        threshold = schedule.threshold
        raw = synthetic() if example else np.loadtxt(args.input)
        points, center, scale = normalize(raw)
        args.output.mkdir(parents=True)
        if example:
            np.savetxt(args.output / "synthetic.xyz", raw, fmt="%.17g")
        model, stats = fit(points, args.variant, args.seed, args.device, schedule)
        info = dict(mode=args.command, variant=args.variant, seed=args.seed, device=args.device,
                    schedule=asdict(schedule), center=center.tolist(), scale=scale,
                    points=len(points), torch=torch.__version__, numpy=np.__version__, **stats)
        (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        np.savez(args.output / "weights.npz", **{name: value.cpu().numpy() for name, value in model.state_dict().items()})
    reconstruct(model, center, scale, resolution, threshold, args.output, args.device)


if __name__ == "__main__":
    main()
