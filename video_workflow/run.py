"""Submit a single GPU array, or execute/inspect an existing batch."""
import argparse
import csv
import datetime
import json
import math
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
HOME = Path.home()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def run_stage(stage, args, cwd=None, env=None):
    print(stage, flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, env=env, check=True)


def submit(a):
    paths = {
        "pi3": a.pi3, "nerf_python": a.nerf_python, "svr_python": a.svr_python,
        "mask_python": a.mask_python or a.nerf_python, "weights": a.weights,
        "ground_truth": a.reference,
    }
    paths = {key: str(path.expanduser().absolute()) for key, path in paths.items()}
    checked = [Path(paths[k]) for k in ("nerf_python", "svr_python", "mask_python", "weights")]
    checked.extend([Path(paths["pi3"]) / "model.safetensors",
                    HOME / "venvs/camera_export/bin/python"])
    for path in checked:
        if not path.is_file():
            raise FileNotFoundError(path)
    candidates = (a.svr_repo,) if a.svr_repo else (
        HOME / "SVRaster", HOME / "svraster", HOME / "trinity_svraster",
        HOME / "trinity_svraster/vendor/svraster", HOME / "soybean_svraster_trial/vendor/svraster",
    )
    repo = next((p.expanduser().absolute() for p in candidates
                 if (p.expanduser() / "train.py").is_file() and (p.expanduser() / "extract_mesh.py").is_file()), None)
    if repo is None:
        raise ValueError("Pass --svr-repo with the SVRaster checkout containing train.py and extract_mesh.py")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    pinned = "3503131b5558f5e5eaaab01881129a5f3bd79ad3"
    if commit != pinned and not a.allow_svr_commit:
        candidates_checked = ", ".join(map(str, candidates))
        raise ValueError(f"SVRaster checkout {repo} is {commit}; tested adapter expects {pinned}. "
                         f"Use --svr-repo to select the matching checkout or --allow-svr-commit to test this one. "
                         f"Candidates: {candidates_checked}")
    directories = [d.expanduser().resolve() for d in a.videos]
    if len({d.name for d in directories}) != len(directories):
        raise ValueError("Video folders must have distinct names")
    selected = []
    for directory in directories:
        videos = sorted(p for p in directory.iterdir()
                        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".m4v"})
        if a.plants:
            videos = [p for p in videos if p.stem in a.plants]
        if not videos or len({p.stem.casefold() for p in videos}) != len(videos):
            raise ValueError(f"Need videos with unique stems in {directory}")
        selected.extend(videos)
    if a.plants and set(a.plants) - {p.stem for p in selected}:
        raise ValueError("Some requested plant IDs are missing")
    if any(not p.stem or p.stem.startswith(".") for p in selected):
        raise ValueError("Each video needs a visible plant identifier")
    if not 1 <= a.gpus <= 10 or not math.isfinite(a.fps) or a.fps <= 0 or a.max_frames < 10 or a.pi3_edge < 56:
        raise ValueError("Require 1–10 GPUs, positive fps, at least 10 frames and Pi3 edge >=56")
    if not all(math.isfinite(x) and 0 < x <= 1 for x in a.alphas) or len(set(a.alphas)) != len(a.alphas):
        raise ValueError("Alpha values must be distinct and in (0, 1]")
    settings = dict(paths, svraster_repo=str(repo), repo_commit=commit,
                    iterations=20000, nerf_steps=30000, resolution_downscale=2.,
                    alpha_threshold=.9, mask_alphas=a.alphas, count_python=paths["svr_python"],
                    fps=a.fps, max_frames=a.max_frames, pi3_edge=a.pi3_edge,
                    nerf_implementation=a.nerf_implementation)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    parent = a.output.expanduser().absolute()
    if parent == CODE or CODE in parent.parents:
        raise ValueError("Use an output directory outside the code folder")
    root = parent / stamp
    root.mkdir(parents=True)
    shutil.copytree(CODE, root / "code", ignore=shutil.ignore_patterns("__pycache__", "last_run.json"))
    batch = root / "batch.json"
    write(batch, dict(root=str(root), settings=settings,
                      videos=[dict(plant=p.stem, path=str(p), dataset=p.parent.name) for p in selected]))
    print("BATCH", root, flush=True)
    for i, video in enumerate(selected):
        print(f"{i}: {video.parent.name}/{video.name}")
    if not a.submit:
        return
    script = root / "array.sh"

    cmd = shlex.join([sys.executable, "-u", str(root / "code/run.py"), "worker", str(batch)])
    script.write_text("#!/bin/bash\nset -euo pipefail\nunset PYTHONPATH PYTHONHOME\n"
                      "export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=6 MPLBACKEND=Agg\n" +
                      cmd + ' "$SLURM_ARRAY_TASK_ID"\n')
    job = subprocess.check_output(
        ["sbatch", "--parsable", "--job-name=soybean-video", "--partition", a.partition,
         f"--array=0-{len(selected)-1}%{a.gpus}", "--gres=gpu:1", "--cpus-per-task=12",
         "--mem=128G", "--time=24:00:00", "--output", str(root / "slurm-%A_%a.log"), str(script)],
        text=True).strip().split(";")[0]
    print("GPU_ARRAY", job, flush=True)
    write(CODE / "last_run.json", dict(batch=str(batch), job=job))


def extract(video, scene, cfg):
    exe = shutil.which("ffmpeg")
    if not exe:
        exe = subprocess.check_output([cfg["nerf_python"], "-c",
            "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"], text=True).strip()
    sampled = scene / "sampled"
    sampled.mkdir()
    run_stage("EXTRACT_FRAMES", [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", video,
              "-vf", f'fps={cfg["fps"]}', str(sampled / "frame_%05d.png")])
    frames = sorted(sampled.glob("*.png"))
    if len(frames) < 10:
        raise ValueError("Fewer than ten extracted frames. Increase --fps for this video.")
    output = scene / "images"
    output.mkdir()
    count = min(cfg["max_frames"], len(frames))
    selected = {round(i * (len(frames) - 1) / (count - 1)) for i in range(count)}
    for i, frame in enumerate(frames):
        if i in selected:
            frame.rename(output / frame.name)
    shutil.rmtree(sampled)


def svr_worker(batch, index):
    spec = read(batch)
    cfg = spec["settings"]
    video = spec["videos"][index]
    root = Path(spec["root"]) / video["dataset"]
    plant = video["plant"]
    scene = root / "inputs" / plant
    scene.mkdir(parents=True)
    state = scene / "state.json"
    stage = "frame_extraction"
    write(state, dict(stage=stage, status="running"))
    try:
        extract(video["path"], scene, cfg)
        stage = "pi3"
        write(state, dict(stage=stage, status="running"))
        run_stage("PI3", [cfg["nerf_python"], CODE / "pi3_poses.py", "--scene", scene,
                         "--repo", cfg["pi3"], "--max-edge", cfg["pi3_edge"]])
        stage = "shared_masks"
        write(state, dict(stage=stage, status="running"))
        run_stage("SHARED_MASKS", [cfg["mask_python"], CODE / "svraster/pipeline/segment.py",
                                  "--run", scene, "--weights", cfg["weights"]])
    except Exception as error:
        write(state, dict(stage=stage, status="failed", error=str(error)))
        raise

    write(state, dict(stage="backend_pipelines", status="running"))
    errors = {}
    svr = root / "svraster"
    svr.mkdir(exist_ok=True)
    svr_plant = svr / plant
    svr_plant.mkdir()
    geometry = svr_plant / "geometry"
    geometry.mkdir()
    (geometry / "masks").symlink_to(scene / "masks", target_is_directory=True)
    svr_batch = svr_plant / "batch.json"
    write(svr_batch, dict(root=str(svr), settings=cfg,
                          datasets=[dict(plant=plant, source_run=str(scene))]))
    try:
        run_stage("SVRASTER_TRAIN_LIFT_COUNT",
                  [cfg["svr_python"], "-u", CODE / "svraster/worker.py", "--batch", svr_batch, "--index", 0])
    except Exception as error:
        errors["svraster"] = str(error)

    write(state, dict(status="failed" if errors else "complete", stage="backend_pipelines", errors=errors))
    if errors:
        raise RuntimeError(f"{plant}: {errors}")


def worker(batch, index):
    spec = read(batch)
    cfg = spec["settings"]
    video = spec["videos"][index]
    folder = Path(spec["root"]) / video["dataset"]
    plant = video["plant"]
    work = folder / "nerfacto" / plant
    errors = {}
    try:
        svr_worker(batch, index)
    except Exception as error:
        errors["svraster"] = str(error)
    stage = "rgb"
    env = dict(os.environ, PI3_ROOT=cfg["pi3"], PI3_PYTHON=cfg["nerf_python"],
               MASK_PYTHON=cfg["mask_python"])
    try:
        rgb = CODE / "rgb_reference"
        run_stage("NERFACTO_REFERENCE_RGB", ["bash", rgb / "run_rgb.sbatch",
                  rgb, video["path"], work], env=env)
        stage = "count"
        count = CODE / "count_reference"
        run_stage("NERFACTO_REFERENCE_COUNT", ["bash", count / "count_rgb.sbatch",
                  count, work, cfg["weights"]], env=env)
    except Exception as error:
        errors["nerfacto"] = f"{stage}: {error}"
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / f"{plant}_result.json",
          {"dataset": video["dataset"], "plant": plant, "errors": errors})
    if errors:
        raise RuntimeError(f"{plant}: {errors}")


def status(batch):
    spec = read(batch)
    root = Path(spec["root"])
    for video in spec["videos"]:
        folder = root / video["dataset"]
        plant = video["plant"]
        state = folder / f"{plant}_result.json"
        svr = folder / "svraster" / plant / "summary.json"
        nerf = sorted((folder / "nerfacto" / plant).glob("count_rgb_*/tracks/run_summary.csv"))
        print(video["dataset"], plant, read(state)["errors"] if state.exists() else "pending/running",
              f"SVRaster={svr if svr.exists() else '-'}",
              f"Nerfacto={nerf[-1] if nerf else '-'}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Validate inputs and snapshot code; add --submit to queue jobs")
    for name, path in {
        "output": HOME / "FieldSoybeanVideoRuns",
        "pi3": HOME / "Pi3", "nerf-python": HOME / "venvs/nerfstudio_new/bin/python",
        "svr-python": HOME / "venvs/svraster/bin/python",
        "weights": HOME / "soybean_annotations/runs/grouped_maskrcnn_DUHOWcp0/allseven/fresh_model.pt",
        "reference": HOME / "fieldSoybean_cloudCompare_annotation",
    }.items():
        p.add_argument("--" + name, type=Path, default=path)
    p.add_argument("--videos", nargs="+", type=Path, required=True)
    p.add_argument("--mask-python", type=Path)
    p.add_argument("--svr-repo", type=Path)
    p.add_argument("--allow-svr-commit", action="store_true")
    p.add_argument("--plants", nargs="+")
    p.add_argument("--alphas", type=float, nargs="+", default=[1., .6])
    p.add_argument("--gpus", type=int, default=10)
    p.add_argument("--fps", type=float, default=4.)
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--pi3-edge", type=int, default=336)
    p.add_argument("--nerf-implementation", choices=["torch", "tcnn"], default="torch")
    p.add_argument("--partition", default="compute-group")
    p.add_argument("--submit", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("batch", type=Path)
    p.add_argument("index", type=int)
    p = sub.add_parser("status")
    p.add_argument("--batch", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        submit(args)
    elif args.command == "worker":
        worker(args.batch, args.index)
    else:
        status(args.batch or Path(read(CODE / "last_run.json")["batch"]))


if __name__ == "__main__":
    main()
