"""Measure full-model Sagalee training throughput without exporting checkpoints."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
WENET = ROOT / "upstream-sagalee" / "wenet"
RECIPE = WENET / "examples" / "aishell" / "whisper"
DATA = ROOT / "data" / "prepared" / "sagalee" / "openslr-157-v1"
INITIAL = (
    ROOT / "runs" / "sagalee-large-v3" / "init"
    / "wenet_whisper.remove-subsample.init-ctc.pt"
)


def run_worker():
    import torch
    import torch.distributed as dist
    from wenet.bin import train
    from wenet.utils import executor

    train_epoch = executor.Executor.train
    batch_forward = executor.batch_forward

    def skip_checkpoint(model, info_dict):
        pass

    def measure_epoch(self, *args, **kwargs):
        clips = 0

        def count_batch(model, batch, *args, **kwargs):
            nonlocal clips
            result = batch_forward(model, batch, *args, **kwargs)
            clips += batch["target_lengths"].numel()
            return result

        device = torch.cuda.current_device()
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        executor.batch_forward = count_batch
        try:
            train_epoch(self, *args, **kwargs)
        finally:
            executor.batch_forward = batch_forward
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        rank = dist.get_rank()
        print(
            f"BENCHMARK rank={rank} clips={clips} "
            f"peak_allocated_gib={torch.cuda.max_memory_allocated(device) / 2**30:.2f} "
            f"peak_reserved_gib={torch.cuda.max_memory_reserved(device) / 2**30:.2f}",
            flush=True,
        )
        clip_count = torch.tensor(clips, device=f"cuda:{device}")
        seconds = torch.tensor(elapsed, device=f"cuda:{device}", dtype=torch.float64)
        dist.all_reduce(clip_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f"BENCHMARK total_clips={clip_count.item()} "
                f"train_seconds={seconds.item():.2f} "
                f"clips_per_second={clip_count.item() / seconds.item():.2f}",
                flush=True,
            )
        if clip_count.item() == 0:
            raise RuntimeError("The benchmark processed no training clips")

    # Keep WeNet's actual training and dev loop. Skip both checkpoint exports.
    train.save_model = skip_checkpoint
    executor.Executor.train = measure_epoch
    train.main()


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()

    import torch
    import yaml

    if torch.cuda.device_count() < args.gpus or any(
        torch.cuda.get_device_capability(device)[0] < 8 for device in range(args.gpus)
    ):
        parser.error(f"This benchmark needs {args.gpus} BF16-capable CUDA GPU(s)")
    recipe_config = RECIPE / "conf" / "finetune_whisper_largev3_conv2d4.yaml"
    if not INITIAL.is_file() or not recipe_config.is_file():
        parser.error("The upstream checkout and converted smoke-test weights are required")

    training_lines = (DATA / "train" / "data.list").read_text().splitlines()
    dev_lines = (DATA / "dev" / "data.list").read_text().splitlines()
    if len(training_lines) < 512 or len(dev_lines) < 8:
        parser.error("The prepared Sagalee train and dev manifests are required")
    sample = random.Random(777).sample(training_lines, 512)

    config = yaml.safe_load(recipe_config.read_text())
    config["input_dim"] = config["dataset_conf"]["log_mel_spectrogram_conf"]["num_mel_bins"]
    config["max_epoch"] = 1
    config["dataset_conf"]["batch_conf"].update(batch_type="static", batch_size=2 // args.gpus)
    deepspeed = json.loads((ROOT / "configs" / "deepspeed-3090.json").read_text())
    if args.gpus == 2:
        del deepspeed["zero_optimization"]["offload_optimizer"]
        del deepspeed["optimizer"]
        # WeNet constructs Adam on CPU parameters before ZeRO moves its shards.
        # Standard Adam supports that initialization; avoid foreach temporaries.
        config["optim_conf"]["foreach"] = False

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix=f"speed-{args.gpus}gpu-", dir=runs))
    (run / "train.list").write_text("\n".join(sample) + "\n")
    (run / "dev.list").write_text("\n".join(dev_lines[:8]) + "\n")
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run / "deepspeed.json").write_text(json.dumps(deepspeed, indent=2) + "\n")
    (run / "model").mkdir()

    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc_per_node={args.gpus}", str(Path(__file__).resolve()), "--worker",
        "--train_engine", "deepspeed", "--deepspeed_config", str(run / "deepspeed.json"),
        "--deepspeed.save_states", "model_only", "--ddp.dist_backend", "nccl",
        "--config", str(run / "config.yaml"), "--data_type", "raw",
        "--train_data", str(run / "train.list"), "--cv_data", str(run / "dev.list"),
        "--checkpoint", str(INITIAL), "--model_dir", str(run / "model"),
        "--tensorboard_dir", str(run / "tensorboard"), "--num_workers", "2",
        "--prefetch", "2", "--pin_memory",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(WENET), env.get("PYTHONPATH"))))
    print(f"Benchmark log: {run / 'train.log'}", flush=True)
    with (run / "train.log").open("w") as log, subprocess.Popen(
        command, cwd=RECIPE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    # WeNet creates this symlink even though the benchmark skips exporting weights.
    final_link = run / "model" / "final.pt"
    if final_link.is_symlink():
        final_link.unlink()
    return process.returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.argv.pop(1)
        run_worker()
    else:
        raise SystemExit(launch())
