"""Measure original Whisper Large-v3 on the full Sagalee dev split."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "prepared" / "sagalee" / "openslr-157-v1" / "dev"
CHECKPOINT = ROOT / "models" / "openai-whisper" / "large-v3.pt"
SCORER = ROOT / "upstream-sagalee" / "wenet" / "tools" / "compute-wer.py"
SCORE_WRAPPER = ROOT / "scripts" / "score_wer.py"
DECODE_OPTIONS = {
    "task": "transcribe",
    "language": None,
    "temperature": 0.0,
    "beam_size": 10,
    "fp16": True,
    "condition_on_previous_text": False,
    "verbose": None,
}


def decode_shard(gpu, records, output):
    import soundfile
    import torch
    import torchaudio
    import whisper

    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    model = whisper.load_model(str(CHECKPOINT), device=f"cuda:{gpu}")
    model.eval()
    with torch.inference_mode(), output.open("w", encoding="utf-8", buffering=1) as stream:
        for index, record in enumerate(records, 1):
            audio, rate = soundfile.read(record["wav"], dtype="float32", always_2d=True)
            mono = torch.from_numpy(audio.mean(axis=1))
            if rate != whisper.audio.SAMPLE_RATE:
                mono = torchaudio.functional.resample(mono, rate, whisper.audio.SAMPLE_RATE)
            result = model.transcribe(mono, **DECODE_OPTIONS)
            stream.write(json.dumps({
                "key": record["key"], "language": result["language"], "text": result["text"],
            }, ensure_ascii=False) + "\n")
            if index % 25 == 0 or index == len(records):
                print(f"GPU {gpu}: decoded {index}/{len(records)} clips", flush=True)


def score_dev(run, reference_ids, shards):
    results = {}
    for shard in shards:
        with shard.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                key = record["key"]
                if key in results:
                    raise ValueError(f"Duplicate prediction for {key}")
                results[key] = record
    if results.keys() != set(reference_ids):
        raise ValueError("Decoded utterance IDs do not match the full dev references")

    hypotheses = run / "hypotheses.txt"
    with hypotheses.open("w", encoding="utf-8") as stream:
        for key in reference_ids:
            # Use the pilot's case-insensitive scorer for both sets of model outputs.
            text = " ".join(results[key]["text"].split())
            stream.write(f"{key} {text}\n")
    languages = Counter(record["language"] for record in results.values())
    (run / "detected_languages.json").write_text(
        json.dumps(languages, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    score = subprocess.check_output([
        sys.executable, str(SCORE_WRAPPER), "--char=0", "--v=0", str(DEV / "text"), str(hypotheses),
    ], text=True)
    (run / "dev.wer").write_text(score, encoding="utf-8")
    print(score, end="")
    print(f"WER saved to {run / 'dev.wer'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--score-only", type=Path, metavar="RUN_DIR",
                        help="Score previously saved prediction shards without CUDA")
    args = parser.parse_args()

    for path in (SCORER, DEV / "data.list", DEV / "text"):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    with (DEV / "data.list").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    with (DEV / "text").open(encoding="utf-8") as stream:
        reference_ids = [line.split(maxsplit=1)[0] for line in stream]
    manifest_ids = [record["key"] for record in records]
    if not records or sorted(manifest_ids) != sorted(set(reference_ids)) or len(reference_ids) != len(records):
        parser.error("The dev manifest and references must contain the same unique utterance IDs")

    if args.score_only is not None:
        shards = sorted(args.score_only.glob("predictions-gpu-*.jsonl"))
        if not shards:
            parser.error(f"No saved prediction shards in {args.score_only}")
        score_dev(args.score_only, reference_ids, shards)
        return

    import torch

    if not CHECKPOINT.is_file():
        parser.error(f"Missing input: {CHECKPOINT}")
    if torch.cuda.device_count() < args.gpus:
        parser.error(f"This run needs {args.gpus} visible CUDA GPU(s)")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="sagalee-large-v3-zero-shot-", dir=runs))
    (run / "settings.json").write_text(json.dumps({
        "checkpoint": str(CHECKPOINT), "gpus": args.gpus, "decode": DECODE_OPTIONS,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Decoding {len(records)} dev clips. Outputs: {run}", flush=True)
    shards = [run / f"predictions-gpu-{gpu}.jsonl" for gpu in range(args.gpus)]
    with ProcessPoolExecutor(max_workers=args.gpus, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [
            pool.submit(decode_shard, gpu, records[gpu::args.gpus], output)
            for gpu, output in enumerate(shards)
        ]
        for job in jobs:
            job.result()
    score_dev(run, reference_ids, shards)


if __name__ == "__main__":
    main()
