"""Compare attention and CTC decoding on fixed samples from the Sagalee pilot."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
WENET = ROOT / "upstream-sagalee" / "wenet"
DEV = ROOT / "data" / "prepared" / "sagalee" / "openslr-157-v1" / "dev"
MODE_NAMES = ("attention", "ctc_greedy_search")
SAMPLE_SIZE = 32


def read_transcripts(path):
    transcripts = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            key, *words = line.split()
            if key in transcripts:
                raise ValueError(f"Duplicate utterance {key} in {path}")
            transcripts[key] = " ".join(words)
    return transcripts


def has_repetition(text):
    return any(sum(1 for _ in group) >= 5 for _, group in groupby(text.upper().split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=ROOT / "runs" / "sagalee-large-v3-pilot")
    parser.add_argument("--split", choices=("dev", "train"), default="dev",
                        help="Sample the full dev split or the clips the pilot trained on")
    args = parser.parse_args()
    pilot = args.pilot_dir.resolve()
    model = pilot / "model"
    required = (model / "epoch_1.pt", model / "train.yaml", pilot / "manifests.sha256")
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f"Missing pilot input: {path}")
    subprocess.run(["sha256sum", "--check", str(pilot / "manifests.sha256")], check=True, cwd=ROOT)

    source = pilot / "train.list" if args.split == "train" else DEV / "data.list"
    lines = source.read_text(encoding="utf-8").splitlines()
    sample = random.Random(2026).sample(lines, SAMPLE_SIZE)
    records = [json.loads(line) for line in sample]
    keys = [record["key"] for record in records]
    if args.split == "train":
        reference = {record["key"]: record["txt"] for record in records}
    else:
        reference = read_transcripts(DEV / "text")
    if len(set(keys)) != SAMPLE_SIZE or not set(keys) <= reference.keys():
        raise ValueError("The sample must contain unique IDs with matching references")

    output = Path(mkdtemp(prefix=f"diagnostic-{args.split}-", dir=pilot))
    manifest = output / f"{args.split}.list"
    manifest.write_text("\n".join(sample) + "\n", encoding="utf-8")
    reference_path = output / "reference.txt"
    reference_path.write_text("".join(f"{key}\t{reference[key]}\n" for key in keys), encoding="utf-8")
    print(f"Decoding {SAMPLE_SIZE} {args.split} clips with both modes. Outputs: {output}", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(WENET), env.get("PYTHONPATH"))))
    subprocess.run([
        sys.executable, str(WENET / "wenet" / "bin" / "recognize.py"),
        "--gpu", "0", "--modes", *MODE_NAMES, "--data_type", "raw",
        "--config", str(model / "train.yaml"), "--checkpoint", str(model / "epoch_1.pt"),
        "--test_data", str(manifest), "--beam_size", "10", "--batch_size", "4",
        "--result_dir", str(output),
    ], cwd=WENET / "examples" / "aishell" / "whisper", env=env, check=True)

    predictions = {}
    summary = [f"Same checkpoint and {SAMPLE_SIZE} {args.split} clips for both decoding modes."]
    for mode in MODE_NAMES:
        hypothesis_path = output / mode / "text"
        texts = read_transcripts(hypothesis_path)
        if texts.keys() != set(keys):
            raise ValueError(f"Decoded utterance IDs for {mode} do not match the sample")
        predictions[mode] = texts
        score = subprocess.check_output([
            sys.executable, str(ROOT / "scripts" / "score_wer.py"), "--char=0", "--v=0",
            str(reference_path), str(hypothesis_path),
        ], text=True)
        (output / f"{mode}.wer").write_text(score, encoding="utf-8")
        repeated = sum(has_repetition(text) for text in texts.values())
        empty = sum(not text for text in texts.values())
        summary.append(f"{mode}: {score.strip()}")
        summary.append(f"  Repeated a word at least 5 times in a row: {repeated}/{SAMPLE_SIZE}. Empty: {empty}/{SAMPLE_SIZE}.")

    with (output / "examples.tsv").open("w", encoding="utf-8") as stream:
        stream.write("utterance\treference\t" + "\t".join(MODE_NAMES) + "\n")
        for key in keys:
            stream.write("\t".join((key, reference[key], *(predictions[mode][key] for mode in MODE_NAMES))) + "\n")
    report = "\n".join(summary) + "\n"
    (output / "summary.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Summary saved to {output / 'summary.txt'}")


if __name__ == "__main__":
    main()
