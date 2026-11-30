#!/usr/bin/env bash
set -euo pipefail

root=$(dirname "$(realpath "$0")")
upstream="$root/upstream-sagalee"
wenet="$upstream/wenet"
recipe="$wenet/examples/aishell/whisper"
config_source="$recipe/conf/finetune_whisper_largev3_conv2d4.yaml"
raw="$root/data/raw/sagalee/openslr-157"
data="$root/data/prepared/sagalee/openslr-157-v1"
checkpoint="$root/models/openai-whisper/large-v3.pt"
ds_config="$root/configs/deepspeed-3090.json"
pilot_training=false
case ${1:-} in
  prepare|smoke|train|evaluate) default_run_id=sagalee-large-v3 ;;
  pilot) default_run_id=sagalee-large-v3-pilot; pilot_training=true ;;
  pilot-evaluate) default_run_id=sagalee-large-v3-pilot ;;
  frontend-pilot) default_run_id=sagalee-large-v3-frontend-pilot; pilot_training=true ;;
  frontend-pilot-evaluate) default_run_id=sagalee-large-v3-frontend-pilot ;;
  *) printf 'Usage: bash baseline.sh prepare [split-root] | {smoke|train|evaluate|pilot|pilot-evaluate|frontend-pilot|frontend-pilot-evaluate}\n' >&2; exit 2 ;;
esac
run_id=${RUN_ID:-$default_run_id}
if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  printf 'Invalid RUN_ID: %s\n' "$run_id" >&2
  exit 2
fi
run="$root/runs/$run_id"
initial="$run/init/wenet_whisper.remove-subsample.init-ctc.pt"
model="$run/model"
epochs=15
gpu_count=1
batch_size=2
train_list="$data/train/data.list"
dev_list="$data/dev/data.list"

export PYTHONPATH="$wenet${PYTHONPATH:+:$PYTHONPATH}"

case $1 in
  prepare)
    source_dir=${2:-"$raw/extracted/sagalee"}
    python "$root/scripts/prepare_sagalee.py" "$source_dir" "$data"
    if [[ $# -eq 1 && -f "$raw/archive.sha256" ]]; then
      cp "$raw/archive.sha256" "$data/source-archive.sha256"
    fi
    ;;
  smoke|train|pilot|frontend-pilot)
    if [[ $pilot_training == true ]]; then
      initial="$root/runs/sagalee-large-v3/init/wenet_whisper.remove-subsample.init-ctc.pt"
      ds_config="$root/configs/deepspeed-3090-2gpu.json"
      gpu_count=2
      batch_size=1
      epochs=2
      required_files=("$initial" "$data/dev/text")
      if [[ $1 == frontend-pilot ]]; then
        baseline_init="$root/runs/sagalee-large-v3/init/wenet_whisper.pt"
        control="$root/runs/sagalee-large-v3-pilot"
        config_source="$control/config.yaml"
        ds_config="$control/deepspeed.json"
        initial="$run/init/wenet_whisper.pretrained-frontend.init-ctc.pt"
        required_files=("$baseline_init" "$control/train.list" "$control/dev.list"
                        "$control/manifests.sha256" "$config_source" "$ds_config" "$data/dev/text")
      fi
    else
      required_files=("$checkpoint" "$data/test/data.list")
    fi
    for required_file in "$train_list" "$dev_list" "${required_files[@]}"; do
      if [[ ! -s "$required_file" ]]; then
        printf 'Missing input: %s\n' "$required_file" >&2
        exit 1
      fi
    done
    if [[ $pilot_training == true ]]; then
      python -c 'import torch; raise SystemExit(0 if torch.cuda.device_count() >= 2 and all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(2)) else "Two BF16-capable CUDA GPUs are required")'
    else
      python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "A BF16-capable CUDA GPU is required")'
    fi
    if [[ $1 == smoke ]]; then
      run="$run/smoke"
      model="$run/model"
      epochs=1
      mkdir -p "$run"
      train_list="$run/train.list"
      dev_list="$run/dev.list"
      head -n 16 "$data/train/data.list" > "$train_list"
      head -n 8 "$data/dev/data.list" > "$dev_list"
    fi
    if [[ -e "$model" ]]; then
      printf 'Refusing to overwrite an existing training run: %s\n' "$model" >&2
      exit 1
    fi
    if [[ $pilot_training == true ]]; then
      mkdir -p "$run"
      if [[ $1 == frontend-pilot ]]; then
        sha256sum --check "$control/manifests.sha256"
        cp "$control/train.list" "$control/dev.list" "$run/"
      else
        python - "$data" "$run" <<'PY'
from pathlib import Path
import random
import sys

data, run = map(Path, sys.argv[1:])
for split, count in (("train", 2000), ("dev", 128)):
    lines = (data / split / "data.list").read_text(encoding="utf-8").splitlines()
    sample = random.Random(777).sample(lines, count)
    (run / f"{split}.list").write_text("\n".join(sample) + "\n", encoding="utf-8")
PY
      fi
      train_list="$run/train.list"
      dev_list="$run/dev.list"
    fi
    if [[ ! -s "$initial" ]]; then
      init_dir=$(dirname "$initial")
      mkdir -p "$init_dir"
      raw_init="$init_dir/wenet_whisper.pt"
      remove_args=(--remove_list encoder.embed.conv)
      if [[ $1 == frontend-pilot ]]; then
        raw_init="$baseline_init"
        remove_args=()
      else
        python "$wenet/wenet/whisper/convert_whisper_to_wenet_config_and_ckpt.py" \
          --whisper_ckpt "$checkpoint" --output_dir "$init_dir"
      fi
      python "$recipe/local/modify_ckpt.py" "${remove_args[@]}" \
        --add_list '{"ctc.ctc_lo.weight": "decoder.embed.0.weight"}' \
        --input_ckpt "$raw_init" --output_ckpt "$initial.tmp"
      mv "$initial.tmp" "$initial"
    fi

    # The pinned loader requires input_dim for Whisper but the sample YAML omits it.
    python - "$config_source" "$run/config.yaml" "$epochs" "$batch_size" "$1" <<'PY'
import sys
import yaml

source, target, epochs, batch_size, mode = sys.argv[1:]
with open(source, encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
config["input_dim"] = config["dataset_conf"]["log_mel_spectrogram_conf"]["num_mel_bins"]
config["max_epoch"] = int(epochs)
config["dataset_conf"]["batch_conf"].update(batch_type="static", batch_size=int(batch_size))
if mode in ("pilot", "frontend-pilot"):
    config["scheduler_conf"]["warmup_steps"] = 200
if mode == "frontend-pilot":
    # Use the convolution layout that matches the original Whisper weights.
    config["encoder_conf"]["input_layer"] = "conv1d2"
with open(target, "w", encoding="utf-8") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PY
    cp "$ds_config" "$run/deepspeed.json"
    score_split=test
    if [[ $pilot_training == true ]]; then
      score_split=dev
      git -C "$wenet" diff HEAD -- wenet/utils/train_utils.py > "$run/wenet-checkpoint-export.patch"
    fi
    sha256sum "$train_list" "$dev_list" "$data/$score_split/data.list" "$data/$score_split/text" > "$run/manifests.sha256"
    if [[ -f "$data/source-archive.sha256" ]]; then
      cp "$data/source-archive.sha256" "$run/source-archive.sha256"
    fi
    git -C "$wenet" rev-parse HEAD > "$run/wenet-revision.txt"
    python -m pip freeze > "$run/packages.txt"
    mkdir -p "$model"
    cd "$recipe"
    torchrun --standalone --nproc_per_node="$gpu_count" "$wenet/wenet/bin/train.py" \
      --train_engine deepspeed --deepspeed_config "$run/deepspeed.json" \
      --deepspeed.save_states model_only --ddp.dist_backend nccl \
      --config "$run/config.yaml" \
      --data_type raw --train_data "$train_list" --cv_data "$dev_list" \
      --checkpoint "$initial" --model_dir "$model" --tensorboard_dir "$run/tensorboard" \
      --num_workers 2 --prefetch 2 --pin_memory 2>&1 | tee "$run/train.log"
    ;;
  evaluate|pilot-evaluate|frontend-pilot-evaluate)
    if [[ $1 != evaluate ]]; then
      score_split=dev
      score_epochs=(1)
      score_checkpoint="$model/epoch_1.pt"
    else
      score_split=test
      score_epochs=(12 13 14)
      score_checkpoint="$run/avg-last3.pt"
    fi
    for epoch in "${score_epochs[@]}"; do
      test -s "$model/epoch_$epoch.pt" || {
        printf 'Missing epoch %s checkpoint in %s\n' "$epoch" "$model" >&2
        exit 1
      }
    done
    sha256sum --check "$run/manifests.sha256"
    cd "$recipe"
    if [[ $1 == evaluate ]]; then
      # This filter selects exactly the final three epochs.
      python "$wenet/wenet/bin/average_model.py" --src_path "$model" --dst_model "$score_checkpoint" \
        --mode epoch --min_epoch 12 --max_epoch 14 --num 3 --val_best
    fi
    python "$wenet/wenet/bin/recognize.py" --gpu 0 --modes attention \
      --config "$model/train.yaml" --data_type raw --test_data "$data/$score_split/data.list" \
      --checkpoint "$score_checkpoint" --beam_size 10 --batch_size 4 --result_dir "$run/$score_split"
    ref="$data/$score_split/text"
    hyp="$run/$score_split/attention/text"
    # WeNet's scorer silently skips missing hypotheses; compare IDs before scoring.
    LC_ALL=C sort -u -c <(cut -f 1 "$ref" | LC_ALL=C sort)
    diff -u <(cut -f 1 "$ref" | LC_ALL=C sort) <(cut -d ' ' -f 1 "$hyp" | LC_ALL=C sort)
    python "$root/scripts/score_wer.py" --char=0 --v=0 "$ref" "$hyp" | tee "$run/$score_split.wer"
    ;;
esac
