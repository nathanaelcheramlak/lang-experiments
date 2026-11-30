# Sagalee baseline setup on JupyterHub

Run these commands in a JupyterLab terminal on the server. Open **File → New → Terminal** and work through one numbered step at a time. If a command fails, stop at that step and share the command and its error output. Update this guide once the fix is confirmed on the server, including any later commands that depend on it.

## Where to pick up

The pinned upstream checkout, `.venv310` environment, Whisper checkpoint, and Sagalee manifests are ready. Preparation reported **50,008 train**, **2,387 dev**, and **1,178 test** utterances. The smoke test passed on one RTX 3090 with eight training batches, dev validation, and a verified 6.3 GiB `epoch_0.pt` export. The two-GPU benchmark measured **0.54 clips/sec**, which projects to roughly **16 days of training** for the full baseline. The original Whisper checkpoint scored **120.04% dev WER** and the short WeNet pilot scored **201.12% dev WER**. See Step 8 for the comparison.

Steps 1–5 can run on the current GTX 1080 Ti allocation. Steps 6–8 use **one RTX 3090**. The training recipe requires BF16 and the launcher uses one GPU.

## 1. Find the clone and check disk space

Run each line separately and press Enter after each one.

```bash
cd /home/jovyan/projects/lang-experiments
pwd
ls
df -h .
```

If `cd` fails, use the actual location of your clone. `ls` should show `baseline.sh`, `configs`, and `scripts`. Use a path without spaces on persistent storage so you can return to it on the 3090 server. The repo budgets about **175 GB of free disk** for the full workflow, including training checkpoints. Check your storage quota if it is reported separately from `df`.

## 2. Check the pinned WeNet checkout

```bash
ls upstream-sagalee/wenet/requirements.txt
```

If the file is listed, go to Step 3. If `upstream-sagalee` is absent, fetch the code and its submodule. If the directory already exists but the requirements file is missing, run the checkout and submodule commands.

```bash
git clone --no-checkout https://github.com/turinaf/sagalee.git upstream-sagalee
git -C upstream-sagalee checkout --detach 6a6996e105de33ff754439c447cde7a547140d08
git -C upstream-sagalee submodule update --init
```

The detached checkout pins the upstream code to the commit this baseline expects.

## 3. Activate a Python 3.10 environment

First check whether the original environment works on this server.

```bash
.venv/bin/python --version
```

If it prints `Python 3.10.x`, run `source .venv/bin/activate` and proceed to Step 4. If you already created `.venv310` in a previous session, check `.venv310/bin/python --version` and activate it with `source .venv310/bin/activate` if it works.

If neither environment works, the following fallback uses `uv` to create a fresh Python 3.10 environment. Keep your home directory on persistent storage if you use this option. The helper uses the server's Python 3.12, while the training environment gets its own Python 3.10.

```bash
python -m venv "$HOME/.venvs/lang-experiments-bootstrap"
"$HOME/.venvs/lang-experiments-bootstrap/bin/python" -m pip install uv
"$HOME/.venvs/lang-experiments-bootstrap/bin/uv" venv --python 3.10 --seed "$HOME/.venvs/lang-experiments-py310"
source "$HOME/.venvs/lang-experiments-py310/bin/activate"
```

Whichever environment you activated, verify that it has Python 3.10 and that pip belongs to it.

```bash
python --version
python -m pip --version
printf '%s\n' "$VIRTUAL_ENV"
```

For the `.venv310` environment confirmed on your server, run `source .venv310/bin/activate` from the repo root in each new terminal, including on the 3090 server.

## 4. Install the packages

Use the active environment's directory for temporary files and compiled extensions.

```bash
mkdir -p "$VIRTUAL_ENV/tmp" "$VIRTUAL_ENV/torch-extensions"
export TMPDIR="$VIRTUAL_ENV/tmp"
export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/torch-extensions"
export PIP_NO_CACHE_DIR=1
export MAX_JOBS=2
```

Install the pinned PyTorch and audio packages. Pip will reuse them if they are already installed in this environment.

```bash
python -m pip install 'torch==2.2.2+cu121' 'torchaudio==2.2.2+cu121' --index-url https://download.pytorch.org/whl/cu121
```

The earlier install failed with `No module named 'pkg_resources'` while building `openai-whisper==20231117`. The first two commands below fixed that error on your server. If Whisper is already installed in the active environment, resume at the last command, which installs the remaining packages and resolves Whisper's dependencies.

```bash
python -m pip install 'setuptools==80.9.0' wheel
python -m pip install --no-build-isolation --no-deps 'openai-whisper==20231117'
python -m pip install -r upstream-sagalee/wenet/requirements.txt 'numpy==1.26.4' 'deepspeed==0.14.5' ninja 'py7zr>=1,<2' && python -m pip check
```

The TextGrid build paused after `Installing build dependencies ... done`, then finished as part of the regular install. Continue when the terminal prompt returns and `pip check` prints `No broken requirements found`.

## 5. Download and prepare the data

```bash
bash scripts/fetch.sh sagalee
bash scripts/fetch.sh large-v3
bash baseline.sh prepare data/raw/sagalee/openslr-157/extracted
```

The first command downloads and extracts the Sagalee dataset. The second downloads and verifies the pretrained Whisper weights. You can run the two downloads in separate terminals with `.venv310` active in each. Rerun an interrupted download to resume it.

After curl reaches 100%, the script checks the archive and extracts it. These stages can run quietly for a while. Once the Sagalee command prints `Sagalee extracted under ...` and the prompt returns, run the `prepare` command above. The archive extracted `train`, `dev`, and `test` directly under `extracted/`, so pass that directory explicitly. The default path looks under `extracted/sagalee/` and produced `No WAV files found` on your server.

Preparation builds lists that match each audio file to its transcript. Expect **50,008 train**, **2,387 dev**, and **1,178 test** utterances. Keep the data and the repo at the same absolute path when you switch servers because the lists store absolute audio paths. If preparation already succeeded, reuse the existing lists.

**Stop here on a 1080 Ti server.**

## 6. Switch to an RTX 3090 server

Request one RTX 3090 and about **64 GB of container RAM**. The CPU optimizer and checkpoint export need RAM even during the smoke test. Check your Hub's idle and maximum runtime limits before committing to the full run.

Open the same repo path in a new JupyterLab terminal. Run the activation command that worked in Step 3, then check the allocation and restore the build settings.

```bash
python --version
nvidia-smi -L
nvcc --version
cat /sys/fs/cgroup/memory.max
df -h /dev/shm
mkdir -p "$VIRTUAL_ENV/tmp" "$VIRTUAL_ENV/torch-extensions"
export TMPDIR="$VIRTUAL_ENV/tmp"
export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/torch-extensions"
export MAX_JOBS=2
```

The GPU list should show a 3090. If a mix of GPU models is visible, set `CUDA_VISIBLE_DEVICES` to the full `GPU-...` UUID of the 3090 assigned to you before Step 7. The memory limit is in bytes, and `max` means there is no limit at that cgroup level. If `memory.max` is missing, see the alternate memory check in the [README](README.md#server-setup).

The current Ubuntu 24.04 server has CUDA toolkit 12.6. DeepSpeed 0.14.5's compatibility check does not accept it with PyTorch's CUDA 12.1 wheel. DeepSpeed 0.15.4 accepts this combination, and its CPUAdam extension built and loaded successfully with the cuRAND setting below.

```bash
python -m pip install 'deepspeed==0.15.4' && python -m pip check
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
```

If the upgrade already succeeded in the active environment, only run the two `export` commands. Repeat those exports when you open a new terminal on this server.

## 7. Check CUDA and run the smoke test

### Restore the SoX library path

In each new terminal, after activating `.venv310`, make the locally extracted SoX libraries visible to TorchAudio.

```bash
sox_root="$VIRTUAL_ENV/sox-runtime"
export LD_LIBRARY_PATH="$sox_root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If you are setting up a fresh environment on this Ubuntu 24.04 amd64 image and the audio import fails with `libsox.so` missing, extract the four Ubuntu packages locally. The current environment already has these libraries.

```bash
sox_root="$VIRTUAL_ENV/sox-runtime"
mkdir -p "$sox_root" &&
curl -fL 'https://archive.ubuntu.com/ubuntu/pool/universe/s/sox/libsox3_14.4.2+git20190427-4build4_amd64.deb' -o "$sox_root/libsox3.deb" &&
dpkg-deb -x "$sox_root/libsox3.deb" "$sox_root" &&
curl -fL 'https://archive.ubuntu.com/ubuntu/pool/main/libt/libtool/libltdl7_2.4.7-7build1_amd64.deb' -o "$sox_root/libltdl7.deb" &&
dpkg-deb -x "$sox_root/libltdl7.deb" "$sox_root" &&
curl -fL 'https://archive.ubuntu.com/ubuntu/pool/main/f/file/libmagic1t64_5.45-3build1_amd64.deb' -o "$sox_root/libmagic.deb" &&
dpkg-deb -x "$sox_root/libmagic.deb" "$sox_root" &&
curl -fL 'https://archive.ubuntu.com/ubuntu/pool/universe/libg/libgsm/libgsm1_1.0.22-1build1_amd64.deb' -o "$sox_root/libgsm.deb" &&
dpkg-deb -x "$sox_root/libgsm.deb" "$sox_root" &&
ln -sfn libsox.so.3 "$sox_root/usr/lib/x86_64-linux-gnu/libsox.so"
```

After extracting, run the library-path export above. `ldd "$sox_root/usr/lib/x86_64-linux-gnu/libsox.so" | grep 'not found'` should print no lines. The audio check read a mono Sagalee recording with 81,120 samples at 24,000 Hz using `torchaudio.load(..., backend="sox")`.

### Build CPUAdam and launch the smoke test

On this server the CPUAdam build reached the linker and stopped at `cannot find -lcurand`. The CUDA toolkit did not provide the unversioned filename at the library path used by the build. PyTorch's environment contains `libcurand.so.10`, so add the linker filename and expose the installed library. Run these commands from the repo with `.venv310` active. Restore both exports in each new terminal along with the SoX path above.

```bash
curand_dir="$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib"
ls -l "$curand_dir/libcurand.so.10"
mkdir -p "$VIRTUAL_ENV/curand-link"
ln -sfn "$curand_dir/libcurand.so.10" "$VIRTUAL_ENV/curand-link/libcurand.so"
export LIBRARY_PATH="$VIRTUAL_ENV/curand-link${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$curand_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Paste the entire block below. It checks CUDA and BF16, loads WeNet's audio code, and builds DeepSpeed's CPU optimizer extension. The first build can take a few minutes.

```bash
PYTHONPATH="$PWD/upstream-sagalee/wenet" python - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME

print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda, "Toolkit:", CUDA_HOME)
assert CUDA_HOME, "CUDA toolkit not found; verify nvcc is on PATH"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA is required"

from wenet.dataset import processor
from deepspeed.ops.op_builder import CPUAdamBuilder

CPUAdamBuilder().load()
print("WeNet audio imports and DeepSpeed CPUAdam preflight passed")
PY
```

### Checkpoint export with DeepSpeed 0.15.4

The pinned WeNet checkout passes a single filename to the checkpoint converter. DeepSpeed 0.15.4's exporter expects an output directory and imports `huggingface_hub` for sharding. On the existing server checkout, the following local edit let WeNet reconstruct FP32 weights and save them to its usual `.pt` file. Apply it once per checkout when using DeepSpeed 0.15.4. It is already in place on the current server.

```bash
python - <<'PY'
from pathlib import Path
import re

path = Path("upstream-sagalee/wenet/wenet/utils/train_utils.py")
source = path.read_text(encoding="utf-8")
old = "convert_zero_checkpoint_to_fp32_state_dict"
new = "get_fp32_state_dict_from_zero_checkpoint"
pattern = rf"{old}\(\s*model_dir,\s*save_model_path,\s*tag=tag,?\s*\)"

updated, count = re.subn(
    pattern,
    f"torch.save({new}(model_dir, tag=tag), save_model_path)",
    source,
)
if count != 1 or updated.count(old) != 1:
    raise SystemExit("Expected one checkpoint export call and import. No changes made.")

updated = updated.replace(old, new)
compile(updated, str(path), "exec")
path.write_text(updated, encoding="utf-8")
print("Checkpoint export fix applied")
PY
```

### Run and verify the smoke test

If retrying a failed smoke test, move the failed directory aside before relaunching. This preserves the log and any partially written checkpoints. The converted Whisper weights are in the separate `init` directory and can be reused.

```bash
mv -T runs/sagalee-large-v3/smoke "runs/sagalee-large-v3/smoke.failed-$(date +%Y%m%d-%H%M%S)"
```

To start a smoke test:

```bash
bash baseline.sh smoke
```

This trains on 16 clips, validates on 8, and exports a checkpoint. The epoch export can be quiet for several minutes while the weights are reconstructed and saved. Once the terminal prompt returns without an error, verify that the checkpoint is nonempty:

```bash
test -s runs/sagalee-large-v3/smoke/model/epoch_0.pt &&
  ls -lh runs/sagalee-large-v3/smoke/model/epoch_0.pt
```

Longer clips in the full dataset can still use more GPU memory than the smoke batches.

## 8. Train and evaluate

### Measure two-GPU throughput first

In the terminal that passed the smoke test, run:

```bash
python scripts/benchmark_training.py --gpus 2
```

The benchmark reuses the converted weights and samples 512 clips from the training manifest with a fixed seed. It runs full-model BF16 training with ZeRO-2 and GPU-side Adam, one clip per GPU per update. It skips model checkpoint exports. Look for `BENCHMARK` lines with the training clip count, clips per second, and peak VRAM per GPU. Logs and settings are saved under `runs/speed-2gpu-*`. A one-GPU comparison on the same sample is available with `--gpus 1`, which uses the original CPU optimizer offload. The full training command below still uses one GPU.

The successful two-GPU run processed all 512 sampled clips in 950.84 seconds, with 18.67 and 18.68 GiB peak allocated on the two cards and 21.83 GiB peak reserved on each. The standard Adam variant ran out of memory at its first update. Using the PyTorch fused Adam backend through DeepSpeed's optimizer configuration allowed DeepSpeed to place the weights on CUDA before constructing the optimizer and avoided the temporary allocation that failed. At the measured rate, one full training epoch would take about 26 hours before validation and checkpoint export. The benchmark established throughput for the sample and did not measure dev WER or a full-epoch memory peak.

### Run the short Large-v3 pilot

Pull the latest code and use the same terminal and environment settings as the successful benchmark. The pilot reuses the converted starting weights and trains all model parameters for two epochs on a fixed random sample of 2,000 training clips. It uses both 3090s, one clip per GPU per update, and 200 warmup steps. Validation during training uses 128 dev clips. Final evaluation decodes the full dev split from the second epoch checkpoint and checks that every expected utterance has a prediction. The pilot uses only the train and dev splits.

```bash
git pull --ff-only origin main
bash baseline.sh pilot && bash baseline.sh pilot-evaluate
```

Budget roughly two hours for the training batches at the measured rate, plus validation, checkpoint export, and final decoding. Outputs are under `runs/sagalee-large-v3-pilot/`, and the score is in `dev.wer`. Report this as a pilot dev result. The paper's 10.82% result used the full training split and was scored on test. To give a repeat pilot its own directory, set the same `RUN_ID` for both commands.

The completed pilot scored **201.12% WER** on dev, with 26,090 substitutions, 1,739 deletions, and 28,222 insertions over 27,869 reference words. The pasted decoder log showed repeated `GARAA` on many clips. Inserted repetitions can push WER above 100%. The log establishes the repeated-output pattern, while its training or decoding cause remains unverified. The official test split was held back.

### Measure zero-shot dev WER

```bash
python scripts/zero_shot_dev.py --gpus 2
```

Run this from the repo with `.venv310` active. It uses the original OpenAI `large-v3.pt` and decodes all 2,387 dev clips for comparison against the pilot. It divides the clips across two independent GPU processes. Use `--gpus 1` if only one 3090 is visible. The pinned OpenAI tokenizer has no dedicated Afaan Oromoo language token, so this run uses Whisper's automatic language detection and saves the detected-language counts. It uses beam size 10, temperature 0, and the same case-insensitive word scorer and dev references as the pilot. The OpenAI and WeNet decoders use different prompting and model frontends, so the scores compare the two pipelines as run.

The script prints progress every 25 clips per GPU and prints the path to `dev.wer` after verifying complete coverage. Each attempt writes to its own `runs/sagalee-large-v3-zero-shot-*` directory with the score, hypotheses, and detected languages. It reads the dev split only.

If decoding completed but `dev.wer` is missing, score the saved predictions without a GPU:

```bash
python scripts/zero_shot_dev.py --score-only runs/sagalee-large-v3-zero-shot-rhf62zn6
```

Replace the directory with the one for your run. This checks that the predictions cover the whole dev split. The scoring wrapper lets WeNet classify words containing unnamed Unicode characters as `Other` without changing the hypothesis text or the word edit counts.

The zero-shot run `sagalee-large-v3-zero-shot-rhf62zn6` completed with predictions for all 2,387 dev clips. Both runs used the same 27,869 reference words.

| Run | Dev WER | Substitutions | Deletions | Insertions |
| --- | ---: | ---: | ---: | ---: |
| Original Whisper Large-v3, automatic language detection | 120.04% | 22,577 | 4,671 | 6,207 |
| WeNet full fine-tuning pilot, attention decoding | 201.12% | 26,090 | 1,739 | 28,222 |

The pilot scored 81.08 percentage points higher, with 22,015 more insertions. This compares the complete pipelines, which differ in the audio frontend, training, and decoding. The scores alone cannot identify which difference caused the repetitions. The published 10.82% is a test score, and the official test split remains unused here.

### Diagnose the pilot's repeated output

Use the same `.venv310` environment and SoX library path as the pilot. Run this on one GPU:

```bash
python scripts/diagnose_pilot.py
```

The script reuses the final pilot checkpoint and decodes the same 32 dev clips with attention beam search and CTC greedy search. It reports sample WER, empty predictions, and clips with a word repeated at least five times in a row. The printed `summary.txt` path is under `runs/sagalee-large-v3-pilot/diagnostic-*`. The same directory contains `examples.tsv` with each reference and both predictions. This is a diagnostic sample, so compare the two modes on this sample. Keep the earlier full-dev WER as the pilot's reported score.

The dev diagnostic found repeated words on **31 of 32** attention outputs (237.50% sample WER). CTC was empty on **31 of 32** clips and emitted a `<|vi|>` language token on the remaining clip (100.00% sample WER). The lower CTC WER comes from deleting the transcript instead of generating long repetitions. Both modes failed to recover usable transcriptions from this checkpoint on the sample.

Run the same check on 32 clips sampled from the pilot's saved training list to see whether the failure also appears on clips used for training:

```bash
python scripts/diagnose_pilot.py --split train
```

The output goes under `diagnostic-train-*`. The training-sample score is for troubleshooting and does not measure generalization.

### Compare the pretrained and replaced audio frontends

The next pilot keeps Whisper's pretrained convolutional frontend and its original `conv1d2` subsampling. It reuses the previous pilot's exact 2,000 training clips and 128 validation clips, two epochs, 200-step warmup, CTC initialization, and two-GPU optimizer. Score the full dev split with the same attention decoder settings. This tests the combined choice of frontend architecture and pretrained initialization. The original pilot changed both when it switched to the randomly initialized `conv2d` frontend.

From the repo, with `.venv310` active and the environment settings from Steps 6–7 in place, use:

```bash
bash baseline.sh frontend-pilot && bash baseline.sh frontend-pilot-evaluate
```

Training, checkpoint export, and full-dev decoding can take several hours. The pretrained frontend passes roughly twice as many time frames to the encoder. Its GPU memory peak and throughput still need to be measured. Check `df -h .` before starting and allow roughly 50 GiB for the new run's retained and temporary checkpoints. Results go to `runs/sagalee-large-v3-frontend-pilot/dev.wer`. Both pilots use dev only for scoring and leave the official test split untouched.

### Run the baseline

Run the full 15-epoch baseline once you have a long enough GPU allocation. The launcher saves model weights after each completed epoch. An interrupted run cannot resume with the same optimizer state.

Run `df -h .` after the smoke test to check actual free space. At the observed checkpoint size, the full run's 15 epoch files and initial export will use about 101 GiB. An epoch export briefly needs space for a native DeepSpeed checkpoint alongside the consolidated file. Evaluation adds another model file for the checkpoint average. The smoke test reached about 54 GB of reported system RAM usage on this server. Check memory and disk again during full training and checkpoint export, since audio batches can vary and earlier retries may have left files on disk.

```bash
bash baseline.sh train
```

After training succeeds, score the model on the held-out test set and show its word error rate (WER).

```bash
bash baseline.sh evaluate && cat runs/sagalee-large-v3/test.wer
```

The [baseline README](README.md#run) describes the training and evaluation settings and explains how to give repeat runs a separate name.
