# CLIP-LoRA on DeepWeeds (isolated experiment)

Few-shot Low-Rank Adaptation of an OpenCLIP encoder on DeepWeeds, following
Zanella & Ben Ayed, *Low-Rank Few-Shot Adaptation of Vision-Language Models*
(CVPRW 2024). This folder is fully self-contained: it imports the project's
DeepWeeds adapter **read-only** and writes only inside `outputs/`.

## What it does
Injects rank-2 LoRA into the q/k/v attention projections of both CLIP towers,
trains only those factors on K labeled images per class, and evaluates top-1/5
accuracy on a disjoint, balanced test split — sweeping shots and seeds. A
`0-shot` row (no injection, no training) gives the frozen baseline for
comparison.

## How to run
1. Edit `config.yaml` -> `dataset.deepweeds_dir` to your DeepWeeds path.
2. From the **project root**:
   ```
   # CLIP-LoRA few-shot sweep (main experiment)
   python experiments/clip_lora/run.py

   # Linear-probe baseline on the OpenCLIP encoder from config.yaml
   python experiments/clip_lora/linear_probe.py

   # Linear-probe baseline on any backbone in config/backbones.yaml
   python experiments/clip_lora/linear_probe_backbone.py --backbone siglip
   ```
   First run downloads the OpenCLIP `ViT-B-16 / openai` weights to your normal
   open_clip cache (not duplicated here). Set `device: cuda` in config if you
   have GPU memory; otherwise `cpu`.

## Files
- `config.yaml`  — every hyperparameter (lr, rank, shots, paths, batch, iters, linear-probe)
- `lora.py`      — LoRA modules + inject/freeze/save (run `python lora.py` for self-tests)
- `data.py`      — balanced support/test splits (imports `src.datasets.deepweeds`, read-only)
- `train.py`     — few-shot LoRA training loop
- `evaluate.py`  — top-1/5 accuracy on the test split
- `run.py`       — LoRA orchestrator (shots x seeds sweep) — entry point
- `linear_probe.py`          — linear-probe baseline on the OpenCLIP encoder — entry point
- `linear_probe_backbone.py` — linear-probe baseline on any backbone (imports `src.backbone`, read-only) — entry point
- `_shared.py`   — shared helpers (config/device loading, linear-probe fit/accuracy)
- `outputs/`     — checkpoints, logs, results.json (gitignored)

## What is stored, and where
- **Base CLIP weights:** not stored here — loaded from your existing open_clip
  cache (shared with the rest of the project).
- **LoRA factors:** `outputs/checkpoints/lora_<shots>shot_seed<seed>.pt` (tiny).
- **Metrics:** `outputs/results.json` (acc@1/5 per shot/seed, incl. 0-shot baseline).
- **Run log:** `outputs/logs/run_<timestamp>.json` (config + results snapshot).

## How To Completely Remove This Experiment
1. Delete the folder:
   - PowerShell: `Remove-Item -Recurse -Force experiments\clip_lora`
2. Remove the one ignore line if you added it to the repo's root `.gitignore`:
   `experiments/clip_lora/outputs/`
3. No dependencies were installed (LoRA is hand-written; uses torch + open_clip
   you already have), so there is nothing to uninstall.

After these steps the project is byte-identical to before — no existing file
was modified, so no imports break and no pipeline changes.
