# REINFORCE Pong (Gymnasium + PyTorch)

This project trains a convolutional policy with the REINFORCE algorithm on Atari Pong using Gymnasium (`ALE/Pong-v5`). The repository is structured for reproducible experiments, rich logging, and conference-ready visualisations (TensorBoard, static plots, optional GIFs).

## Project Layout

- `train.py` – main training entry point with YAML-configurable hyperparameters.
- `configs/default.yaml` – baseline hyperparameters and logging cadence.
- `rl_pong/` – reusable components (policy network, agent, environment wrappers, logging utilities, visualisation helpers).
- `scripts/`
  - `run_training.ps1` / `run_training.sh` – convenience launchers.
  - `plot_metrics.py` – generate publication-ready static plots.
  - `render_policy.py` – record evaluation episodes and export GIFs.
- `requirements.txt` – Python dependencies.

TensorBoard event files go to `runs/<run-name>/tensorboard`, CSV metrics and checkpoints to `runs/<run-name>/artifacts`, and optional videos to `runs/<run-name>/videos`.

## Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate  # PowerShell
# source .venv/bin/activate  # Bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Atari ROM licence** - install `autorom[accept-rom-license]` (already in `requirements.txt`) and run `AutoROM --accept-license` once to download the official ROMs.

### Train

PowerShell:

```powershell
python train.py --config configs/default.yaml --run-name demo-run --record-video
# or
.\scripts\run_training.ps1 -Config configs/default.yaml -RunName demo-run -RecordVideo
```

Unix shell:

```bash
./scripts/run_training.sh configs/default.yaml --run-name demo-run --record-video
```

Key command-line overrides:

- `--total-episodes` – limit the number of training episodes.
- `--device cpu` – force CPU even if CUDA is available.
- `--record-video` – capture every 25th episode as MP4 (stored under `runs/<run>/videos`).

### Monitor Training

- Launch TensorBoard: `tensorboard --logdir runs`
- Raw per-episode metrics are also streamed to `runs/<run>/artifacts/metrics.csv`.

### Static Plots

```bash
python scripts/plot_metrics.py ^
  --metrics runs/demo-run/artifacts/metrics.csv ^
  --output runs/demo-run/artifacts/metrics.png
```

The plot contains reward curves, losses, and policy entropy; ideal for slides or reports.

### Record & Export GIFs

After training, render the policy and export a GIF:

```bash
python scripts/render_policy.py ^
  --checkpoint runs/demo-run/artifacts/best_policy.pt ^
  --video-dir runs/demo-run/eval_videos ^
  --episodes 3 ^
  --gif-output runs/demo-run/eval_videos/pong.gif
```

The script records deterministic rollouts (greedy w.r.t logits) and, if `--gif-output` is provided, converts the newest MP4 to an animated GIF. Adjust `--gif-stride` to subsample frames for smaller files.

## Configuration

`configs/default.yaml` exposes the common knobs:

- `total_episodes`, `gamma`, `learning_rate`, `entropy_coef`, `gradient_clip`
- logging cadence (`save_every`, `eval_interval`)
- preprocessing limits (`max_episode_steps`)

Copy or modify this file to create new experiment configurations, then pass `--config` to `train.py`.

## Implementation Notes

- **Environment preprocessing** – `rl_pong.envs.PongPreprocess` crops, grayscales, and resizes frames to `(1, 84, 84)` for a lightweight convolutional policy.
- **Policy architecture** – three convolutional layers with orthogonal weight initialisation feeding a 256-unit MLP head.
- **REINFORCE** – vanilla Monte Carlo policy gradient with discounted returns, optional return normalisation, entropy regularisation, and gradient clipping.
- **Logging** – TensorBoard scalars plus a CSV logger for robust post-processing. Best checkpoints and periodic snapshots live in `runs/<run>/artifacts/`.
- **Visuals** – `rl_pong.visualize.plot_training_curves` produces clean static graphics; `video_to_gif` converts MP4 recordings into GIFs (requires `imageio[pyav]` with PyAV backend).

## Tips for Conference-Quality Results

- Increase `total_episodes` (1,500–2,500) for smoother convergence.
- Reduce `log_smoothing` in the config if you prefer more granular charts.
- When creating GIFs, try `--gif-stride 3` and `--gif-fps 20` to balance fidelity and size.
- Use consistent seeds to reproduce highlight runs; `train.py` copies the active config into the run directory for provenance.

## Troubleshooting

- **PyTorch installation** – install the wheel matching your CUDA toolkit from [pytorch.org](https://pytorch.org/get-started/locally/) if the default CPU wheel is insufficient.
- **Video conversion** – if GIF export fails, ensure `pip install imageio[pyav]` completed successfully; on some platforms you may additionally need `pip install av`.
- **ROM download** – if `ALE/Pong-v5` fails to load, clear `~/.cache/gym` and reinstall `ale-py`.

Enjoy exploring policy gradients on Pong! Let me know if you'd like adaptations for other Atari titles or baselines (Advantage Actor-Critic, PPO, etc.).
