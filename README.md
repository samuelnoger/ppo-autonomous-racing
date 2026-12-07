# ppo-autonomous-racing

A PyTorch reinforcement learning project where an Actor-Critic agent learns to drive and race around 2D tracks using vectorized kinematics, ray-cast perception, and Proximal Policy Optimization (PPO).

## Features

- **Vectorized 2D Physics:** Batched PyTorch car dynamics (`CarState`) featuring Ackermann steering, quadratic aerodynamic drag, speed-dependent grip/drift hysteresis, and distance-field wall collisions.
- **Multi-Car Pack Racing:** Supports both solo time-trial (`--mode solo`) and multi-car racing (`--mode race`) with 2-circle hull car-to-car collisions, decaying slipstream drafting (reduced aero drag behind lead cars), and slight per-car acceleration variation.
- **Dynamic F1 Grid Spawning:** Automatically searches the track distance field to place staggered 2-column starting grids of arbitrary size in either driving direction without wall clipping.
- **PPO Multi-Track Training:** Mixes rollouts from multiple tracks into every PPO update (with GAE and `CosineAnnealingLR`) so the policy generalizes across wide sweepers, tight hairpins, and real-world layouts without forgetting.
- **Ray-Cast Perception:** 1D CNN encoder over distance rays combined with speed, upcoming track curvature/lookahead, and nearby-car features.
- **Real-Time Viewer:** Tkinter simulation (`simulation.py`) that loads `config.json` and trained checkpoints for solo or multi-car race evaluation, highlighting the race leader (gold) and cars in the slipstream (orange).
- **Built-in & Custom Tracks:** Supports built-in layouts (`simple`, `square`, `triangle`, `square_narrow`, `us_track`, `redbull_ring`) as well as custom GeoJSON tracks.

## Installation

Requires Python 3.11+ and Tkinter.

```bash
pip install torch numpy matplotlib opencv-python geopandas tqdm

```

## Quick Start

### 1. Train a model

Train across multiple tracks simultaneously (CPU is recommended, as vectorized rollouts avoid GPU/MPS sync overhead):

```bash
python -m train.train \
  --mode race \
  --tracks redbull_ring us_track \
  --n_epochs 150 \
  --n_steps 1000 \
  --n_cars 64 \
  --group_size 8 \
  --device cpu \
  --save checkpoints/race.pth

```

Training automatically saves `config.json`, periodic checkpoints (`checkpoints/race.pth`), the best all-around model (`checkpoints/race_best.pth`), and a reward curve (`reward_plot.png`).

To resume or fine-tune from an existing checkpoint:

```bash
python -m train.train \
  --mode race \
  --load checkpoints/race_best.pth \
  --tracks redbull_ring us_track \
  --n_epochs 100 \
  --lr 1e-4

```

### 2. Run the simulation

```bash
python simulation.py

```

Pass `--track <name>` or `--load <checkpoint>` (or edit `manual_n_cars` in `simulation.py`) to test different layouts, models, and grid sizes. Press **Space** to pause/resume and **R** to restart on a new valid grid section.

## Architecture

`CarNet` (`model/actor_critic.py`) is an Actor-Critic network:

* **Ray encoder:** 2-layer 1D CNN over normalized wall-distance rays.
* **State encoder:** MLP over normalized speed, upcoming track curvatures, lookahead distances, and relative neighbor observations.
* **Heads:** Shared MLP trunk feeding a continuous Gaussian policy (`steering`, `accel` in `[-1, 1]` with learnable `log_std`) and a scalar value head `V(s)`.

Car physics and simulation state are implemented by `CarState` in `model/car_state.py`. PPO rollout collection and policy updates are handled by `PPOTrainer` in `train/ppo_trainer.py`.

## Development Methodology

Core PyTorch boilerplate and network scaffolding were developed with the assistance of AI coding tools. My primary contributions focus on the conceptual design, 2D physics and aerodynamic/drift modeling, reward/PPO tuning, and end-to-end training and evaluation workflows.