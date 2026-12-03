#!/bin/bash

N_CARS=64
N_STEPS=1600
N_EPOCHS=100
LR=3e-4
DEVICE="cpu"
MODE="race"   # "race" for multi-car racing, "solo" for solo driving
GROUP_SIZE=8

# Stage 1: Base training on procedural tracks
#TRACKS=("square" "triangle" "square_narrow")
#LOAD=""
#SAVE="checkpoints/base.pth"

# Stage 2: Fine-tune on real tracks (uncomment when ready)
TRACKS=("redbull_ring" "us_track")
LOAD="checkpoints/real_tracks_race_best.pth"
SAVE="checkpoints/real_tracks_race.pth"

python3 -m train.train \
    --n_cars "$N_CARS" \
    --n_steps "$N_STEPS" \
    --n_epochs "$N_EPOCHS" \
    --lr "$LR" \
    --device "$DEVICE" \
    --mode "$MODE" \
    --group_size "$GROUP_SIZE" \
    --tracks "${TRACKS[@]}" \
    --load "$LOAD" \
    --save "$SAVE"