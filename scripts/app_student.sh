#!/usr/bin/env bash
cd "$(dirname "$0")/.."

# Distilled student model, few-step SDE sampler.
CUDA_VISIBLE_DEVICES=7 python -u app.py \
    --config configs/inference.yaml \
    --device cuda:0 \
    --sampler sde \
    --port 7864 \
    --base_model /data3/ycj/ckpt/black-forest-labs/FLUX.1-Fill-dev \
    --ldm_ckpt /data3/ycj/ckpt/DTD-Amodal/ldm_ckpt/student_model_lora.safetensors \
    --vae_ckpt /data3/ycj/ckpt/DTD-Amodal/vae_ckpt/epoch=0-step=100000.ckpt \
    --zim_ckpt /data3/ycj/ckpt/zim_ckpts/zim_vit_l_2092
