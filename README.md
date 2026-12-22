<h1 align="center">DTD-Amodal: Structure-and-Detail Dual-Teacher Distillation for Fast and High-Quality Amodal Completion</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.34863"><img src="https://img.shields.io/badge/arXiv-2612.34863-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/cloudyfall/DTD-Amodal"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-DTD--Amodal-yellow" alt="Hugging Face Models"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10-blue" alt="Python">
</p>

<img width="2301" height="909" alt="teaser" src="https://github.com/user-attachments/assets/55f04430-2c51-4b85-bf5e-91c1c37ed60c" />

Given a single image and a point click on an occluded object, DTD-Amodal
completes the object's full extent and appearance, producing an RGBA amodal
object on a transparent background.

## 🔥 News

- **[2026/12]** 🎉 Our paper has been accepted by **AAAI 2027**!
- **[2026/12]** 📄 Paper is available on [arXiv](https://arxiv.org/abs/2612.34863).
- **[2026/12]** 🎉 Inference code and pretrained weights are released on
  [GitHub](https://github.com/YiFall/DTD-Amodal) and
  [Hugging Face](https://huggingface.co/cloudyfall/DTD-Amodal).
- **[2026/12]** 🥰 Check out our Gradio demo by simply running
  `bash scripts/app_student.sh` or `bash scripts/app_teacher.sh`.

## ⭐ Key Highlights

- **Structure-and-Detail Dual-Teacher Distillation (DTD).** We distill the
  amodal completion capability from a structure teacher and a detail teacher
  into a compact adapter on top of FLUX.1-Fill, balancing object structure and
  fine visual detail.
- **Fast few-step inference.** The distilled student runs in **4 steps** with
  an SDE sampler instead of tens of ODE steps, while the multi-step teacher
  remains available for maximum quality.
- **Interactive and text-controllable.** Positive and negative point clicks
  with [ZIM](https://github.com/naver-ai/ZIM) segment the occluded object
  interactively, and an optional caption (with text CFG in ODE mode) controls
  the completed appearance.
- **Ready-to-use RGBA output.** The model predicts both the completed image
  and a binary amodal mask via a dedicated RGBA mask decoder, with an optional
  coarse-to-fine second pass for sharper results.

## 📋 Table of Contents

- [Installation](#installation)
- [Model weights](#model-weights)
- [Usage](#usage)
- [Demo instructions](#demo-instructions)
- [Project structure](#project-structure)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Installation

```bash
conda create -n dtd-amodal python=3.10
conda activate dtd-amodal

# install a PyTorch build matching your CUDA version first
pip install torch torchvision

pip install -r requirements.txt
```

## Model weights

### DTD-Amodal checkpoints

Our released weights are available on Hugging Face:
[cloudyfall/DTD-Amodal](https://huggingface.co/cloudyfall/DTD-Amodal).

```bash
pip install -U huggingface_hub
huggingface-cli download cloudyfall/DTD-Amodal --local-dir ckpts
```

This gives:

| File | Description |
| --- | --- |
| `ckpts/ldm_ckpt/student_model_lora.safetensors` | Distilled student, few-step SDE sampler |
| `ckpts/ldm_ckpt/teacher_model_lora.safetensors` | Teacher, multi-step ODE sampler |
| `ckpts/vae_ckpt/epoch=0-step=100000.ckpt` | RGBA mask decoder |

### Base models

- **FLUX.1-Fill-dev** from [black-forest-labs](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev):
  ```bash
  huggingface-cli download black-forest-labs/FLUX.1-Fill-dev --local-dir FLUX.1-Fill-dev
  ```
- **ZIM** ViT-L ONNX weights (`encoder.onnx` and `decoder.onnx`) from the
  [official ZIM repository](https://github.com/naver-ai/ZIM). We thank the ZIM
  team for this excellent work.

## Usage

### Gradio demo

Download the checkpoints as above, update the paths at the top of the scripts
(or in [`configs/inference.yaml`](configs/inference.yaml)), then run:

```bash
# 4-step distilled student
bash scripts/app_student.sh

# multi-step teacher
bash scripts/app_teacher.sh
```

Or pass the paths directly:

```bash
# Student: few-step SDE sampling
python app.py \
    --config configs/inference.yaml \
    --sampler sde \
    --base_model /path/to/FLUX.1-Fill-dev \
    --ldm_ckpt ckpts/ldm_ckpt/student_model_lora.safetensors \
    --vae_ckpt ckpts/vae_ckpt/epoch=0-step=100000.ckpt \
    --zim_ckpt /path/to/zim_vit_l_2092 \
    --port 7860

# Teacher: multi-step ODE sampling
python app.py \
    --config configs/inference.yaml \
    --sampler ode \
    --base_model /path/to/FLUX.1-Fill-dev \
    --ldm_ckpt ckpts/ldm_ckpt/teacher_model_lora.safetensors \
    --vae_ckpt ckpts/vae_ckpt/epoch=0-step=100000.ckpt \
    --zim_ckpt /path/to/zim_vit_l_2092 \
    --port 7860
```

### Demo instructions

1. Upload an image.
2. Click a **Positive** point on the occluded object (add **Negative** clicks to refine).
3. Optionally type a caption describing the object.
4. Click **Deocclude**. The result is an RGBA amodal object; enable
   `coarse_to_fine` for a second refinement pass.

For `--sampler sde` the step count is fixed to the distilled schedule. For
`--sampler ode` you can trade speed for quality with `num_inference_steps` and
use text CFG (`cfg_text`).

## Project structure

```
app.py                  Gradio demo
utils.py                cropping / geometry helpers
configs/inference.yaml  model paths and sampler defaults
scripts/                launch scripts for student and teacher models
zim/                    ZIM interactive segmentation
```

## Acknowledgements

This code builds on [FLUX.1-Fill](https://github.com/black-forest-labs/flux),
[diffusers](https://github.com/huggingface/diffusers),
[ZIM](https://github.com/naver-ai/ZIM) and
[SynergyAmodal](https://github.com/imlixinyang/SynergyAmodal).

## Citation

```bibtex
@inproceedings{yi2027dtdaamodal,
  title={DTD-Amodal: Structure-and-Detail Dual-Teacher Distillation for Fast and High-Quality Amodal Completion},
  author={Chengjie Yi and Xinyang Li and Zhangyu Lai and Shengchuan Zhang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  eprint={2612.34863},
  archivePrefix={arXiv}
}
```

## License

The code in this repository is adapted from
[SynergyAmodal](https://github.com/imlixinyang/SynergyAmodal) and is released
under the CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0
International) license, for academic research use only.

The released model weights (`student_model_lora.safetensors`,
`teacher_model_lora.safetensors` and the mask decoder checkpoint) are
fine-tuned from FLUX.1-Fill-dev and are therefore derivatives of the FLUX.1
[dev] Model. They are distributed under the
[FLUX.1 [dev] Non-Commercial License v1.1.1](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/blob/main/LICENSE.md)
and may only be used for non-commercial purposes. By downloading or using the
weights, you agree to the terms of that license.

The code under `zim/` is from the [ZIM repository](https://github.com/naver-ai/ZIM)
and remains subject to its original license.
