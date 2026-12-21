"""Inference-only FLUX Fill amodal inpainting model with a DTD LoRA adapter.

The transformer is the FLUX.1-Fill base model. The task-specific weights are a
LoRA adapter plus the padded 448-channel `x_embedder`, stored as a raw
safetensors file (the same format written during training). Two samplers are
supported:

- ``sde``: the DTD (Structure-and-Detail Dual-Teacher Distillation) few-step
  student (default 4 steps).
- ``ode``: the multi-step flow-matching teacher.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler, FluxFillPipeline
from diffusers.pipelines.flux.pipeline_flux_fill import calculate_shift
from peft import LoraConfig
from safetensors.torch import load_file
from tqdm import tqdm

from utils import get_schedule

LORA_TARGET_MODULES = [
    "linear_1", "linear_2", "context_embedder",
    "norm1.linear", "norm1_context.linear",
    "to_q", "to_k", "to_v", "to_out.0",
    "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
    "ff.net.0.proj", "ff_context.net.0.proj", "ff.net.2", "ff_context.net.2",
    "norm.linear", "norm_out.linear", "proj_mlp", "proj_out",
]


class InpaintingModel:
    def __init__(self, base_model, adapter_ckpt, device="cuda",
                 dtype=torch.bfloat16, lora_rank=64, guidance_scale=30.0,
                 num_denoising_step=4):
        self.device = torch.device(device)
        self.guidance_scale = guidance_scale
        self.num_denoising_step = num_denoising_step

        pipe = FluxFillPipeline.from_pretrained(base_model, torch_dtype=dtype)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
        self.tokenizer = pipe.tokenizer
        self.tokenizer_2 = pipe.tokenizer_2
        self.text_encoder = pipe.text_encoder.requires_grad_(False).eval()
        self.text_encoder_2 = pipe.text_encoder_2.requires_grad_(False).eval()
        self.vae = pipe.vae.requires_grad_(False).eval()
        self.transformer = pipe.transformer
        del pipe

        self._pad_x_embedder()
        self.transformer.add_adapter(LoraConfig(
            r=lora_rank, lora_alpha=lora_rank, target_modules=LORA_TARGET_MODULES,
        ))
        state = load_file(adapter_ckpt, device="cpu")
        missing, unexpected = self.transformer.load_state_dict(state, strict=False)
        if "x_embedder.weight" in unexpected or self.transformer.x_embedder.weight.shape[1] != 448:
            raise RuntimeError(
                f"Failed to load the x_embedder from {adapter_ckpt}; "
                "make sure this is a DTD LoRA + x_embedder safetensors checkpoint."
            )
        # Frozen base keys are intentionally absent from these partial checkpoints.
        if len(missing) and not any("lora_" in k for k in state):
            raise RuntimeError(f"{adapter_ckpt} does not contain LoRA weights.")

        for module in (self.text_encoder, self.text_encoder_2, self.vae, self.transformer):
            module.to(self.device)
        self.transformer.eval().requires_grad_(False)
        self.vae.enable_slicing()

    @torch.no_grad()
    def _pad_x_embedder(self):
        # FLUX Fill uses 384 condition channels; the amodal task concatenates 64
        # additional mask channels, so the adapter was trained with a 448-channel
        # input projection.
        weight = self.transformer.x_embedder.weight
        weight = F.pad(weight, (0, 64), value=0)
        self.transformer.x_embedder.weight = nn.Parameter(weight)
        self.transformer.x_embedder.in_features = 448
        self.transformer.register_to_config(in_channels=448)

    def encode_text(self, text, max_sequence_length=512):
        input_ids = self.tokenizer(
            text, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        pooled_prompt_embeds = self.text_encoder(
            input_ids.input_ids.to(self.device)).pooler_output

        input_ids = self.tokenizer_2(
            text, padding="max_length", max_length=max_sequence_length,
            truncation=True, return_tensors="pt",
        )
        prompt_embeds = self.text_encoder_2(input_ids.input_ids.to(self.device))[0]

        dtype = self.text_encoder.dtype
        text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=self.device, dtype=dtype)
        return prompt_embeds, pooled_prompt_embeds, text_ids

    def encode_image(self, image):
        latent = self.vae.encode(image).latent_dist.sample()
        return (latent - self.vae.config.shift_factor) * self.vae.config.scaling_factor

    def decode_image(self, latent):
        return self.vae.decode(
            latent / self.vae.config.scaling_factor + self.vae.config.shift_factor).sample

    @staticmethod
    def prepare_latent_image_ids(height, width, device, dtype):
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
        latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]
        h, w, c = latent_image_ids.shape
        return latent_image_ids.reshape(h * w, c).to(device=device, dtype=dtype)

    @staticmethod
    def pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        return latents.reshape(batch_size, (height // 2) * (width // 2),
                               num_channels_latents * 4)

    @staticmethod
    def unpack_latents(latents, height, width):
        batch_size, num_patches, channels = latents.shape
        height = 2 * (int(height) // 16)
        width = 2 * (int(width) // 16)
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(batch_size, channels // (2 * 2), height, width)

    @torch.no_grad()
    @torch.amp.autocast("cuda", dtype=torch.bfloat16)
    def inference(self, batch, postprocess_latent=None, sampler="ode", **kwargs):
        """Run one completion pass.

        Args:
            batch: dict with ``image`` (B,3,H,W in [0,1]), ``modal_mask``
                (B,1,H,W, 1 = visible) and ``caption`` (list[str]).
            postprocess_latent: optional callable receiving the predicted
                latent; used to decode the RGBA mask with the mask decoder.
            sampler: ``"ode"`` (teacher) or ``"sde"`` (distilled student).
        """
        image = batch["image"]
        modal_mask = batch["modal_mask"]
        modal_image = image * modal_mask

        B, _, H, W = image.shape
        height = 2 * (int(H) // (8 * 2))
        width = 2 * (int(W) // (8 * 2))

        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_text(batch["caption"])
        latent_image_ids = self.prepare_latent_image_ids(
            height // 2, width // 2, self.device, prompt_embeds.dtype)

        all_images = torch.cat([image, modal_image], dim=0) * 2 - 1
        all_latents = self.encode_image(all_images)
        all_latents = self.pack_latents(all_latents, 2 * B, 16, height, width)
        image_latent, modal_image_latent = all_latents.split([B, B], dim=0)

        mask = 1 - modal_mask
        mask = mask[:, 0, :, :]
        mask = mask.view(B, height, 8, width, 8)
        mask = mask.permute(0, 2, 4, 1, 3)
        mask = mask.reshape(B, 8 * 8, height, width)
        mask = self.pack_latents(mask, B, 8 * 8, height, width)
        mask = mask.to(device=self.device, dtype=image_latent.dtype)

        image_condition = torch.cat([modal_image_latent, mask, image_latent], dim=2)
        noise = torch.randn_like(image_condition[:, :, :64])

        sample = {"ode": self.inference_ode, "sde": self.inference_sde}[sampler]
        image_output_latents = sample(
            noise, image_condition, prompt_embeds, pooled_prompt_embeds,
            text_ids, latent_image_ids, H, W, **kwargs)

        image_output_latents = self.unpack_latents(image_output_latents, H, W)
        image_output = (self.decode_image(image_output_latents) * 0.5 + 0.5).clamp(0, 1)

        other_outputs = (postprocess_latent(image_output_latents, batch)
                         if postprocess_latent is not None else [])
        return image_output, *other_outputs

    @torch.no_grad()
    def inference_sde(self, noise, image_condition, prompt_embeds, pooled_prompt_embeds,
                      text_ids, latent_image_ids, H, W, guidance_scale=None,
                      num_inference_steps=None, cfg_text=1):
        """DTD distilled student: re-noise each transition and return the final x0."""
        trained_steps = int(self.num_denoising_step)
        if num_inference_steps is not None and int(num_inference_steps) != trained_steps:
            raise ValueError(f"This DTD student was configured for {trained_steps} steps.")
        if cfg_text != 1:
            raise ValueError("DTD student inference requires cfg_text=1.")
        if guidance_scale is None:
            guidance_scale = self.guidance_scale

        sigmas = get_schedule(trained_steps, (H // 16) * (W // 16), shift=True)
        noisy = noise.float()
        guidance = torch.full((noise.shape[0],), float(guidance_scale),
                              device=noise.device, dtype=torch.float32)
        for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
            velocity = self.transformer(
                hidden_states=torch.cat((noisy, image_condition), dim=-1),
                timestep=torch.full_like(guidance, sigma), guidance=guidance,
                pooled_projections=pooled_prompt_embeds, encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids, img_ids=latent_image_ids, return_dict=False,
            )[0].float()
            clean = noisy - sigma * velocity
            if next_sigma > 0:
                noisy = (1 - next_sigma) * clean + next_sigma * torch.randn_like(clean)
        return clean

    @torch.no_grad()
    def inference_ode(self, noise, image_condition, prompt_embeds, pooled_prompt_embeds,
                      text_ids, latent_image_ids, H, W, guidance_scale=None,
                      num_inference_steps=50, cfg_text=1):
        """Flow-matching Euler ODE sampling with optional text CFG."""
        if guidance_scale is None:
            guidance_scale = self.guidance_scale
        batch_size = noise.shape[0]
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        config = self.scheduler.config
        mu = calculate_shift(
            (H // 16) * (W // 16),
            config.get("base_image_seq_len", 256), config.get("max_image_seq_len", 4096),
            config.get("base_shift", 0.5), config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas, device=noise.device, mu=mu)
        timesteps = self.scheduler.timesteps
        noisy = noise

        use_cfg = cfg_text != 1
        if use_cfg:
            uncond_prompt, uncond_pooled, _ = self.encode_text([""] * batch_size)
            prompt_embeds = torch.cat((prompt_embeds, uncond_prompt))
            pooled_prompt_embeds = torch.cat((pooled_prompt_embeds, uncond_pooled))
            image_condition = torch.cat((image_condition, image_condition))

        guidance = torch.full((batch_size * (2 if use_cfg else 1),), float(guidance_scale),
                              device=noise.device, dtype=torch.float32)

        for t in tqdm(timesteps, desc="Denoising"):
            model_input = torch.cat((noisy, noisy)) if use_cfg else noisy
            velocity = self.transformer(
                hidden_states=torch.cat((model_input, image_condition), dim=-1),
                timestep=t.expand(model_input.shape[0]).to(noisy.dtype) / 1000,
                guidance=guidance,
                pooled_projections=pooled_prompt_embeds, encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids, img_ids=latent_image_ids, return_dict=False,
            )[0]
            if use_cfg:
                cond, uncond = velocity.chunk(2)
                velocity = uncond + cfg_text * (cond - uncond)
            noisy = self.scheduler.step(velocity, t, noisy, return_dict=False)[0]
        return noisy
