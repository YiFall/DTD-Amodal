"""Single-channel RGBA mask decoder built on the FLUX VAE decoder.

Training replaced the VAE decoder's output convolution with a one-channel head
and fine-tuned the decoder. The checkpoint also contains the (unused) encoder
weights, which are dropped here to save memory.
"""

import torch
import torch.nn as nn
from diffusers import AutoencoderKL


class MaskDecoder:
    def __init__(self, base_model, ckpt_path, device="cuda", dtype=torch.bfloat16):
        self.device = torch.device(device)

        vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=dtype)
        vae.decoder.conv_out = nn.Conv2d(
            vae.decoder.conv_out.weight.shape[1], 1, kernel_size=3, stride=1, padding=1)

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        state = {name[len("vae."):]: value for name, value in state.items()
                 if name.startswith("vae.")}
        if not state:
            raise RuntimeError(f"No VAE weights found in {ckpt_path}.")

        missing, _ = vae.load_state_dict(state, strict=False)
        missing_decoder = [name for name in missing if name.startswith("decoder.")]
        if missing_decoder:
            raise RuntimeError(
                f"Mask decoder checkpoint is incomplete; missing {missing_decoder[:5]}.")

        del vae.encoder
        self.vae = vae.to(self.device).eval().requires_grad_(False)
        self.scaling_factor = vae.config.scaling_factor
        self.shift_factor = vae.config.shift_factor

    @torch.no_grad()
    def decode(self, latent):
        """Decode image latents into a binary amodal mask (1 = foreground)."""
        return self.vae.decode(
            latent / self.scaling_factor + self.shift_factor).sample.sigmoid().round()
