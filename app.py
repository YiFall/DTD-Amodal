"""Gradio demo: click a point on an occluded object and complete it amodally.

Example:
    python app.py --config configs/inference.yaml --sampler sde --port 7860
"""

import argparse
import os

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

from models import InpaintingModel, MaskDecoder
from utils import crop_and_resize, move_to, put_back

dilate_opt = lambda x, kernel_size=5: F.max_pool2d(
    x[None], kernel_size=kernel_size, stride=1, padding=kernel_size // 2)[0]


class DataAppInference:
    def __init__(self, configs):
        self.configs = configs
        self.sampler = configs["sampler"]
        self.app = gr.Blocks(title="DTD Amodal")
        with self.app:
            self.init_app()

    def launch(self, **kwargs):
        self.init_models()
        self.app.launch(**kwargs)

    def init_models(self):
        from zim import ZimPredictor, zim_model_registry

        backbone = "vit_l"
        self.zim = ZimPredictor(
            zim_model_registry[backbone](checkpoint=self.configs["zim_ckpt"])
            .to(self.configs["device"]).eval())

        self.system = InpaintingModel(
            base_model=self.configs["base_model"],
            adapter_ckpt=self.configs["ldm_ckpt"],
            device=self.configs["device"],
            lora_rank=self.configs.get("lora_rank", 64),
            guidance_scale=self.configs.get("guidance_scale", 30.0),
            num_denoising_step=self.configs.get("num_denoising_step", 4),
        )
        self.mask_decoder = MaskDecoder(
            base_model=self.configs["base_model"],
            ckpt_path=self.configs["vae_ckpt"],
            device=self.configs["device"],
        )

    def init_app(self):
        self.inference_steps = (int(self.configs.get("num_denoising_step", 4))
                                if self.sampler == "sde" else 25)
        is_ode = self.sampler == "ode"

        data = gr.State(dict(prompt={"input_point": [], "input_label": []}))

        with gr.Row():
            with gr.Column(scale=1.0):
                with gr.Row():
                    image_input = gr.Image(type="pil", interactive=True, label="Image")
                    image_output = gr.Image(type="pil", interactive=False, label="Modal mask")
                    amodal_output = gr.Image(type="pil", interactive=False, label="Amodal result")

                with gr.Row():
                    with gr.Column(scale=1):
                        pass
                    with gr.Column(scale=1):
                        point_prompt = gr.Radio(
                            choices=["Positive", "Negative"], value="Positive",
                            label="Point prompt", interactive=True)
                        clear_click_button = gr.Button(value="Clear clicks", interactive=True)
                    with gr.Column(scale=1):
                        caption = gr.Textbox(label="Caption", interactive=True)
                        erode_kernel_size_value = gr.Slider(
                            1, 5, value=1, step=1, interactive=True, label="erode_kernel_size")
                        coarse_to_fine = gr.Radio(
                            choices=["True", "False"], value="False",
                            label="coarse_to_fine", interactive=True)
                        cfg_text_value = gr.Slider(
                            0, 10, value=1, interactive=is_ode, label="cfg_text")
                        num_inference_steps = gr.Slider(
                            1, max(50, self.inference_steps), value=self.inference_steps,
                            step=1, interactive=is_ode, label="num_inference_steps")
                        deocclude_button = gr.Button(value="Deocclude", interactive=True)

        clear_click_button.click(
            self.clear_click_button_click, inputs=[data],
            outputs=[image_output, point_prompt, data])
        image_output.select(
            self.image_output_select, inputs=[point_prompt, data],
            outputs=[image_output, data])
        image_input.upload(
            self.image_input_upload, inputs=[image_input, data],
            outputs=[image_output, point_prompt, data])
        deocclude_button.click(
            self.deocclude_button_click,
            inputs=[data, caption, coarse_to_fine, erode_kernel_size_value,
                    cfg_text_value, num_inference_steps],
            outputs=[amodal_output])

    def clear_click_button_click(self, data):
        data["prompt"] = {"input_point": [], "input_label": []}
        return data.get("image_input_np"), "Positive", data

    def image_input_upload(self, image_input, data):
        data["prompt"] = {"input_point": [], "input_label": []}
        data.pop("mask", None)
        res = 1024
        width, height = image_input.size
        ratio = 1.0 * res / max(width, height)
        image_input = image_input.resize(
            (int(width * ratio + 0.5), int(height * ratio + 0.5)), Image.Resampling.BILINEAR)

        data["image_input"] = image_input
        data["image_input_np"] = np.array(image_input)
        self.zim.set_image(data["image_input_np"])
        return image_input, gr.update(value="Positive"), data

    def image_output_select(self, point_prompt, data, evt: gr.SelectData):
        data["prompt"]["input_point"] += [evt.index]
        data["prompt"]["input_label"] += [1 if point_prompt == "Positive" else 0]

        mask, _, _ = self.zim.predict(
            point_coords=np.array(data["prompt"]["input_point"]),
            point_labels=np.array(data["prompt"]["input_label"]),
            multimask_output=False)
        mask = (mask > 0.5).astype(float)[0][:, :, None]
        data["mask"] = mask

        image_output_np = data["image_input_np"] * mask + 0.2 * data["image_input_np"] * (1 - mask)
        image_output = Image.fromarray(image_output_np.astype(np.uint8), "RGB")
        return image_output, data

    @torch.no_grad()
    def deocclude_button_click(self, data, caption, coarse_to_fine, erode_kernel_size_value,
                               cfg_text, num_inference_steps):
        if "mask" not in data:
            gr.Warning("Click a point on the object first.")
            return None

        def postprocess_latent(latent, *args):
            return self.mask_decoder.decode(latent),

        def run_pass(image, modal_mask, text):
            image_size = 1024
            modal_mask = modal_mask.reshape(modal_mask.shape[-2:])
            H, W = image.shape[1:]
            resize_scale = image_size / max(H, W)
            all_channels = torch.cat([image, modal_mask[None]], dim=0)
            all_channels = F.interpolate(
                all_channels[None], size=(int(H * resize_scale), int(W * resize_scale)),
                mode="bilinear", align_corners=False)[0]
            all_channels = F.pad(
                all_channels, (0, image_size - all_channels.shape[-1],
                               0, image_size - all_channels.shape[-2]), value=0)
            image, modal_mask = all_channels.split([3, 1], dim=0)
            modal_mask = (modal_mask > 0.5).float()

            fbatch = move_to(
                {"image": image[None], "modal_mask": modal_mask[None], "caption": [text]},
                self.configs["device"])
            amodal_image, amodal_mask = self.system.inference(
                fbatch, postprocess_latent=postprocess_latent, sampler=self.sampler,
                cfg_text=cfg_text, num_inference_steps=int(num_inference_steps),
                guidance_scale=self.configs.get("guidance_scale", 30.0))
            amodal_mask = torch.clamp(amodal_mask + fbatch["modal_mask"], 0, 1)

            amodal_rgba = torch.cat([amodal_image, amodal_mask], dim=1)[0].cpu()
            amodal_rgba = amodal_rgba[:, :int(H * resize_scale), :int(W * resize_scale)]
            return F.interpolate(
                amodal_rgba[None], size=(H, W), mode="bilinear", align_corners=False)[0]

        image = torch.from_numpy(data["image_input_np"]).permute(2, 0, 1).float() / 255.
        modal_mask = 1 - dilate_opt(
            1 - torch.from_numpy(data["mask"])[:, :, 0].float()[None], erode_kernel_size_value)[0]

        H, W = image.shape[1:]
        amodal_rgba = run_pass(image, modal_mask, caption)

        if coarse_to_fine == "True":
            amodal_image_output, amodal_mask_output = amodal_rgba.split([3, 1], dim=0)
            amodal_mask_output = (amodal_mask_output > 0.5).float()
            amodal_image_output = amodal_image_output * amodal_mask_output + (1 - amodal_mask_output)

            cropped_all, bbox = crop_and_resize(
                torch.cat([image, modal_mask[None], amodal_image_output], dim=0),
                amodal_mask_output[0], target_size=1024, min_size=256, padding_value=0)
            cropped_image, cropped_modal_mask, _ = cropped_all.split([3, 1, 3], dim=0)
            cropped_modal_mask = (cropped_modal_mask > 0.5).float()

            cropped_rgba = run_pass(cropped_image, cropped_modal_mask, caption)
            cropped_rgba[3] = (cropped_rgba[3] > 0.5).float()
            amodal_rgba = put_back(cropped_rgba, H, W, bbox)
            amodal_rgba[3] = (amodal_rgba[3] > 0.5).float()

        return amodal_rgba.float().permute(1, 2, 0).mul(255).cpu().numpy().astype(np.uint8)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--sampler", choices=["ode", "sde"], default=None,
                        help="ode: multi-step teacher; sde: few-step DMD student")
    parser.add_argument("--base_model", default=None, help="FLUX.1-Fill-dev directory")
    parser.add_argument("--ldm_ckpt", default=None, help="LoRA + x_embedder safetensors")
    parser.add_argument("--vae_ckpt", default=None, help="RGBA mask decoder checkpoint")
    parser.add_argument("--zim_ckpt", default=None, help="ZIM checkpoint directory")
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def load_config(args):
    if not os.path.exists(args.config):
        raise SystemExit(f"Config not found: {args.config}")
    cfg = OmegaConf.load(args.config)
    model = cfg.get("model", {})
    overrides = {
        "base_model": args.base_model,
        "ldm_ckpt": args.ldm_ckpt,
        "vae_ckpt": args.vae_ckpt,
        "zim_ckpt": args.zim_ckpt,
    }
    configs = {
        "device": args.device,
        "sampler": args.sampler or model.get("sampler", "sde"),
        "base_model": overrides["base_model"] or model.get("base_model"),
        "ldm_ckpt": overrides["ldm_ckpt"] or model.get("ldm_ckpt"),
        "vae_ckpt": overrides["vae_ckpt"] or model.get("vae_ckpt"),
        "zim_ckpt": overrides["zim_ckpt"] or model.get("zim_ckpt"),
        "lora_rank": model.get("lora_rank", 64),
        "guidance_scale": model.get("guidance_scale", 30.0),
        "num_denoising_step": model.get("num_denoising_step", 4),
    }
    missing = [name for name in ("base_model", "ldm_ckpt", "vae_ckpt", "zim_ckpt")
               if not configs[name]]
    if missing:
        raise SystemExit(f"Missing model paths: {missing}. Set them in {args.config} "
                         "or pass the corresponding CLI flags.")
    return configs


if __name__ == "__main__":
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    app = DataAppInference(configs=load_config(args))
    app.launch(share=args.share, server_name="0.0.0.0", server_port=args.port)
