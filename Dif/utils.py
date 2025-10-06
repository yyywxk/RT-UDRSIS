#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   utils.py
@Time    :   2025/04/11 12:09:07
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

"""
Utility functions for Stable Diffusion Inpainting LoRA fine-tuning.
"""


import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from diffusers import StableDiffusionInpaintPipeline
from peft import LoraConfig, get_peft_model

def save_images(images, path, nrow=4):
    """
    Save a batch of images to disk.
    
    Args:
        images: Tensor of images
        path: Path to save the images
        nrow: Number of images per row
    """
    grid = make_grid(images, nrow=nrow, normalize=True, value_range=(-1, 1))
    grid = (grid + 1) / 2  # Normalize from [-1, 1] to [0, 1]
    grid = (grid * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(grid).save(path)


def setup_logging(config):
    """
    Setup logging for training.
    
    Args:
        config: Configuration object
    
    Returns:
        logger: Logger object
    """
    try:
        import wandb
        wandb.init(
            project="stable-diffusion-inpainting-lora",
            config=vars(config),
            dir=config.logging_dir
        )
        return wandb
    except ImportError:
        print("Wandb not installed. Using TensorBoard for logging.")
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=config.logging_dir)


def log_images(logger, images, step, prefix=""):
    """
    Log images to the logger.
    
    Args:
        logger: Logger object
        images: Dictionary of images
        step: Current step
        prefix: Prefix for the image names
    """
    if hasattr(logger, "log"):  # wandb
        log_dict = {}
        for name, img in images.items():
            if isinstance(img, torch.Tensor):
                img = img.detach().cpu()
                if img.ndim == 4:
                    img = img[0]  # Take the first image from the batch
                img = (img + 1) / 2  # Normalize from [-1, 1] to [0, 1]
                img = img.permute(1, 2, 0).numpy()
                img = (img * 255).astype(np.uint8)
            log_dict[f"{prefix}{name}"] = wandb.Image(img)
        logger.log(log_dict, step=step)
    else:  # tensorboard
        for name, img in images.items():
            if isinstance(img, torch.Tensor):
                if img.ndim == 4:
                    img = img[0]  # Take the first image from the batch
                logger.add_image(f"{prefix}{name}", img, step)


def create_lora_config(config):
    """
    Create LoRA configuration.
    
    Args:
        config: Configuration object
    
    Returns:
        LoraConfig: LoRA configuration
    """
    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
    )


def apply_lora_to_model(unet, text_encoder, config):
    """
    Apply LoRA to the UNet and text encoder.
    
    Args:
        unet: UNet model
        text_encoder: Text encoder model
        config: Configuration object
    
    Returns:
        tuple: (LoRA UNet, LoRA text encoder)
    """
    # Apply LoRA to UNet
    unet_lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
    )
    unet_lora = get_peft_model(unet, unet_lora_config)

    # Freeze all parameters in the base model
    for param in unet_lora.parameters():
        param.requires_grad = False

    # Enable gradients for LoRA parameters only
    for name, param in unet_lora.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    # Apply LoRA to text encoder
    text_encoder_lora_config = LoraConfig(
        r=config.lora_text_encoder_r,
        lora_alpha=config.lora_text_encoder_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=config.lora_text_encoder_dropout,
        bias=config.lora_text_encoder_bias,
    )
    text_encoder_lora = get_peft_model(text_encoder, text_encoder_lora_config)

    # Freeze all parameters in the text encoder base model
    for param in text_encoder_lora.parameters():
        param.requires_grad = False

    # Enable gradients for LoRA parameters only
    for name, param in text_encoder_lora.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    # Verify trainable parameters exist
    trainable_unet_params = sum(p.numel()
                                for p in unet_lora.parameters() if p.requires_grad)
    trainable_text_params = sum(
        p.numel() for p in text_encoder_lora.parameters() if p.requires_grad)

    print(f"Number of trainable UNet parameters: {trainable_unet_params}")
    print(
        f"Number of trainable Text Encoder parameters: {trainable_text_params}")

    if trainable_unet_params == 0 or trainable_text_params == 0:
        raise ValueError(
            "No trainable LoRA parameters found! Please check your LoRA configuration and target modules.")

    return unet_lora, text_encoder_lora


def save_model(unet, text_encoder, output_dir, step=None):
    """
    Save the LoRA model.
    
    Args:
        unet: UNet model
        text_encoder: Text encoder model
        output_dir: Output directory
        step: Current step
    """
    if step is not None:
        output_dir = os.path.join(output_dir, f"checkpoint-{step}")
        os.makedirs(output_dir, exist_ok=True)

    # Save UNet LoRA weights
    unet.save_pretrained(os.path.join(output_dir, "unet_lora"))

    # Save text encoder LoRA weights
    text_encoder.save_pretrained(os.path.join(output_dir, "text_encoder_lora"))
