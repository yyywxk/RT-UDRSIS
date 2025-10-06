#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   config.py
@Time    :   2025/04/11 12:05:17
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

"""
Configuration file for Stable Diffusion Inpainting LoRA fine-tuning.
"""


import os
from dataclasses import dataclass
@dataclass
class TrainingConfig:
    # Dataset paths
    dataset_dir: str = "../../../dataset/UDAIS-D+-dif/training/"

    # Model configuration
    pretrained_model_name_or_path: str = "runwayml/stable-diffusion-inpainting"
    resolution: int = 512
    vae_scale_factor: float = 0.18215
    smooth_mask_edges: bool = True
    use_random_bg: bool = False

    # LoRA configuration
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_text_encoder_r: int = 16
    lora_text_encoder_alpha: int = 32
    lora_text_encoder_dropout: float = 0.05
    lora_text_encoder_bias: str = "none"

    # Training parameters
    train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    text_encoder_learning_rate: float = 1e-5
    # learning_rate: float = 1e-5
    # text_encoder_learning_rate: float = 1e-6
    max_train_steps: int = 10000
    checkpointing_steps: int = 500
    validation_steps: int = 100
    seed: int = 42
    # seed: int = 500
    mixed_precision: str = "fp16"  # or "bf16" for newer GPUs
    # reference_weight = 0.01  # Reference image loss weight
    # loss weight
    # fill_in_weight: float = 5.0
    # valid_weight: float = 0.5

    # Output directories
    output_dir: str = "run0/output"
    logging_dir: str = "run0/logs"


    # Prompt for training
    # prompt: str = "A high quality image"
    prompt: str = "<A>"
    # prompt: str = "remote sensing image"
    # prompt: str = "An image with seamless transitions"
    # prompt: str = "A seamless and natural fill-in for the masked area, maintaining consistency with surrounding textures and features in remote sensing imagery"


    # Inference parameters
    # num_inference_steps: int = 50
    num_inference_steps: int = 50
    # guidance_scale: float = 7.5
    guidance_scale: float = 7.5

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.logging_dir, exist_ok=True)


config = TrainingConfig()
