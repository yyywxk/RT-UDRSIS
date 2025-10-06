#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   train.py
@Time    :   2025/04/11 12:10:50
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

"""
Training script for Stable Diffusion Inpainting LoRA fine-tuning.
"""

from diffusers import StableDiffusionInpaintPipeline, DDPMScheduler, UNet2DConditionModel, AutoencoderKL
import warnings
import os
import torch
import argparse
import numpy as np
from tqdm import tqdm
from datetime import datetime

from transformers import CLIPTextModel, CLIPTokenizer
from accelerate import Accelerator
from accelerate.utils import set_seed

from config import config
from dataset import get_dataloader
from utils import (
    save_images, 
    setup_logging, 
    log_images, 
    apply_lora_to_model, 
    save_model
)

os.environ["HF_HOME"] = '../pretrained_models'

# os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # set the GPUs
warnings.filterwarnings('ignore')


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Stable Diffusion Inpainting model with LoRA")
    parser.add_argument("--config", type=str,
                        default="config.py", help="Path to config file")
    return parser.parse_args()


def main():
    args = parse_args()

    # Set seed for reproducibility
    set_seed(config.seed)

    # Initialize accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
    )

    # Setup logging
    logger = setup_logging(config)

    # Load the pipeline
    tokenizer = CLIPTokenizer.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="tokenizer",
        cache_dir='../pretrained_models',
    )
    text_encoder = CLIPTextModel.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="text_encoder",
        cache_dir='../pretrained_models',
    )

    vae = AutoencoderKL.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="vae",
        cache_dir='../pretrained_models',
    )

    # Load the pipeline components with ignore_mismatched_sizes=True
    unet = UNet2DConditionModel.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="unet",
        cache_dir='../pretrained_models',
        ignore_mismatched_sizes=True
    )

    scheduler = DDPMScheduler.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="scheduler",
        cache_dir='../pretrained_models',
    )

    # Apply LoRA to UNet and text encoder
    unet, text_encoder = apply_lora_to_model(unet, text_encoder, config)

    # Freeze vae and unet parameters that don't have LoRA applied
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Enable training for LoRA layers
    for name, param in unet.named_parameters():
        # Check if this is a LoRA parameter (typically has 'lora' in the name)
        if 'lora' in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    for name, param in text_encoder.named_parameters():
        if 'lora' in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    # Verify we have trainable parameters
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise ValueError(
            "No trainable parameters found in UNet. Check LoRA application.")

    trainable_text_params = [
        p for p in text_encoder.parameters() if p.requires_grad]
    if len(trainable_text_params) == 0:
        raise ValueError(
            "No trainable parameters found in text encoder. Check LoRA application.")

    # Create optimizer
    # optimizer = torch.optim.AdamW(
    #     [
    #         {"params": unet.parameters()},
    #         {"params": text_encoder.parameters()},
    #     ],
    #     lr=config.learning_rate,
    # )

    optimizer = torch.optim.AdamW(
        [
            {"params": unet.parameters(), "lr": config.learning_rate},
            {"params": text_encoder.parameters(
            ), "lr": config.text_encoder_learning_rate},
        ],
    )

    # Get dataloaders
    train_dataloader = get_dataloader(config, is_train=True)
    val_dataloader = get_dataloader(config, is_train=False)

    # Prepare everything with accelerator
    unet, text_encoder, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        unet, text_encoder, optimizer, train_dataloader, val_dataloader
    )

    # Move VAE to device but don't include in accelerator.prepare() as it doesn't need gradients
    vae = vae.to(accelerator.device)

    # Get the text embedding for the prompt
    prompt_ids = tokenizer(
        config.prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)

    # Extract text embeddings
    with torch.no_grad():
        prompt_embeds = text_encoder(prompt_ids)[0]

    # Training loop
    global_step = 0
    progress_bar = tqdm(range(config.max_train_steps),
                        disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    # Start training
    for epoch in range(100):  # Large number, we'll use max_train_steps to stop
        unet.train()
        text_encoder.train()

        for batch in train_dataloader:
            with accelerator.accumulate(unet):
                # Get the input images and masks
                input_images = batch["input_image"].to(accelerator.device)
                input_masks = batch["input_mask"].to(accelerator.device)
                valid_masks = batch["valid_mask"].to(accelerator.device)
                target_images = batch["target_image"].to(accelerator.device)

                # Convert images to latent space using VAE
                with torch.no_grad():
                    # Scale images to [-1, 1] range expected by VAE
                    latent_target_images = vae.encode(
                        target_images * 2.0 - 1.0).latent_dist.sample() * config.vae_scale_factor
                    latent_input_images = vae.encode(
                        input_images * 2.0 - 1.0).latent_dist.sample() * config.vae_scale_factor

                # Sample noise to add to the latent images
                noise = torch.randn_like(latent_target_images)
                bsz = input_images.shape[0]

                # Sample a random timestep for each image
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (bsz,), device=accelerator.device
                ).long()

                # Add noise to the latent target images according to the noise magnitude at each timestep
                noisy_latent_target_images = scheduler.add_noise(
                    latent_target_images, noise, timesteps)

                # Get the text embedding for conditioning
                encoder_hidden_states = prompt_embeds.repeat(bsz, 1, 1)

                # Reshape mask for proper broadcasting with latent images
                # Downsample mask to match latent resolution if needed
                if input_masks.shape[-1] != latent_target_images.shape[-1]:
                    reshaped_mask = torch.nn.functional.interpolate(
                        input_masks, size=latent_target_images.shape[-2:], mode="nearest"
                    )
                else:
                    reshaped_mask = input_masks
                
                if valid_masks.shape[-1] != latent_target_images.shape[-1]:
                    reshaped_valid_mask = torch.nn.functional.interpolate(
                        valid_masks, size=latent_target_images.shape[-2:], mode="nearest"
                    )
                else:
                    reshaped_valid_mask = valid_masks

                # Concatenate along the channel dimension
                model_input = torch.cat(
                    [noisy_latent_target_images, reshaped_mask, latent_input_images], dim=1)

                # Predict the noise residual
                noise_pred = unet(
                    model_input,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    class_labels=None,
                    # attention_mask=attention_mask,
                ).sample

                # # Calculate loss
                # loss = torch.nn.functional.mse_loss(
                #     noise_pred, noise, reduction="none").mean([1, 2, 3]).mean()
                
                # Only calculate loss in valid area
                pixel_loss = torch.nn.functional.mse_loss(
                    noise_pred, noise, reduction="none")
                
                masked_loss = (
                    pixel_loss * reshaped_valid_mask).sum([1, 2, 3]) / (reshaped_valid_mask.sum([1, 2, 3]) + 1e-8)

                loss = masked_loss.mean()

                # Backpropagate
                accelerator.backward(loss)

                # Update parameters
                optimizer.step()
                optimizer.zero_grad()

            # Checks if we should save model and generate sample images
            if accelerator.is_main_process:
                if global_step % config.validation_steps == 0:
                    # Validation
                    unet.eval()
                    text_encoder.eval()

                    with torch.no_grad():
                        # Get a validation batch
                        val_batch = next(iter(val_dataloader))
                        val_input_images = val_batch["input_image"].to(
                            accelerator.device)
                        val_input_masks = val_batch["input_mask"].to(
                            accelerator.device)
                        val_valid_masks = batch["valid_mask"].to(
                            accelerator.device)
                        val_target_images = val_batch["target_image"].to(
                            accelerator.device)
                        
                        # Convert images to latent space using VAE
                        # Scale images to [-1, 1] range expected by VAE
                        latent_val_target_images = vae.encode(
                            val_target_images * 2.0 - 1.0).latent_dist.sample() * config.vae_scale_factor
                        latent_val_input_images = vae.encode(
                            val_input_images * 2.0 - 1.0).latent_dist.sample() * config.vae_scale_factor

                        # Sample noise
                        val_noise = torch.randn_like(latent_val_target_images)
                        val_timesteps = torch.randint(
                            0, scheduler.config.num_train_timesteps, (
                                val_input_images.shape[0],),
                            device=accelerator.device
                        ).long()

                        # Add noise to latent target images
                        val_noisy_latent_target_images = scheduler.add_noise(
                            latent_val_target_images, val_noise, val_timesteps)

                        # Get text embeddings
                        val_encoder_hidden_states = prompt_embeds.repeat(
                            val_input_images.shape[0], 1, 1)
                        
                        # Downsample mask to match latent resolution if needed
                        if val_input_masks.shape[-1] != latent_val_target_images.shape[-1]:
                            reshaped_val_mask = torch.nn.functional.interpolate(
                                val_input_masks, size=latent_val_target_images.shape[-2:], mode="nearest"
                            )
                        else:
                            reshaped_val_mask = val_input_masks

                        if val_valid_masks.shape[-1] != latent_val_target_images.shape[-1]:
                            reshaped_val_valid_mask = torch.nn.functional.interpolate(
                                val_valid_masks, size=latent_val_target_images.shape[-2:], mode="nearest"
                            )
                        else:
                            reshaped_val_valid_mask = val_valid_masks

                        # Concatenate along the channel dimension
                        val_model_input = torch.cat(
                            [val_noisy_latent_target_images, reshaped_val_mask, latent_val_input_images], dim=1)

                        # Predict noise
                        val_noise_pred = unet(
                            # val_noisy_target_images,
                            val_model_input,
                            val_timesteps,
                            encoder_hidden_states=val_encoder_hidden_states,
                            class_labels=None,
                            # attention_mask=val_attention_mask,
                        ).sample

                        # # Calculate validation loss
                        # val_loss = torch.nn.functional.mse_loss(
                        #     val_noise_pred, val_noise, reduction="none"
                        # ).mean([1, 2, 3]).mean()

                        # Only calculate loss in valid area
                        val_pixel_loss = torch.nn.functional.mse_loss(
                            val_noise_pred, val_noise, reduction="none")

                        val_loss = (val_pixel_loss * reshaped_val_valid_mask).sum(
                            [1, 2, 3]) / (reshaped_val_valid_mask.sum([1, 2, 3]) + 1e-8)

                        val_loss = val_loss.mean()

                        # Log validation loss
                        if hasattr(logger, "log"):
                            logger.log(
                                {"val_loss": val_loss.item()}, step=global_step)
                        else:
                            logger.add_scalar(
                                "val_loss", val_loss.item(), global_step)

                        # For visualization, decode the latent representations back to pixel space
                        # This is optional but helpful for logging
                        with torch.no_grad():
                            # Decode a sample latent image for visualization
                            reconstructed_image = vae.decode(
                                latent_val_target_images / config.vae_scale_factor).sample
                            # Rescale from [-1, 1] to [0, 1]
                            reconstructed_image = (
                                reconstructed_image + 1.0) / 2.0
                            
                            # Generate model prediction by denoising
                            # Start from the noisy latent and predict the denoised result
                            # This shows what the model actually predicts
                            predicted_latent = scheduler.step(
                                val_noise_pred, val_timesteps[0], val_noisy_latent_target_images
                            ).prev_sample

                            # Decode the predicted latent to image space
                            predicted_image = vae.decode(
                                predicted_latent / config.vae_scale_factor).sample
                            # Rescale from [-1, 1] to [0, 1]
                            predicted_image = (predicted_image + 1.0) / 2.0

                        # Log images
                        log_images(
                            logger,
                            {
                                "input_image": val_input_images[0],
                                "input_mask": val_input_masks[0],
                                "target_image": val_target_images[0],
                                "reconstructed_image": reconstructed_image[0],
                                "predicted_image": predicted_image[0],
                            },
                            global_step,
                            prefix="val_",
                        )

                if global_step % config.checkpointing_steps == 0:
                    # Save model
                    save_model(
                        accelerator.unwrap_model(unet),
                        accelerator.unwrap_model(text_encoder),
                        config.output_dir,
                        global_step,
                    )

            # Update progress bar
            progress_bar.update(1)
            global_step += 1

            # Log training loss
            if accelerator.is_main_process:
                if hasattr(logger, "log"):
                    logger.log({"train_loss": loss.item()}, step=global_step)
                else:
                    logger.add_scalar("train_loss", loss.item(), global_step)

            # Break if we reach max_train_steps
            if global_step >= config.max_train_steps:
                break

        # Break if we reach max_train_steps
        if global_step >= config.max_train_steps:
            break

    # Save the final model
    if accelerator.is_main_process:
        save_model(
            accelerator.unwrap_model(unet),
            accelerator.unwrap_model(text_encoder),
            config.output_dir,
            global_step,
        )


if __name__ == "__main__":
    main()
