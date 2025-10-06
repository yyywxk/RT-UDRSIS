#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   inference.py
@Time    :   2025/04/11 12:12:42
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

"""
Inference script for Stable Diffusion Inpainting LoRA fine-tuning.
"""


from config import config
from diffusers import StableDiffusionInpaintPipeline, DDPMScheduler
import os
import copy
import torch
import argparse
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
import random
from peft import PeftModel
from accelerate import Accelerator
from accelerate.utils import set_seed
import warnings
from torch.utils.data import Dataset
from torchvision import transforms
from dataset import adjust_brightness, apply_mask, enhance_mask

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # set the GPUs
warnings.filterwarnings('ignore')

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with a fine-tuned Stable Diffusion Inpainting model")
    parser.add_argument("--checkpoint", type=str, 
                        default='./run0/output/checkpoint-10000/',
                        help="Path to the checkpoint directory")
    parser.add_argument("--input_dir", type=str,
                        # default=None,
                        default='../../../dataset/UDAIS-D+/testing/',
                        help="Directory containing input images")
    parser.add_argument("--warp_dir", type=str, 
                        # default=None,
                        default='../Warp/UDAIS-D+/UDRSIS2/align/testing/', 
                        help="Directory containing warped images")
    parser.add_argument("--output_dir", type=str,
                        default="../Final/UDAIS-D+/UDRSIS2-run0/", 
                        help="Directory to save results")
    parser.add_argument("--prompt", type=str, 
                        # default="<A>",
                        default=None,
                        help="Prompt for inference")
    parser.add_argument("--num_images", type=int, default=1,
                        help="Number of images to generate")
    parser.add_argument("--strength", type=float, default=0.8,
                        help="Noise strength")
    # fine-tune settings
    parser.add_argument("--finetune", action="store_true", default=False, 
                        help="Enable finetune mode on a single image pair")
    parser.add_argument("--save_finetune", action="store_true", default=False,
                        help="Save finetune models for each image pair")
    parser.add_argument("--finetune_steps", type=int, default=50,
                        help="Number of fine-tuning steps (default: 10)")
    parser.add_argument("--finetune_lr", type=float, default=1e-5,
                        help="Learning rate for fine-tuning (default: 1e-6)")
    parser.add_argument("--finetune_steps_scale", type=float, default=1.0,
                        help="Scale factor for inference steps when using finetuned model")
    parser.add_argument("--finetune_strength_scale", type=float, default=1.0,
                        help="Scale factor for strength when using finetuned model")
    # iterative inpainting settings
    parser.add_argument("--num_iterations", type=int, default=1,
                        help="Number of inpainting iterations to perform")
    parser.add_argument("--refine_mask_ratio", type=float, default=0.0,
                        help="Ratio to dilate mask for refinement iterations")
    parser.add_argument("--strength_decay", type=float, default=0.0,
                        help="Decay factor for strength in each iteration (default: 0.2)")
    parser.add_argument("--steps_increase", type=float, default=0.0,
                        help="Increase factor for inference steps in each iteration (default: 0.3)")
    parser.add_argument("--intermediate_results", action="store_true", default=True,
                        help="Save intermediate results from each iteration")
    parser.add_argument("--progressive_masks", action="store_true", default=False,
                        help="Enable progressive mask training during fine-tuning")
    return parser.parse_args()


def load_image(path, size=512):
    """
    Load an image and resize it.
    
    Args:
        path: Path to the image
        size: Size to resize to
    
    Returns:
        PIL.Image: Loaded and resized image
    """
    image = Image.open(path)
    original_size = image.size
    image = image.resize((size, size))
    return image, original_size


class SingleImageDataset(Dataset):
    """
    Dataset for fine-tuning on a single image pair.
    """

    def __init__(self, input_dir, warp_dir, filename, resolution=512, smooth=True, use_random_bg=False, progressive_masks=False, num_masks=3, refine_mask_ratio=0.5):
        """
        Initialize the dataset.
        
        Args:
            input_dir: Directory containing the input images
            filename: Filename of the image to use for fine-tuning
            resolution: Image resolution for training
            smooth: Whether to smooth mask edges
            use_random_bg: Whether to use random background
            progressive_masks: Whether to use progressive masks for training
            num_masks: Number of different mask sizes to generate
            refine_mask_ratio: Ratio to control mask dilation
        """
        self.input_dir = input_dir
        self.warp_dir = warp_dir
        self.filename = filename
        self.resolution = resolution
        self.smooth = smooth
        self.use_random_bg = use_random_bg
        self.progressive_masks = progressive_masks
        self.num_masks = num_masks
        self.refine_mask_ratio = refine_mask_ratio

        # Define transformations
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def _generate_progressive_masks(self, mask1, mask2):
        """Generate a series of progressively larger masks for training"""
        # Create original fill mask
        original_mask_fill1 = cv2.bitwise_and(mask2, cv2.bitwise_not(mask1))

        # Store different sized masks
        self.dilated_masks = []

        if self.num_masks > 1:
            # Create progressively larger masks
            kernel_size = max(50, int(50 * (1 + self.refine_mask_ratio)))
            kernel = np.ones((kernel_size, kernel_size), np.uint8)

            current_dilated = cv2.dilate(mask1, kernel, iterations=1)
            current_dilated_mask = cv2.bitwise_and(
                current_dilated, original_mask_fill1)
            
            for i in range(0, self.num_masks):
                if np.sum(current_dilated_mask - original_mask_fill1) < 100:
                    # Stop if mask change is too small
                    self.dilated_masks.append(original_mask_fill1)
                else:
                    self.dilated_masks.append(current_dilated_mask)

                    # Continue dilating mask
                    current_dilated = cv2.dilate(
                        current_dilated, kernel, iterations=1)
                    current_dilated_mask = cv2.bitwise_and(
                        current_dilated, original_mask_fill1)

    def __len__(self):
        if self.progressive_masks:
            return self.num_masks  # Each mask size as a sample
        else:
            return 1  # Only one image pair

    def __getitem__(self, idx):
        random_reference = random.random()
        # random_mask = random.random()
        random_affine = random.random()

        # Load images
        input1_path = os.path.join(self.input_dir, "input1", self.filename)
        input2_path = os.path.join(self.input_dir, "input2", self.filename)
        mask1_path = os.path.join(self.warp_dir, "mask1", self.filename)
        mask2_path = os.path.join(self.warp_dir, "mask2", self.filename)

        # Load images with OpenCV
        if random_reference < 0.5:
            input1_path, input2_path = input1_path, input2_path
        else:
            input1_path, input2_path = input2_path, input1_path

        # if random_mask < 0.5:
        #     mask1_path, mask2_path = mask1_path, mask2_path
        # else:
        #     mask1_path, mask2_path = mask2_path, mask1_path

        # Load images with OpenCV
        input1 = cv2.imread(input1_path)
        input1 = cv2.cvtColor(input1, cv2.COLOR_BGR2RGB)
        input1 = cv2.resize(input1, (self.resolution, self.resolution))
        input2 = cv2.imread(input2_path)
        input2 = cv2.cvtColor(input2, cv2.COLOR_BGR2RGB)
        input2 = cv2.resize(input2, (self.resolution, self.resolution))

        mask1 = cv2.imread(mask1_path, cv2.IMREAD_GRAYSCALE)
        mask1 = cv2.resize(mask1, (self.resolution, self.resolution))
        mask2 = cv2.imread(mask2_path, cv2.IMREAD_GRAYSCALE)
        mask2 = cv2.resize(mask2, (self.resolution, self.resolution))
        mask_or = cv2.bitwise_or(mask1, mask2)


        # Dilate for mask_fill1
        original_mask_fill1 = cv2.bitwise_and(mask2, cv2.bitwise_not(mask1))
        mask_fill1 = enhance_mask(
            original_mask_fill1, kernel_size=9, iterations=1, smooth=self.smooth)
        mask_fill1 = cv2.bitwise_and(mask_fill1, mask_or)

        # Pre-generate different sized masks
        if self.progressive_masks and self.num_masks > 1:
            self._generate_progressive_masks(mask1, mask2)
            # Select mask based on index
            # mask_fill1 = self.dilated_masks[idx]
            mask_id = random.randint(0, self.num_masks - 1)
            mask1 = cv2.bitwise_or(mask1, self.dilated_masks[mask_id])

        # Adjust brightness of input1 to input2
        adjusted_image = adjust_brightness(input1, input2)
        warp1 = apply_mask(input1, mask1, self.use_random_bg)
        if random_affine < 0.5:
            h, w = input1.shape[0], input1.shape[1]
            shift_x_pixels = random.randint(-5, 5)
            shift_y_pixels = random.randint(-5, 5)
            s = np.random.uniform(0.9, 1.1)
            M = np.float32([[1*s, 0, shift_x_pixels],
                           [0, 1*s, shift_y_pixels]])
            aff_adjust_input = cv2.warpAffine(adjusted_image, M, (w, h))
            # aff_input1 = cv2.warpAffine(input1, M, (w, h))
            warp2 = apply_mask(aff_adjust_input, mask2, self.use_random_bg)
            # target_warp2 = apply_mask(aff_input1, mask2, self.use_random_bg)
        else:
            warp2 = apply_mask(adjusted_image, mask2, self.use_random_bg)
            # target_warp2 = apply_mask(input1, mask2, self.use_random_bg)
        
        # warp2 = apply_mask(adjusted_image, mask2, self.use_random_bg)
        gt = apply_mask(input1, mask_or, self.use_random_bg)

        mask_normalized = original_mask_fill1 / 255.0
        if len(mask_normalized.shape) == 2:
            mask_normalized = mask_normalized[:, :, np.newaxis]

        warp_input = warp1.copy()
        mask_indices = np.repeat(mask_normalized > 0, 3, axis=2)
        warp_input[mask_indices] = warp2[mask_indices]
        warp_input = warp_input.astype(np.uint8)

        # Apply transformations
        input1_tensor = self.transform(input1)
        warp_input_tensor = self.transform(warp_input)
        # target_warp2_tensor = self.transform(target_warp2)
        mask_fill1_tensor = self.transform(mask_fill1)
        mask_or_tensor = self.transform(mask_or)
        mask2_tensor = self.transform(mask2)
        warp1_tensor = self.transform(warp1)
        warp2_tensor = self.transform(warp2)
        ground_truth = self.transform(gt)

        # Create zero mask for concatenation
        zero_mask = torch.zeros_like(mask_fill1_tensor)

        # Create input image (warp1 and warp2 concatenated)
        # input_image = torch.cat([warp1_tensor, warp2_tensor], dim=2)
        input_image = torch.cat([warp_input_tensor, warp2_tensor], dim=2)

        # Create mask (mask and zero mask concatenated)
        input_mask = torch.cat([mask_fill1_tensor, zero_mask], dim=2)
        # input_mask = torch.cat([mask_fill1_tensor, mask2_tensor], dim=2)

        valid_mask = torch.cat([mask_or_tensor, mask2_tensor], dim=2)

        # Create ground truth (input1 masked with mask_or)
        # ground_truth = input1_tensor * mask_or_tensor

        # Create target image (stitched and warp2 concatenated)
        target_image = torch.cat([ground_truth, warp2_tensor], dim=2)
        # target_image = torch.cat([ground_truth, target_warp2_tensor], dim=2)

        return {
            "input_image": input_image,
            "input_mask": input_mask,
            "valid_mask": valid_mask,
            "target_image": target_image,
            "filename": self.filename
        }


def finetune_model(pipeline, input_dir, warp_dir, filename, args):
    """
    Finetune the model on a single image pair using LoRA with Accelerator.
    
    Args:
        pipeline: The loaded pipeline
        args: Command line arguments
    
    Returns:
        A new pipeline instance with finetuned weights
    """
    print(f"Fine-tuning model on image: {filename}")

    # Set seed for reproducibility
    set_seed(config.seed)

    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision="no",
        gradient_accumulation_steps=1
    )

    # Create fine-tuning output directory
    if args.save_finetune:
        args.finetune_output = os.path.join(args.output_dir, 'ft')
        os.makedirs(args.finetune_output, exist_ok=True)
        finetune_output_dir = os.path.join(args.finetune_output, f"{filename}")
        os.makedirs(finetune_output_dir, exist_ok=True)
        log_images_dir = os.path.join(finetune_output_dir, "log_images")
        os.makedirs(log_images_dir, exist_ok=True)
        from utils import log_images
        from torch.utils.tensorboard import SummaryWriter
        # Setup logging
        logger = SummaryWriter(log_dir=log_images_dir)
        log_freq = 10

    # Create dataset and dataloader
    dataset = SingleImageDataset(
        input_dir, warp_dir, filename, config.resolution, config.smooth_mask_edges, config.use_random_bg,
        progressive_masks=args.progressive_masks,
        num_masks=args.num_iterations,
        refine_mask_ratio=args.refine_mask_ratio
        )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True
    )

    # Extract components from pipeline
    # Since pipeline.unet and pipeline.text_encoder are already PeftModels with LoRA,
    # we can directly use them for finetuning
    unet = copy.deepcopy(pipeline.unet)
    text_encoder = copy.deepcopy(pipeline.text_encoder)
    vae = pipeline.vae
    tokenizer = pipeline.tokenizer
    # scheduler = pipeline.scheduler  # DDIM included in StableDiffusionInpaintPipeline
    scheduler = DDPMScheduler.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        subfolder="scheduler",
        cache_dir='../pretrained_models',
    )

    # Enable training only for LoRA parameters
    for param in unet.parameters():
        param.requires_grad = False
    for param in text_encoder.parameters():
        param.requires_grad = False

    for name, param in unet.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    for name, param in text_encoder.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    # Set up optimizer with only trainable parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in unet.named_parameters(
            ) if 'lora' in n], "lr": args.finetune_lr},
            {"params": [p for n, p in text_encoder.named_parameters(
            ) if 'lora' in n], "lr": args.finetune_lr * 0.1},
        ],
    )

    # Prepare everything with accelerator
    unet, text_encoder, optimizer, dataloader = accelerator.prepare(
        unet, text_encoder, optimizer, dataloader
    )

    vae = vae.to(accelerator.device)

    # Get the text embedding for the prompt
    prompt = args.prompt if args.prompt else config.prompt
    prompt_ids = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)

    # Extract text embeddings
    with torch.no_grad():
        prompt_embeds = text_encoder(prompt_ids)[0]

    # Training loop
    unet.train()
    text_encoder.train()

    progress_bar = tqdm(range(args.finetune_steps))
    progress_bar.set_description("Finetuning")

    # Early stopping
    best_loss = float('inf')
    patience = 5
    patience_counter = 0
    min_loss_improvement = 0.0001
    loss_history = []

    for step in range(args.finetune_steps):
        for batch in dataloader:
            # Get batch data
            input_images = batch["input_image"].to(accelerator.device)
            input_masks = batch["input_mask"].to(accelerator.device)
            valid_masks = batch["valid_mask"].to(accelerator.device)
            target_images = batch["target_image"].to(accelerator.device)

            with accelerator.accumulate(unet):
                # Convert images to latent space using VAE
                with torch.no_grad():
                    # Scale images to [-1, 1] range expected by VAE
                    scaled_target_images = (target_images * 2.0 - 1.0).to(dtype=vae.dtype)
                    scaled_input_images = (input_images * 2.0 - 1.0).to(dtype=vae.dtype)
                    latent_target_images = vae.encode(
                        scaled_target_images).latent_dist.sample() * config.vae_scale_factor
                    latent_input_images = vae.encode(
                        scaled_input_images).latent_dist.sample() * config.vae_scale_factor
                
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
                
            # update progress bar
            progress_bar.update(1)
            progress_bar.set_postfix({"loss": loss.item()})

            current_loss = loss.item()
            loss_history.append(current_loss)

            # # Check Early Stopping
            # if current_loss < best_loss - min_loss_improvement:
            #     best_loss = current_loss
            #     patience_counter = 0
            # else:
            #     patience_counter += 1
            
            if args.save_finetune and (step % log_freq == 0 or step == args.finetune_steps - 1) and args.save_finetune and logger is not None:
                logger.add_scalar("ft_loss", loss.item(), step)
                with torch.no_grad():
                    # Decode a sample latent image for visualization
                    reconstructed_image = vae.decode(
                        latent_target_images / config.vae_scale_factor).sample
                    # Rescale from [-1, 1] to [0, 1]
                    reconstructed_image = (
                        reconstructed_image + 1.0) / 2.0
                    
                    # scheduler.set_timesteps(50)
                    predicted_latent = scheduler.step(
                                noise_pred, timesteps[0], noisy_latent_target_images
                            ).prev_sample

                    # Decode the predicted latent to image space
                    predicted_image = vae.decode(
                                predicted_latent / config.vae_scale_factor).sample
                    # Rescale from [-1, 1] to [0, 1]
                    predicted_image = (predicted_image + 1.0) / 2.0
                
                    log_images(
                        logger,
                        {
                            "input_image": input_images[0],
                            "input_mask": input_masks[0],
                            "target_image": target_images[0],
                            "reconstructed_image": reconstructed_image[0],
                            "predicted_image": predicted_image[0],
                        },
                        step,
                        prefix="ft_",
                    )


            # if patience_counter >= patience:
            #     print(
            #         f"Early stopping at step {step+1} due to no improvement in loss")
            #     break

        # # Break if we've done enough steps
        # if patience_counter >= patience or step >= args.finetune_steps:
        #     break

    # Save fine-tuned model
    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_text_encoder = accelerator.unwrap_model(text_encoder)

    if args.save_finetune:
        unet_lora_path = os.path.join(finetune_output_dir, "unet_lora")
        text_encoder_lora_path = os.path.join(
            finetune_output_dir, "text_encoder_lora")

        unwrapped_unet.save_pretrained(unet_lora_path)
        unwrapped_text_encoder.save_pretrained(text_encoder_lora_path)

        print(f"Finetuned model saved to {finetune_output_dir}")

    finetuned_pipeline = StableDiffusionInpaintPipeline.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        torch_dtype=torch.float32,
        cache_dir='../pretrained_models',
        safety_checker=None,
    )

    finetuned_pipeline.unet = unwrapped_unet
    finetuned_pipeline.text_encoder = unwrapped_text_encoder
    finetuned_pipeline = finetuned_pipeline.to("cuda")

    return finetuned_pipeline


def main():
    args = parse_args()

    # Create output directory
    args.result_dir = os.path.join(args.output_dir, 'fusion')
    os.makedirs(args.result_dir, exist_ok=True)
    args.all_dir = os.path.join(args.output_dir, 'all')
    os.makedirs(args.all_dir, exist_ok=True)
    args.mask_dir = os.path.join(args.output_dir, 'mask')
    os.makedirs(args.mask_dir, exist_ok=True)
    args.warp2_dir = os.path.join(args.output_dir, 'warp2')
    os.makedirs(args.warp2_dir, exist_ok=True)
    args.input1_dir = os.path.join(args.output_dir, 'input1')
    os.makedirs(args.input1_dir, exist_ok=True)

    # Create directory for intermediate results if needed
    if args.intermediate_results and args.num_iterations > 1:
        args.intermediate_dir = os.path.join(args.output_dir, 'inter')
        os.makedirs(args.intermediate_dir, exist_ok=True)
        args.intermediate_mask_dir = os.path.join(args.output_dir, 'inter_mask')
        os.makedirs(args.intermediate_dir, exist_ok=True)
        os.makedirs(args.intermediate_mask_dir, exist_ok=True)

    print('Successfully create directories!')

    # Load the base pipeline
    pipeline = StableDiffusionInpaintPipeline.from_pretrained(
        config.pretrained_model_name_or_path,
        local_files_only=True,
        torch_dtype=torch.float32,
        cache_dir='../pretrained_models',
        safety_checker=None,  # Disable safety checker to prevent NSFW content detection
    )

    # Load LoRA weights
    unet_lora_path = os.path.join(args.checkpoint, "unet_lora")
    text_encoder_lora_path = os.path.join(args.checkpoint, "text_encoder_lora")

    # Apply LoRA
    pipeline.unet = PeftModel.from_pretrained(pipeline.unet, unet_lora_path)
    pipeline.text_encoder = PeftModel.from_pretrained(
        pipeline.text_encoder, text_encoder_lora_path)

    # Move to GPU
    pipeline = pipeline.to("cuda")

    # Set prompt
    prompt = args.prompt if args.prompt else config.prompt

    if args.warp_dir:
        # Process all images in the input directory
        for filename in tqdm(os.listdir(os.path.join(args.warp_dir, "warp1"))):
            if filename.endswith((".jpg", ".png", ".jpeg")):
                # Finetune if requested
                if args.finetune:
                    pipeline0 = finetune_model(
                        pipeline, args.input_dir, args.warp_dir, filename, args)
                else:
                    pipeline0 = pipeline

                # Load images
                warp1_path = os.path.join(args.warp_dir, "warp1", filename)
                warp2_path = os.path.join(args.warp_dir, "warp2", filename)
                mask1_path = os.path.join(args.warp_dir, "mask1", filename)
                mask2_path = os.path.join(args.warp_dir, "mask2", filename)

                warp1, original_size = load_image(warp1_path)
                warp2, _ = load_image(warp2_path)
                mask1, _ = load_image(mask1_path)
                mask2, _ = load_image(mask2_path)

                mask1_cv = np.array(mask1)
                mask2_cv = np.array(mask2)

                mask_or_cv = cv2.bitwise_or(mask1_cv, mask2_cv)

                # dilate for mask_fill1
                original_mask_fill1 = cv2.bitwise_and(
                    mask2_cv, cv2.bitwise_not(mask1_cv))
                mask_fill1_cv = enhance_mask(
                    original_mask_fill1, kernel_size=9, iterations=1, smooth=config.smooth_mask_edges)
                mask_fill1_cv = cv2.bitwise_and(mask_fill1_cv, mask_or_cv)
                # mask_fill1_cv = cv2.bitwise_not(mask1_cv)

                # mask_fill1_cv = cv2.bitwise_and(mask2_cv, cv2.bitwise_not(mask1_cv))
                # mask_fill1_cv = mask2_cv
                # mask_fill2_cv = cv2.bitwise_and(mask1_cv, cv2.bitwise_not(mask2_cv))

                # Create a series of eroded masks for progressive inpainting
                num_iterations = args.num_iterations
                if args.num_iterations > 1:
                    dilated_masks = []
                    if args.refine_mask_ratio > 0:
                        # Create progressively eroded masks
                        kernel_size = max(50, int(50 * (1 + args.refine_mask_ratio)))
                        kernel = np.ones((kernel_size, kernel_size), np.uint8)

                        current_dilated = cv2.dilate(
                            mask1_cv, kernel, iterations=1)
                        current_dilated_mask = cv2.bitwise_and(
                            current_dilated, original_mask_fill1)
                        
                        for i in range(num_iterations):
                            if np.sum(current_dilated_mask - original_mask_fill1) < 100:
                                break
                            if i == num_iterations - 1:
                                dilated_masks.append(mask_fill1_cv)
                                break
                            else:
                                enhanced_current_dilated_mask = enhance_mask(
                                    current_dilated_mask, kernel_size=9, iterations=1, smooth=config.smooth_mask_edges)
                                dilated_masks.append(
                                    cv2.bitwise_and(enhanced_current_dilated_mask, mask_or_cv))
                            current_dilated = cv2.dilate(
                                current_dilated, kernel, iterations=1)
                            current_dilated_mask = cv2.bitwise_and(
                            current_dilated, original_mask_fill1)
                            # Stop if mask becomes too small

                        # if mask is small, stop abundent iteration
                        if len(dilated_masks) < num_iterations:
                            num_iterations = len(dilated_masks)
                    else:
                        for i in range(num_iterations):
                            dilated_masks.append(mask_fill1_cv)

                mask_fill1 = Image.fromarray(mask_fill1_cv)
                mask_fill1 = mask_fill1.convert("L")
                # mask_fill2 = Image.fromarray(mask_fill2_cv)
                # mask_fill2 = mask_fill2.convert("L")

                # apply noise
                if config.use_random_bg:
                    warp1_cv = np.array(warp1)
                    warp2_cv = np.array(warp2)
                    warp1 = Image.fromarray(apply_mask(
                        warp1_cv, mask1_cv, config.use_random_bg))
                    warp2 = Image.fromarray(apply_mask(
                        warp2_cv, mask2_cv, config.use_random_bg))

                # Create input image (warp1 and warp2 concatenated horizontally)
                # For inference, we need to create a composite image
                # We'll place warp1 and warp2 side by side horizontally
                warp1_cv = np.array(warp1)
                warp2_cv = np.array(warp2)
                mask_normalized = original_mask_fill1 / 255.0
                if len(mask_normalized.shape) == 2:
                    mask_normalized = mask_normalized[:, :, np.newaxis]

                warp_input_cv = warp1_cv.copy()
                mask_indices = mask_normalized > 0
                warp_input_cv[mask_indices] = warp2_cv[mask_indices]
                warp_input_cv = warp_input_cv.astype(np.uint8)
                warp_input = Image.fromarray(warp_input_cv)
                warp_input_original = warp_input.resize(original_size)
                warp_input_original.save(
                    os.path.join(args.input1_dir, filename))

                input_image = Image.new(
                    "RGB", (config.resolution * 2, config.resolution))
                # input_image.paste(warp1, (0, 0))
                input_image.paste(warp_input, (0, 0))
                input_image.paste(warp2, (config.resolution, 0))


                # Create mask (mask and zero mask concatenated horizontally)
                # For inference, we need to create a composite mask
                input_mask = Image.new(
                    "L", (config.resolution * 2, config.resolution))
                input_mask.paste(mask_fill1, (0, 0))
                # input_mask.paste(mask2, (config.resolution, 0))
                # The second half is all zeros (already black in a new image)

                # input_mask.paste(mask_fill1, mask_fill2)

                # adjusted_steps = int(
                #     config.num_inference_steps / args.strength)
                
                current_input_image = input_image
                # current_input_mask = input_mask
                # current_mask_fill1_cv = mask_fill1_cv

                # Iterative inpainting
                for iteration in range(num_iterations):
                    # Calculate decreasing strength for each iteration
                    current_strength = args.strength * \
                        (1.0 - args.strength_decay * iteration)
                    if args.finetune:
                        current_strength = current_strength * args.finetune_strength_scale
                    # Ensure minimum strength
                    current_strength = max(0.1, current_strength)

                    # Calculate increasing steps for each iteration
                    current_steps = int(config.num_inference_steps *
                                        (1.0 + args.steps_increase * iteration))

                    if args.finetune:
                        current_steps = int(current_steps * args.finetune_steps_scale)
                    # Ensure reasonable maximum steps
                    current_steps = min(100, current_steps)

                    # For progressive inpainting, use the appropriate mask for this iteration
                    if num_iterations > 1:
                        # Get the mask for current iteration
                        current_iter_mask_cv = dilated_masks[min(
                            iteration, len(dilated_masks)-1)]

                        # Convert to PIL for inference
                        current_iter_mask = Image.fromarray(
                            current_iter_mask_cv)
                        current_iter_mask = current_iter_mask.convert("L")

                        # Create new input mask with the current iteration mask
                        current_input_mask = Image.new(
                            "L", (config.resolution * 2, config.resolution))
                        current_input_mask.paste(current_iter_mask, (0, 0))
                    else:
                        current_input_mask = input_mask

                    if num_iterations == 1:
                        print(
                        f"Performing inpainting for {filename} with strength {current_strength:.3f} and steps {current_steps}")
                    else:
                        print(
                        f"Performing inpainting iteration {iteration+1}/{num_iterations} for {filename} with strength {current_strength:.3f} and steps {current_steps}")
                    
                    # Run inference
                    output = pipeline0(
                        prompt=prompt,
                        image=current_input_image,
                        mask_image=current_input_mask,
                        # num_inference_steps=adjusted_steps,
                        num_inference_steps=current_steps,
                        guidance_scale=config.guidance_scale,
                        num_images_per_prompt=args.num_images,
                        strength=current_strength,
                        height=config.resolution,
                        width=config.resolution * 2,
                    )

                    # Save intermediate results if requested
                    if args.intermediate_results and num_iterations > 1:
                        intermediate_filename = f"{os.path.splitext(filename)[0]}_iter{iteration+1}{os.path.splitext(filename)[1]}"
                        output.images[0].save(os.path.join(
                            args.intermediate_dir, intermediate_filename))
                        current_iter_mask.save(os.path.join(
                            args.intermediate_mask_dir, intermediate_filename))
                        
                    # Function to save final results to avoid code duplication

                    def save_final_results():
                        for i, image in enumerate(output.images):
                            if args.num_images == 1:
                                filename0 = filename
                            else:
                                filename0 = str(i) + '_' + filename
                            # Extract the stitched part (first half of the output)
                            stitched = image.crop(
                                (0, 0, config.resolution, config.resolution))

                            stitched_cv = np.array(stitched)
                            masked_stitched_cv = cv2.bitwise_and(
                                stitched_cv, mask_or_cv)
                            masked_stitched = Image.fromarray(
                                masked_stitched_cv)
                            stitched_original = masked_stitched.resize(
                                original_size)

                            stitched_original.save(os.path.join(
                                args.result_dir, filename0))

                            # Save the full output for reference
                            image.save(os.path.join(args.all_dir, filename0))
                            mask_fill1.save(os.path.join(
                                args.mask_dir, filename0))

                            # Extract the adjusted part (second half of the output)
                            adjusted_warp2 = image.crop(
                                (config.resolution, 0, config.resolution * 2, config.resolution))

                            # adjusted_warp2_cv = np.array(adjusted_warp2)
                            # masked_adjusted_warp2_cv = cv2.bitwise_and(
                            #     adjusted_warp2_cv, mask2_cv)
                            # masked_adjusted_warp2 = Image.fromarray(
                            #     masked_adjusted_warp2_cv)
                            # masked_adjusted_warp2_original = masked_adjusted_warp2.resize(
                            #     original_size)

                            # masked_adjusted_warp2_original.save(os.path.join(
                            #     args.warp2_dir, filename0))

                            adjusted_warp2_original = adjusted_warp2.resize(
                                original_size)
                            adjusted_warp2_original.save(
                                os.path.join(args.warp2_dir, filename0))
                            
                    # If this is the last iteration, save final results and continue to next image
                    if iteration == num_iterations - 1:
                        save_final_results()
                        break
                        
                    # Prepare for next iteration
                    # Extract the current output
                    current_output = output.images[0]
                    stitched = current_output.crop(
                        (0, 0, config.resolution, config.resolution))

                    # Create new input image using the current output's left half
                    next_input_image = Image.new(
                        "RGB", (config.resolution * 2, config.resolution))

                    # Place the stitched result in the left half
                    next_input_image.paste(stitched, (0, 0))
                    # Keep the right half unchanged (original warp2)
                    next_input_image.paste(warp2, (config.resolution, 0))

                    # Update current inputs for next iteration
                    current_input_image = next_input_image

                del pipeline0
                torch.cuda.empty_cache()
                  
    else:
        # Generate a sample image
        # Create a blank input image and mask
        input_image = Image.new(
            "RGB", (config.resolution * 2, config.resolution), color="white")
        input_mask = Image.new(
            "L", (config.resolution * 2, config.resolution), color="black")
        # Add some content to the first half of the mask
        for i in range(config.resolution):
            for j in range(config.resolution):
                if (i - config.resolution/2)**2 + (j - config.resolution/2)**2 < (config.resolution/4)**2:
                    input_mask.putpixel((i, j), 255)

        # Run inference
        output = pipeline(
            prompt=prompt,
            image=input_image,
            mask_image=input_mask,
            num_inference_steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            num_images_per_prompt=args.num_images,
            height=config.resolution,
            width=config.resolution * 2,
        )

        # Save results
        for i, image in enumerate(output.images):
            image.save(os.path.join(args.output_dir, f"sample_{i}.png"))


if __name__ == "__main__":
    main()
