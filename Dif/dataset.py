#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   dataset.py
@Time    :   2025/04/11 12:07:01
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

"""
Dataset loader for Stable Diffusion Inpainting LoRA fine-tuning.
"""

import cv2
import os
import torch
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def adjust_brightness(target_image, reference_image):
    '''
    adjust brightness of target image to reference image
    '''
    # transfer to gray image
    target_gray = cv2.cvtColor(target_image, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)

    # calculate mean value of gray image
    target_mean = np.mean(target_gray)
    reference_mean = np.mean(reference_gray)

    # calculate alpha
    alpha = reference_mean / target_mean

    # adjust brightness
    adjusted_image = cv2.convertScaleAbs(target_image, alpha=alpha, beta=0)

    # blend image
    blended_image = cv2.addWeighted(
        reference_image, 0.1, adjusted_image, 0.9, 0)

    return blended_image


def apply_mask(image, mask, use_random_bg=False):
    '''
    apply mask to image with random background
    '''
    # ensure mask is binary
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # convert mask to 3 channels if needed
    if len(binary_mask.shape) == 2:
        binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    # normalize mask to range 0-1
    normalized_mask = binary_mask.astype(float) / 255.0

    if use_random_bg:
        background = np.random.randint(0, 256, size=image.shape, dtype=np.uint8)
        masked_image = (image.astype(float) * normalized_mask +
                        background.astype(float) * (1 - normalized_mask)).astype(np.uint8)        
    else:
        # apply mask
        masked_image = (image.astype(float) * normalized_mask).astype(np.uint8)

    return masked_image


def enhance_mask(mask, kernel_size=9, iterations=1, smooth=True, blur_radius=15, edge_width=5):
    '''
    enhance mask to ensure better filling effect
    '''
    # ensure mask is binary
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # first dilate to expand the area to be filled
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=iterations)

    # then erode slightly to smooth the edges
    erode_kernel = np.ones((3, 3), np.uint8)
    enhanced_mask = cv2.erode(dilated_mask, erode_kernel, iterations=1)

    # creaete edge mask
    if smooth:
        kernel = np.ones((edge_width, edge_width), np.uint8)
        mask_dilated = cv2.dilate(enhanced_mask, kernel, iterations=2)
        mask_eroded = cv2.erode(enhanced_mask, kernel, iterations=2)
        mask_edge = mask_dilated - mask_eroded

        mask_blurred = cv2.GaussianBlur(
            enhanced_mask, (blur_radius, blur_radius), 0)
        result = enhanced_mask.copy()
        result[mask_edge > 0] = mask_blurred[mask_edge > 0]

        return result
    else:
        return enhance_mask


class InpaintingDataset(Dataset):
    def __init__(self, dataset_dir, resolution=512, smooth=True, use_random_bg=False):
        """
        Initialize the dataset.

        Args:
            dataset_dir: Directory containing the dataset
            resolution: Image resolution for training
        """
        self.dataset_dir = dataset_dir
        self.resolution = resolution
        self.smooth = smooth
        self.use_random_bg = use_random_bg

        # Get all image files
        self.image_files = []
        for filename in os.listdir(os.path.join(dataset_dir, "input1")):
            if filename.endswith((".jpg", ".png", ".jpeg")):
                self.image_files.append(filename)

        # Define transformations
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        random_reference = random.random()
        # random_mask = random.random()
        random_affine = random.random()

        filename = self.image_files[idx]
        mask_name = random.choice(self.image_files)

        # Load images
        input1_path = os.path.join(self.dataset_dir, "input1", filename)
        input2_path = os.path.join(self.dataset_dir, "input2", filename)
        mask1_path = os.path.join(self.dataset_dir, "mask1", mask_name)
        mask2_path = os.path.join(self.dataset_dir, "mask2", mask_name)

        # Load images with OpenCV
        if random_reference < 0.5:
            input_path1, input_path2 = input1_path, input2_path
        else:
            input_path1, input_path2 = input2_path, input1_path

        # if random_mask < 0.5:
        #     mask1_path, mask2_path = mask1_path, mask2_path
        # else:
        #     mask1_path, mask2_path = mask2_path, mask1_path
        
        input1 = cv2.imread(input_path1)
        input1 = cv2.cvtColor(input1, cv2.COLOR_BGR2RGB)
        input1 = cv2.resize(input1, (self.resolution, self.resolution))
        input2 = cv2.imread(input_path2)
        input2 = cv2.cvtColor(input2, cv2.COLOR_BGR2RGB)
        input2 = cv2.resize(input2, (self.resolution, self.resolution))

        mask1 = cv2.imread(mask1_path, cv2.IMREAD_GRAYSCALE)
        mask1 = cv2.resize(mask1, (self.resolution, self.resolution))
        mask2 = cv2.imread(mask2_path, cv2.IMREAD_GRAYSCALE)
        mask2 = cv2.resize(mask2, (self.resolution, self.resolution))
        mask_or = cv2.bitwise_or(mask1, mask2)
        # mask_fill1 = cv2.bitwise_and(mask2, cv2.bitwise_not(mask1))
        # mask_fill1 = mask2

        # dilate for mask_fill1
        original_mask_fill1 = cv2.bitwise_and(mask2, cv2.bitwise_not(mask1))
        mask_fill1 = enhance_mask(
            original_mask_fill1, kernel_size=9, iterations=1, smooth=self.smooth)
        mask_fill1 = cv2.bitwise_and(mask_fill1, mask_or)
        
        # adjust brightness of input1 to input2
        adjusted_image = adjust_brightness(input1, input2)
        warp1 = apply_mask(input1, mask1, self.use_random_bg)

        if random_affine < 0.5:
            h, w = input1.shape[0], input1.shape[1]
            shift_x_pixels = random.randint(-5, 5)
            shift_y_pixels = random.randint(-5, 5)
            s = np.random.uniform(0.9, 1.1)
            M = np.float32([[1*s, 0, shift_x_pixels], [0, 1*s, shift_y_pixels]])
            aff_adjust_input = cv2.warpAffine(adjusted_image, M, (w, h))
            # aff_input1 = cv2.warpAffine(input1, M, (w, h))
            warp2 = apply_mask(aff_adjust_input, mask2, self.use_random_bg)
            # target_warp2 = apply_mask(aff_input1, mask2, self.use_random_bg)
        else:
            warp2 = apply_mask(adjusted_image, mask2, self.use_random_bg)
            # target_warp2 = apply_mask(input1, mask2, self.use_random_bg)
        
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

        # # Create mask (mask_fill1 and mask_fill2 mask concatenated)
        # input_mask = torch.cat([mask_fill1_tensor, mask_fill2_tensor], dim=2)

        # Create ground truth (input1 masked with mask_or)
        # ground_truth = input1_tensor * mask_or_tensor

        # Create target image (stitched and warp1 concatenated)
        target_image = torch.cat([ground_truth, warp2_tensor], dim=2)
        # target_image = torch.cat([ground_truth, target_warp2_tensor], dim=2)

        # # Create target image (stitched and stitched concatenated)
        # target_image = torch.cat([ground_truth, ground_truth], dim=2)

        return {
            "input_image": input_image,
            "input_mask": input_mask,
            "valid_mask": valid_mask,
            "target_image": target_image,
            "filename": filename
        }


def get_dataloader(config, is_train=True):
    """
    Create a dataloader for training or validation.

    Args:
        config: Configuration object
        is_train: Whether to create a training dataloader

    Returns:
        DataLoader: PyTorch DataLoader
    """
    dataset = InpaintingDataset(
        config.dataset_dir, config.resolution, config.smooth_mask_edges, config.use_random_bg)

    # Split dataset into train and validation
    if is_train:
        indices = list(range(int(len(dataset) * 0.9)))
    else:
        indices = list(range(int(len(dataset) * 0.9), len(dataset)))

    return DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        num_workers=4,
        sampler=torch.utils.data.SubsetRandomSampler(
            indices) if indices else None,
    )
