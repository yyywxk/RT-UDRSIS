#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   self_supervised_prepare.py
@Time    :   2025/04/11 10:04:37
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''


import cv2
import numpy as np
import os
import glob
import random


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


def apply_mask(image, mask):
    '''
    apply mask to image
    '''
    # ensure mask is binary
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # convert mask to 3 channels if needed
    if len(binary_mask.shape) == 2:
        binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    # normalize mask to range 0-1
    normalized_mask = binary_mask.astype(float) / 255.0

    # apply mask
    masked_image = (image.astype(float) * normalized_mask).astype(np.uint8)

    return masked_image


def process_images(aspect_ratio_threshold=5.0):
    '''
    main process function
    '''
    # define input and output directories
    input1_dir = '../../dataset/UDAIS-D+/training/input1/'
    input2_dir = '../../dataset/UDAIS-D+/training/input2/'
    mask1_dir = './Warp/UDAIS-D+/UDRSIS2/align/training/mask1/'
    mask2_dir = './Warp/UDAIS-D+/UDRSIS2/align/training/mask2/'

    output_base_dir = '../../dataset/UDAIS-D+-dif/training/'
    output_input1_dir = os.path.join(output_base_dir, 'input1')
    output_input2_dir = os.path.join(output_base_dir, 'input2')
    output_mask_fill1_dir = os.path.join(output_base_dir, 'mask_fill1')
    output_mask_fill2_dir = os.path.join(output_base_dir, 'mask_fill2')
    output_mask_or_dir = os.path.join(output_base_dir, 'mask_or')
    output_mask_and_dir = os.path.join(output_base_dir, 'mask_and')
    output_mask1_dir = os.path.join(output_base_dir, 'mask1')
    output_mask2_dir = os.path.join(output_base_dir, 'mask2')
    output_warp1_dir = os.path.join(output_base_dir, 'warp1')
    output_warp2_dir = os.path.join(output_base_dir, 'warp2')
    output_ave_fusion_dir = os.path.join(output_base_dir, 'ave_fusion')

    # create output directories if they don't exist
    for dir_path in [output_input1_dir, output_input2_dir, output_mask_fill1_dir, output_mask_fill2_dir, output_mask_or_dir, output_mask_and_dir, output_mask1_dir, output_mask2_dir, output_warp1_dir, output_warp2_dir, output_ave_fusion_dir]:
        os.makedirs(dir_path, exist_ok=True)

    # get all image files from input1
    input1_files = glob.glob(os.path.join(input1_dir, '*.*'))
    total_files = len(input1_files)
    print(f"Found {total_files} files to process")

    # initialize counters
    processed_count = 0
    skipped_count = 0

    for idx, input1_file in enumerate(input1_files):
        # display progress
        progress = (idx + 1) / total_files * 100
        print(f"Processing file {idx + 1}/{total_files} ({progress:.1f}%)...")

        # get filename without extension
        filename = os.path.basename(input1_file)
        base_name, ext = os.path.splitext(filename)

        # construct corresponding paths
        input2_file = os.path.join(input2_dir, filename)
        mask1_file = os.path.join(mask1_dir, filename)
        mask2_file = os.path.join(mask2_dir, filename)

        # check if all required files exist
        if not all(os.path.exists(f) for f in [input2_file, mask1_file, mask2_file]):
            print(f"Skipping {filename} - not all required files exist")
            skipped_count += 1
            continue

        # read images
        reference_image = cv2.imread(input1_file)
        target_image = cv2.imread(input2_file)
        mask1 = cv2.imread(mask1_file, cv2.IMREAD_GRAYSCALE)
        mask2 = cv2.imread(mask2_file, cv2.IMREAD_GRAYSCALE)

        if reference_image is None or target_image is None or mask1 is None or mask2 is None:
            print(f"Skipping {filename} - error reading files")
            continue

        # check aspect ratio of masks
        mask1_h, mask1_w = mask1.shape[:2]
        aspect_ratio = max(mask1_w / mask1_h, mask1_h / mask1_w)

        # set a threshold for aspect ratio
        if aspect_ratio > aspect_ratio_threshold:
            print(
                f"Skipping {filename} - mask aspect ratio too extreme (mask1: {aspect_ratio:.2f})")
            skipped_count += 1
            continue

        # resize masks to match reference image size
        h, w = reference_image.shape[:2]
        resized_mask1 = cv2.resize(
            mask1, (w, h), interpolation=cv2.INTER_NEAREST)
        resized_mask2 = cv2.resize(
            mask2, (w, h), interpolation=cv2.INTER_NEAREST)

        # combine masks
        mask_or = cv2.bitwise_or(resized_mask1, resized_mask2)
        mask_and = cv2.bitwise_and(resized_mask1, resized_mask2)
        mask_fill1 = cv2.bitwise_and(resized_mask2, cv2.bitwise_not(resized_mask1))
        mask_fill2 = cv2.bitwise_and(
            resized_mask1, cv2.bitwise_not(resized_mask2))

        # adjust brightness
        # adjusted_image = adjust_brightness(target_image, reference_image)
        adjusted_image = adjust_brightness(reference_image, target_image)

        # apply masks to create warped images
        warp1 = apply_mask(reference_image, resized_mask1)
        # warp2 = apply_mask(adjusted_image, resized_mask2)
        shift_x_pixels = random.randint(-3, 3)
        shift_y_pixels = random.randint(-3, 3)
        s = np.random.uniform(0.95, 1.05)
        M = np.float32([[1*s, 0, shift_x_pixels], [0, 1*s, shift_y_pixels]])
        affinput = cv2.warpAffine(adjusted_image, M, (w, h))
        warp2 = apply_mask(affinput, resized_mask2)

        # save output files
        cv2.imwrite(os.path.join(output_input1_dir, filename), reference_image)
        cv2.imwrite(os.path.join(output_input2_dir, filename), target_image)
        cv2.imwrite(os.path.join(output_mask_or_dir, filename), mask_or)
        cv2.imwrite(os.path.join(output_mask_and_dir, filename), mask_and)
        cv2.imwrite(os.path.join(output_mask_fill1_dir, filename), mask_fill1)
        cv2.imwrite(os.path.join(output_mask_fill2_dir, filename), mask_fill2)
        cv2.imwrite(os.path.join(output_mask1_dir, filename), resized_mask1)
        cv2.imwrite(os.path.join(output_mask2_dir, filename), resized_mask2)
        cv2.imwrite(os.path.join(output_warp1_dir, filename), warp1)
        cv2.imwrite(os.path.join(output_warp2_dir, filename), warp2)

        # calculate average fusion
        warp1_ = warp1.astype(np.float32)
        warp2_ = warp2.astype(np.float32)
        ave_fusion = warp1_ * (warp1_ / (warp1_ + warp2_ + 1e-6)) + \
            warp2_ * (warp2_ / (warp1_ + warp2_ + 1e-6))
        # save average fusion image
        cv2.imwrite(os.path.join(output_ave_fusion_dir, filename), ave_fusion)

        processed_count += 1
        print(f"Successfully processed {filename}")

    # print summary
    print("\nProcessing complete!")
    print(f"Total files: {total_files}")
    print(f"Successfully processed: {processed_count}")
    print(f"Skipped: {skipped_count}")


if __name__ == "__main__":
    process_images()

