#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   generate.py
@Time    :   2024/11/28 15:09:38
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

import os
from PIL import Image
import numpy as np
import math
from math import sin, cos, tan
import cv2
import random
from glob import glob
from tqdm import tqdm

import sys
from datetime import datetime

class Logger:
    """Redirect print output to both console and file"""
    def __init__(self, log_file=None):
        self.terminal = sys.stdout
        if log_file is None:
            # Auto generate log file name with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = f'illumination_log_{timestamp}.txt'
        self.log = open(log_file, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Immediately write to file

    def flush(self):
        pass

'''
Step 1: Filter images without black regions
'''
def has_black_border(image_path, threshold=0):
    """
    Check if there are pure black invalid regions near the four borders of the image.
    :param image_path: Image path
    :param border_width: Border width (default is 10)
    :param threshold: Black pixel threshold (default is 0)
    :return: Return True if pure black border exists, otherwise return False
    """
    with Image.open(image_path) as img:
        width, height = img.size
        gray_img = img.convert('L')
        pixels = list(gray_img.getdata())

        # Check top border
        if sum(pixels[x] for x in range(width)) <= threshold:
            print('Top black region!')
            return True

        # Check bottom border
        if sum(pixels[x] for x in range((height - 1) * width, height * width)) <= threshold:
            print('Bottom black region!')
            return True

        # Check left border
        if sum(pixels[y * width] for y in range(height)) <= threshold:
            print('Left black region!')
            return True

        # Check right border
        if sum(pixels[(y + 1) * width - 1] for y in range(height)) <= threshold:
            print('Right black region!')
            return True

    return False


def filter_images_without_black_regions(source_dir, target_dir):
    """
    Filter images without pure black invalid regions and save them to the target directory.
    :param source_dir: Source directory path
    :param target_dir: Target directory path
    """
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    for filename in os.listdir(source_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            image_path = os.path.join(source_dir, filename)
            if not has_black_border(image_path):
                target_image_path = os.path.join(target_dir, filename)
                with Image.open(image_path) as img:
                    img.save(target_image_path)
                print(f"Saved {filename} to {target_dir}")
            else:
                print(f"Skipped {filename} due to black regions")


def step1():
    # input_directory = '../../dataset0/2021LoveDA/val'
    input_directory = '../../dataset0/2021LoveDA/train'
    output_directory = input_directory + '_1'
    filter_images_without_black_regions(input_directory, output_directory)


'''
Step 2: Fly distortion and base distortion
'''
def DeflectionDistortion(image, k_d=0.4):
    rows, cols, _ = image.shape
    select = np.random.uniform(0, 1)
    k_d0 = np.random.uniform(k_d / 2, k_d) * np.random.choice([-1, 1])
    print(f'     Deflection Distortion: k_d0 = {k_d0:.4f}')

    # Create coordinate matrices
    y, x = np.mgrid[0:rows, 0:cols]

    if select <= 0.5:
        print('         x axis')
        # Vectorized x-axis deflection
        x_new = (x + cols/2) * (cols - k_d0 * (rows/2 - y)) / cols - cols/2
        y_new = y
    else:
        print('         y axis')
        # Vectorized y-axis deflection
        x_new = x
        y_new = (y + rows/2) * (rows - k_d0 * (cols/2 - x)) / rows - rows/2

    # Clip coordinates to valid range
    x_new = np.clip(x_new, 0, cols-1)
    y_new = np.clip(y_new, 0, rows-1)

    # Get integer and fractional parts for interpolation
    x0 = np.floor(x_new).astype(int)
    y0 = np.floor(y_new).astype(int)
    x1 = np.minimum(x0 + 1, cols-1)
    y1 = np.minimum(y0 + 1, rows-1)

    # Get fractional parts
    x_frac = x_new - x0
    y_frac = y_new - y0

    # Expand dimensions for broadcasting
    x_frac = x_frac[..., np.newaxis]
    y_frac = y_frac[..., np.newaxis]

    # Bilinear interpolation
    wa = (1-x_frac) * (1-y_frac)
    wb = x_frac * (1-y_frac)
    wc = (1-x_frac) * y_frac
    wd = x_frac * y_frac

    # Apply interpolation
    dst = (wa * image[y0, x0] + 
           wb * image[y0, x1] + 
           wc * image[y1, x0] + 
           wd * image[y1, x1])

    return np.uint8(dst)


def BendingDistortion(image, x_b=50):
    rows, cols, _ = image.shape
    select = np.random.uniform(0, 1)
    x_b0 = np.random.randint(x_b - 20, x_b) * np.random.choice([-1, 1])
    print(f'     Bending Distortion: x_b0 = {x_b0}')

    # Create coordinate matrices
    y, x = np.mgrid[0:rows, 0:cols]

    # Convert image to int16 to prevent overflow
    image = np.int16(image)

    if select <= 0.5:
        print('         x axis')
        # Vectorized x-axis bending
        x_new = x - np.sqrt(y + rows/2) + x_b0
        y_new = y
    else:
        print('         y axis') 
        # Vectorized y-axis bending
        x_new = x
        y_new = y - np.sqrt(x + cols/2) + x_b0

    # Clip coordinates to valid range
    x_new = np.clip(x_new, 0, cols-1)
    y_new = np.clip(y_new, 0, rows-1)

    # Get integer and fractional parts for interpolation
    x0 = np.floor(x_new).astype(int)
    y0 = np.floor(y_new).astype(int)
    x1 = np.minimum(x0 + 1, cols-1)
    y1 = np.minimum(y0 + 1, rows-1)

    # Get fractional parts
    x_frac = x_new - x0
    y_frac = y_new - y0

    # Expand dimensions for broadcasting
    x_frac = x_frac[..., np.newaxis]
    y_frac = y_frac[..., np.newaxis]

    # Bilinear interpolation weights
    wa = (1-x_frac) * (1-y_frac)
    wb = x_frac * (1-y_frac)
    wc = (1-x_frac) * y_frac
    wd = x_frac * y_frac

    # Apply interpolation
    dst = (wa * image[y0, x0] + 
           wb * image[y0, x1] + 
           wc * image[y1, x0] + 
           wd * image[y1, x1])

    return np.uint8(dst)


def RadialDistortion(image, k1_=2e-8, k2_=2e-12):
    rows, cols, _ = image.shape
    center_x = cols / 2
    center_y = rows / 2
    dst = np.zeros(image.shape)
    image_ = np.int16(image)  # Convert to int16 to prevent overflow
    k1 = np.random.uniform(k1_ * 0.9, k1_ * 1.1)
    k2 = np.random.uniform(k2_ * 0.9, k2_ * 1.1)
    print(f'     Radial Distortion: k1 = {k1:.4e}, k2 = {k2:.4e}')

    # Create grid coordinates
    
    # Calculate distance to center point
    x_c = x - center_x
    y_c = y - center_y
    r = np.sqrt(x_c**2 + y_c**2)
    
    # Calculate radial distortion
    distortion = 1 + k1 * r**2 + k2 * r**4
    
    # Calculate source image coordinates
    x_source = x_c * distortion + center_x
    y_source = y_c * distortion + center_y
    
    # Bilinear interpolation
    x0 = np.floor(x_source).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y_source).astype(int)
    y1 = y0 + 1
    
    # Ensure coordinates are within image bounds
    x0 = np.clip(x0, 0, cols-1)
    x1 = np.clip(x1, 0, cols-1)
    y0 = np.clip(y0, 0, rows-1)
    y1 = np.clip(y1, 0, rows-1)
    
    # Calculate interpolation weights
    wa = (x1-x_source) * (y1-y_source)
    wb = (x_source-x0) * (y1-y_source)
    wc = (x1-x_source) * (y_source-y0)
    wd = (x_source-x0) * (y_source-y0)
    
    # Perform interpolation
    dst = (wa[:,:,np.newaxis] * image_[y0,x0] + 
           wb[:,:,np.newaxis] * image_[y0,x1] + 
           wc[:,:,np.newaxis] * image_[y1,x0] + 
           wd[:,:,np.newaxis] * image_[y1,x1])
    
    return np.uint8(np.clip(dst, 0, 255))


def PerspectiveDistortion(image, scale_=0.1):
    rows, cols, _ = image.shape
    pts1 = np.float32([[0,0], [cols - 1, 0], [0, rows -1], [cols-1,rows-1]])
    scale = np.random.uniform(scale_ - 0.05, scale_ + 0.05)
    print(f'     Perspective Distortion: scale = {scale:.4f}')
    
    # Randomly perturb the four corner positions
    rand_pts = np.random.rand(4,2) * scale * min(rows, cols)
    pts2 = pts1 + rand_pts
    
    # Calculate perspective transformation matrix
    M = cv2.getPerspectiveTransform(pts1, np.float32(pts2))
    dst = cv2.warpPerspective(image, M, (cols, rows))
    
    return dst


def WaveDistortion(image, amplitude_=10, frequency_=0.002):
    rows, cols, _ = image.shape
    amplitude = np.random.uniform(amplitude_ - 5, amplitude_ + 5)
    frequency = np.random.uniform(-frequency_, frequency_)
    print(f'     Wave Distortion: amplitude = {amplitude:.4f}, frequency = {frequency:.4f}')
    # Randomly choose horizontal or vertical direction
    direction = np.random.choice(['horizontal', 'vertical'])
    
    # Create grid coordinates
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    
    if direction == 'horizontal':
        print('         horizontal')
        # Horizontal wave distortion
        offset = amplitude * np.sin(2 * np.pi * frequency * y)
        x_new = x + offset
        y_new = y
    else:
        print('         vertical')
        # Vertical wave distortion
        offset = amplitude * np.sin(2 * np.pi * frequency * x)
        x_new = x
        y_new = y + offset
    
    # Four adjacent points for bilinear interpolation
    x0 = np.floor(x_new).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y_new).astype(int)
    y1 = y0 + 1
    
    # Ensure coordinates are within image bounds
    x0 = np.clip(x0, 0, cols-1)
    x1 = np.clip(x1, 0, cols-1)
    y0 = np.clip(y0, 0, rows-1)
    y1 = np.clip(y1, 0, rows-1)
    
    # Calculate interpolation weights
    wa = (x1-x_new) * (y1-y_new)
    wb = (x_new-x0) * (y1-y_new)
    wc = (x1-x_new) * (y_new-y0)
    wd = (x_new-x0) * (y_new-y0)
    
    # Perform interpolation
    dst = (wa[:,:,np.newaxis] * image[y0,x0] + 
           wb[:,:,np.newaxis] * image[y0,x1] + 
           wc[:,:,np.newaxis] * image[y1,x0] + 
           wd[:,:,np.newaxis] * image[y1,x1])
    
    return np.uint8(np.clip(dst, 0, 255))


def ComplexDistortion(image):
    # print(' Complex Distortion')
    # Randomly select and combine multiple distortions
    distortions = [
        DeflectionDistortion,
        BendingDistortion,
        RadialDistortion,
        PerspectiveDistortion,
        WaveDistortion,
    ]

    # Set probability distribution for different numbers of distortions
    # Probabilities are: 2 distortions:40%, 3 distortions:30%, 4 distortions:20%, 5 distortions:10%
    n_distortions = np.random.choice(
        [2, 3, 4, 5],
        # p=[0.4, 0.3, 0.2, 0.1]
        p=[0.3, 0.4, 0.2, 0.1]
    )

    # Randomly shuffle the distortion function list
    np.random.shuffle(distortions)

    # Take the first n_distortions from the shuffled list
    selected_distortions = distortions[:n_distortions]

    # Randomly sort each selected distortion function again
    selected_distortions = list(selected_distortions)  # Convert to list to support shuffle
    random.shuffle(selected_distortions)

    result = image.copy()
    print(f" Complex Distortion sequence ({n_distortions} distortions):")
    for i, distortion in enumerate(selected_distortions):
        print(f"  {i+1}. {distortion.__name__}")
        result = distortion(result)

    return result


def random_distortion(image):
    # select = random.random()
    # # select = 0.55
    # if select <= 0.05:
    #     return DeflectionDistortion(image)
    # elif select <= 0.10:
    #     return BendingDistortion(image)
    # elif select <= 0.15:
    #     return RadialDistortion(image)
    # elif select <= 0.20:
    #     return PerspectiveDistortion(image)
    # elif select <= 0.25:
    #     return WaveDistortion(image)
    # else:
    #     return ComplexDistortion(image)
    return ComplexDistortion(image)


def G_transform(psi=0, theta=0, gama=0):
    G = np.zeros((3, 3))
    G[0][0] = cos(theta) * cos(psi)
    G[0][1] = -sin(theta) * cos(psi) * cos(gama) + sin(psi) * sin(gama)
    G[0][2] = sin(theta) * cos(psi) * sin(gama) + sin(psi) * cos(gama)
    G[1][0] = sin(theta)
    G[1][1] = cos(theta) * cos(gama)
    G[1][2] = -cos(theta) * sin(gama)
    G[2][0] = -cos(theta) * sin(psi)
    G[2][1] = sin(theta) * sin(psi) * cos(gama) + cos(psi) * sin(gama)
    G[2][2] = -sin(theta) * sin(psi) * sin(gama) + cos(psi) * cos(gama)

    return G


class FlyDistortion():
    def __init__(self, img, alpha_w=45, alpha_h=45, h=256, x0=None, z0=None):

        self.img = img
        self.rows, self.cols, self.channels = img.shape
        self.alpha_w = alpha_w * np.pi / 180
        self.alpha_h = alpha_h * np.pi / 180
        self.h = h
        if x0 == None:
            x0 = round(self.cols / 2)
        if z0 == None:
            z0 = round(self.rows / 2)
        self.x0 = x0
        self.z0 = z0
        self.nSize_w = 2 * round(h * tan(self.alpha_w))
        self.nSize_h = 2 * round(h * tan(self.alpha_h))
        self.Axz = [x0 + self.nSize_w / 2, z0 - self.nSize_h / 2]
        self.Bxz = [x0 - self.nSize_w / 2, z0 - self.nSize_h / 2]
        self.Cxz = [x0 - self.nSize_w / 2, z0 + self.nSize_h / 2]
        self.Dxz = [x0 + self.nSize_w / 2, z0 + self.nSize_h / 2]
        if x0 - self.nSize_w / 2 < 0 or x0 + self.nSize_w / 2 > self.cols or \
                z0 - self.nSize_h / 2 < 0 or z0 + self.nSize_h / 2 > self.rows:
            raise Exception('Please reselect the center position')

    def getTimeImage(self, h_new=256, psi=0, theta=0, gama=0):
        G = G_transform(psi=psi * np.pi / 180, theta=theta *
                        np.pi / 180, gama=gama * np.pi / 180)
        o1 = np.asarray([[self.x0], [self.h], [self.z0]])
        A1 = np.asarray([[self.nSize_w / 2], [-h_new], [-self.nSize_h / 2]])
        B1 = np.asarray([[-self.nSize_w / 2], [-h_new], [-self.nSize_h / 2]])
        C1 = np.asarray([[-self.nSize_w / 2], [-h_new], [self.nSize_h / 2]])
        D1 = np.asarray([[self.nSize_w / 2], [-h_new], [self.nSize_h / 2]])

        A_new = np.matmul(G, A1) + o1
        B_new = np.matmul(G, B1) + o1
        C_new = np.matmul(G, C1) + o1
        D_new = np.matmul(G, D1) + o1

        def getXoZ(new):
            xa, ya, za = [new[i] for i in range(3)]
            x0, y0, z0 = [o1[i] for i in range(3)]
            x = xa - (x0 - xa) * ya / (y0 - ya)
            z = za - (z0 - za) * ya / (y0 - ya)
            return [x, z]

        p00 = [self.Axz, self.Bxz, self.Cxz, self.Dxz]
        p1 = np.float32(p00)
        p2 = np.float32([getXoZ(A_new), getXoZ(B_new),
                        getXoZ(C_new), getXoZ(D_new)])

        M = cv2.getPerspectiveTransform(p1, p2)
        dst = cv2.warpPerspective(self.img, M, (self.cols, self.rows))
        dst1 = dst[int(self.z0 - self.nSize_h / 2):int(self.z0 + self.nSize_h / 2),
                   int(self.x0 - self.nSize_w / 2):int(self.x0 + self.nSize_w / 2)]
        return dst1


def random_brightness_contrast(image):
    # Generate random values for brightness and contrast
    brightness = np.random.randint(-30, 30)
    # Contrast factor between 0.7 and 1.3
    contrast = np.random.uniform(0.7, 1.3)

    # Adjust contrast using convertScaleAbs
    adjusted_image = cv2.convertScaleAbs(
        image, alpha=contrast, beta=brightness)

    return adjusted_image


def create_cloud_shadow(image_shape, num_clouds=3):
    """Create realistic cloud shadow mask with multiple gaussian blobs
    
    Simulates:
    - Moving cloud shadows on the ground
    - Variable cloud sizes and shapes
    - Soft shadow edges
    - Different shadow intensities
    
    Args:
        image_shape: Tuple of (height, width)
        num_clouds: Number of cloud shadows to generate
    Returns:
        Shadow mask array with values between 0.7-1.0
    """
    rows, cols = image_shape[:2]
    shadow_mask = np.ones((rows, cols))
    
    for _ in range(num_clouds):
        # Random cloud center and parameters
        cx = np.random.randint(0, cols)
        cy = np.random.randint(0, rows)
        sigma_x = np.random.randint(50, max(100, cols//4))
        sigma_y = np.random.randint(50, max(100, rows//4))
        intensity = np.random.uniform(0.2, 0.4)
        
        # Generate gaussian cloud shadow
        x = np.arange(0, cols)
        y = np.arange(0, rows)
        X, Y = np.meshgrid(x, y)
        gaussian = intensity * np.exp(
            -((X - cx)**2 / (2 * sigma_x**2) + 
              (Y - cy)**2 / (2 * sigma_y**2))
        )
        shadow_mask -= gaussian
    
    return np.clip(shadow_mask, 0.7, 1.0)


def create_terrain_shading(image_shape):
    """Simulate terrain-induced shading effects
    
    Simulates:
    - Hillside shadows
    - Valley darkening
    - Ridge illumination
    - Slope aspect effects (north/south facing)
    - Multiple overlapping terrain features
    
    Args:
        image_shape: Tuple of (height, width)
    Returns:
        Terrain shading mask with values between 0.7-1.0
    """
    rows, cols = image_shape[:2]
    terrain_mask = np.ones((rows, cols))
    
    # Generate random terrain-like gradients
    num_gradients = np.random.randint(2, 4)
    for _ in range(num_gradients):
        # Random gradient direction and intensity
        angle = np.random.randint(0, 360)
        intensity = np.random.uniform(0.1, 0.3)
        
        # Create directional gradient
        x = np.linspace(-1, 1, cols)
        y = np.linspace(-1, 1, rows)
        X, Y = np.meshgrid(x, y)
        gradient = X * np.cos(np.radians(angle)) + Y * np.sin(np.radians(angle))
        gradient = (gradient + 1) / 2  # Normalize to 0-1
        
        terrain_mask *= (1 - intensity * gradient)
    
    return np.clip(terrain_mask, 0.7, 1.0)


def create_vignetting(image_shape, intensity=0.2):
    """Simulate optical vignetting and edge darkening effects
    
    Simulates:
    - Natural light falloff at image edges
    - Optical system limitations
    - Cos-4th law of illumination
    - Sensor edge response
    
    Args:
        image_shape: Tuple of (height, width)
        intensity: Strength of vignetting effect (0.0-1.0)
    Returns:
        Vignetting mask with values between 0.8-1.0
    """
    rows, cols = image_shape[:2]
    center_x = cols / 2
    center_y = rows / 2
    
    x = np.arange(0, cols)
    y = np.arange(0, rows)
    X, Y = np.meshgrid(x, y)
    
    # Calculate distance from center
    dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    
    # Create vignette mask
    vignette = 1 - intensity * (dist / max_dist)**2
    return np.clip(vignette, 0.8, 1.0)


def create_sensor_variation(image_shape):
    """Simulate sensor response variations across the image
    
    Simulates:
    - Pixel response non-uniformity (PRNU)
    - Fixed pattern noise (FPN)
    - Dark signal non-uniformity (DSNU)
    - Column/row noise patterns
    - Temperature-induced variations
    - Manufacturing defects
    
    Key characteristics:
    - Subtle variations (±10% max)
    - Mix of random and structured patterns
    - Spatial correlation in noise
    - Row/column correlation from readout circuits
    
    Args:
        image_shape: Tuple of (height, width)
    Returns:
        Sensor variation mask with values between 0.95-1.05
    """
    rows, cols = image_shape[:2]
    
    # 1. Base random variation (PRNU)
    pattern = np.random.normal(1.0, 0.02, (rows, cols))
    
    # 2. Row-wise variation (readout circuit effects)
    row_pattern = np.random.normal(0, 0.015, rows)
    pattern += np.tile(row_pattern[:, np.newaxis], (1, cols))
    
    # 3. Column-wise variation (sensor column defects)
    col_pattern = np.random.normal(0, 0.015, cols)
    pattern += np.tile(col_pattern, (rows, 1))
    
    # 4. Low frequency variation (temperature gradients)
    x = np.linspace(0, 2*np.pi, cols)
    y = np.linspace(0, 2*np.pi, rows)
    X, Y = np.meshgrid(x, y)
    
    # Multiple subtle wave patterns
    waves = (
        0.03 * np.sin(X/2) + 
        0.03 * np.cos(Y/2) + 
        0.015 * np.sin((X+Y)/3)
    )
    pattern += waves
    
    # 5. Local clusters (manufacturing variations)
    num_clusters = np.random.randint(4, 8)
    for _ in range(num_clusters):
        cx = np.random.randint(0, cols)
        cy = np.random.randint(0, rows)
        sigma = np.random.uniform(30, 80)
        amplitude = np.random.uniform(-0.03, 0.03)
        
        # Create gaussian cluster
        x = np.arange(0, cols)
        y = np.arange(0, rows)
        X, Y = np.meshgrid(x, y)
        cluster = amplitude * np.exp(
            -((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2)
        )
        pattern += cluster
    
    # Ensure reasonable range (0.92-1.08 = ±8% variation)
    pattern = np.clip(pattern, 0.92, 1.08)
    
    return pattern


def random_illumination_adjustment(image):
    """Simulate comprehensive illumination variations in remote sensing images
    
    Combines multiple effects to simulate real-world conditions:
    1. Global Adjustments:
       - Overall scene brightness
       - Image contrast
       - Dynamic range variations
    
    2. Color Temperature:
       - Different sunlight conditions
       - Time of day variations
       - Seasonal color changes
    
    3. Cloud Shadows:
       - Moving cloud patterns
       - Shadow softness
       - Multiple overlapping shadows
    
    4. Terrain Effects:
       - Topographic shading
       - Valley darkening
       - Slope illumination
    
    5. Optical Effects:
       - Lens vignetting
       - Edge darkening
       - Optical system limitations
    
    6. Sensor Characteristics:
       - Response non-uniformity
       - Fixed pattern variations
       - Hardware limitations
    
    7. Atmospheric Effects:
       - Haze and scatter
       - Atmospheric absorption
       - Air quality variations
    
    Args:
        image: Input image array (BGR format)
    Returns:
        Adjusted image with combined illumination effects
    """
    
    effects = {
        'global_adjust': 0.9,    # Basic brightness/contrast
        'color_temp': 0.6,       # Color temperature changes
        'cloud_shadow': 0.5,     # Cloud shadows
        'terrain': 0.4,          # Terrain-induced shading
        'vignetting': 0.3,       # Optical vignetting
        'sensor': 0.3,           # Sensor response variation
        'atmosphere': 0.4        # Atmospheric effects
    }
    
    adjusted = image.copy()
    
    # 1. Global brightness and contrast adjustment
    if np.random.random() < effects['global_adjust']:
        brightness = np.random.randint(-30, 30)
        contrast = np.random.uniform(0.7, 1.3)
        adjusted = cv2.convertScaleAbs(adjusted, alpha=contrast, beta=brightness)
        print(f"    Applied global adjustment: brightness={brightness}, contrast={contrast:.2f}")
    
    # 2. Color temperature adjustment  (simulating different daylight conditions)
    if np.random.random() < effects['color_temp']:
        temp_adjustment = np.random.uniform(0.8, 1.2)
        b, g, r = cv2.split(adjusted)
        b = np.clip(b * temp_adjustment, 0, 255).astype(np.uint8)
        r = np.clip(r * (2 - temp_adjustment), 0, 255).astype(np.uint8)
        adjusted = cv2.merge([b, g, r])
        print(f"    Applied color temperature: adjustment={temp_adjustment:.2f}")
    
    # 3. Cloud shadow effects  (simulating cloud shadows)
    if np.random.random() < effects['cloud_shadow']:
        num_clouds = np.random.randint(2, 5)
        shadow_mask = create_cloud_shadow(adjusted.shape, num_clouds)
        shadow_mask = np.expand_dims(shadow_mask, axis=2)
        shadow_mask = np.repeat(shadow_mask, 3, axis=2)
        adjusted = (adjusted * shadow_mask).astype(np.uint8)
        print(f"    Applied cloud shadows: {num_clouds} clouds")
    
    # 4. Terrain-induced shading
    if np.random.random() < effects['terrain']:
        terrain_mask = create_terrain_shading(adjusted.shape)
        terrain_mask = np.expand_dims(terrain_mask, axis=2)
        terrain_mask = np.repeat(terrain_mask, 3, axis=2)
        adjusted = (adjusted * terrain_mask).astype(np.uint8)
        print(" Applied terrain shading")
    
    # 5. Vignetting effect
    if np.random.random() < effects['vignetting']:
        intensity = np.random.uniform(0.1, 0.3)
        vignette_mask = create_vignetting(adjusted.shape, intensity)
        vignette_mask = np.expand_dims(vignette_mask, axis=2)
        vignette_mask = np.repeat(vignette_mask, 3, axis=2)
        adjusted = (adjusted * vignette_mask).astype(np.uint8)
        print(f"    Applied vignetting: intensity={intensity:.2f}")
    
    # 6. Sensor response variation
    if np.random.random() < effects['sensor']:
        # Create independent variation for each channel
        r_mask = create_sensor_variation(adjusted.shape)
        g_mask = create_sensor_variation(adjusted.shape)
        b_mask = create_sensor_variation(adjusted.shape)
        
        # Split channels
        b, g, r = cv2.split(adjusted)
        
        # Apply masks with reduced intensity
        r = np.clip(r * r_mask, 0, 255).astype(np.uint8)
        g = np.clip(g * g_mask, 0, 255).astype(np.uint8)
        b = np.clip(b * b_mask, 0, 255).astype(np.uint8)
        
        # Merge channels
        adjusted = cv2.merge([b, g, r])
        print(" Applied sensor variation")
    
    # 7. Atmospheric effects
    if np.random.random() < effects['atmosphere']:
        atmosphere = np.random.uniform(0.8, 1.0)
        scatter = np.ones_like(adjusted) * 255
        adjusted = adjusted * atmosphere + scatter * (1 - atmosphere)
        adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
        print(f"    Applied atmospheric effect: intensity={atmosphere:.2f}")
    
    return adjusted


def random_noise_and_blur(img, p_noise=0.1, p_blur=0.1):
    """Add random noise and blur"""
    image = img.copy()
    # Gaussian noise

    def add_gauss(image, p_noise):
        if random.random() < p_noise:
            # Set mean and variance of Gaussian distribution
            mean = 0
            # Set standard deviation of Gaussian distribution
            sigma = np.random.randint(1, 5)
            gauss = np.random.normal(mean, sigma, image.shape)
            noisy_img = image + gauss
            image = np.clip(noisy_img, a_min=0, a_max=255)
            print(f' add noise {sigma}')
        return image

    # Random blur
    def blur(image, p_blur):
        if random.random() < p_blur:
            # kernel_size = random.choice([3, 5])
            kernel_size = 3
            image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            print(f' blur {kernel_size}')
        return image

    # if random.random() < 0.8:
    #     image = blur(image, p_blur)
    #     image = add_gauss(image, p_noise)
    # else:
    #     image = add_gauss(image, p_noise)
    #     image = blur(image, p_blur)

    image = add_gauss(image, p_noise)
    image = blur(image, p_blur)

    return image


def random_crop_with_overlap(image_path, crop_size=(512, 512), region=((276, 276), (748, 748)), overlap_ratio_lower=0.4, overlap_ratio_upper=0.6, color_jitter=False):
    """
    Randomly select two center points in the specified region of the image and crop images of the same size,
    ensuring that these two cropped regions have the specified overlap ratio.

    :param image_path: Path to the input image
    :param crop_size: Size of the cropped image, format as (width, height)
    :param region: Coordinates of the top-left and bottom-right corners of the specified region, format as ((left, top), (right, bottom))
    :param overlap_ratio: Overlap ratio of the two cropped regions, value range is 0 to 1
    :return: Two cropped images
    """
    # Read image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Unable to read image file {image_path}")

    # Get image height and width
    img_height, img_width = image.shape[:2]
    print("Image size:", img_height, img_width)

    # Deconstruct region parameters
    left, top = region[0]
    right, bottom = region[1]

    # Ensure region is within image bounds
    if not (0 <= left < right <= img_width and 0 <= top < bottom <= img_height):
        raise ValueError("Specified region exceeds image bounds")

    # Randomly select the first center point
    center_x1 = np.random.randint(left, right)
    center_y1 = np.random.randint(top, bottom)

    half_width = crop_size[0] // 2
    half_height = crop_size[1] // 2

    # Calculate boundaries of the two cropped regions
    x_start1 = center_x1 - half_width
    y_start1 = center_y1 - half_height
    x_end1 = x_start1 + crop_size[0]
    y_end1 = y_start1 + crop_size[1]

    print('crop1 center:', center_x1, center_y1)
    print('crop1:', x_start1, x_end1, y_start1, y_end1)
    base1_ = image[y_start1:y_end1, x_start1:x_end1]

    # Flight attitude distortion
    print('input1:')
    count = 0
    while count < 100:
        image1 = random_distortion(image)
        fly = FlyDistortion(image1, x0=center_x1, z0=center_y1, h=256)
        # Height
        h_new = 256 + np.random.choice([-1, 1]) * \
            np.random.randint(50, 800) * 0.1
        # Yaw angle >0 represents counterclockwise
        psi = np.random.randint(-150, 150) * 0.1
        # Pitch angle
        theta = np.random.randint(-60, 60) * 0.1
        # Roll angle
        gama = np.random.randint(-60, 60) * 0.1

        base1 = fly.getTimeImage(h_new, psi, theta, gama)

        if check_image_black_corners(base1):
            count += 1
            print(
                f'image black corners are found, random_distortion count: {count}')
        else:
            print("No image black corners")
            break
    if color_jitter:
        print(' Random_illumination_adjustment')
        base1 = random_illumination_adjustment(base1)

    base1 = random_noise_and_blur(base1)

    print('-------  input1 finished ---------\n')
    print('input2:')

    # Calculate the range of the second center point, ensuring the two cropped regions have the specified overlap ratio
    def random_select_another_image(center_x1, center_y1, overlap_ratio_lower=0.4, overlap_ratio_upper=0.6, max_attempts=50):
        if center_x1 <= (img_width // 2):
            center_x2_min = center_x1 + \
                int(crop_size[0] * (1 - overlap_ratio_upper))
            center_x2_max = center_x1 + \
                int(crop_size[0] * (1 - overlap_ratio_lower))
            if center_y1 <= (img_height // 2):
                center_y2_min = center_y1 + \
                    int(crop_size[1] * (1 - overlap_ratio_upper))
                center_y2_max = center_y1 + \
                    int(crop_size[1] * (1 - overlap_ratio_lower))
            else:
                center_y2_min = center_y1 - \
                    int(crop_size[1] * (1 - overlap_ratio_lower))
                center_y2_max = center_y1 - \
                    int(crop_size[1] * (1 - overlap_ratio_upper))
        else:
            center_x2_min = center_x1 - \
                int(crop_size[0] * (1 - overlap_ratio_lower))
            center_x2_max = center_x1 - \
                int(crop_size[0] * (1 - overlap_ratio_upper))
            if center_y1 <= (img_height // 2):
                center_y2_min = center_y1 + \
                    int(crop_size[1] * (1 - overlap_ratio_upper))
                center_y2_max = center_y1 + \
                    int(crop_size[1] * (1 - overlap_ratio_lower))
            else:
                center_y2_min = center_y1 - \
                    int(crop_size[1] * (1 - overlap_ratio_lower))
                center_y2_max = center_y1 - \
                    int(crop_size[1] * (1 - overlap_ratio_upper))

        for _ in range(max_attempts):
            # Randomly select the second center point
            center_x2 = np.random.randint(center_x2_min, center_x2_max)
            center_y2 = np.random.randint(center_y2_min, center_y2_max)

            x_start2 = center_x2 - half_width
            y_start2 = center_y2 - half_height
            x_end2 = x_start2 + crop_size[0]
            y_end2 = y_start2 + crop_size[1]

            print('crop2 center:', center_x2, center_y2)
            print('crop2:', x_start2, x_end2, y_start2, y_end2)

            # Check if the second cropped region is within image boundaries
            if 0 <= x_start2 < x_end2 <= (img_width - 1) and 0 <= y_start2 < y_end2 <= (img_height - 1):
                return center_x2, center_y2

        # If no suitable position is found after multiple attempts
        raise ValueError(f"Unable to find suitable second crop position after {max_attempts} attempts")

    # x_start2, x_end2, y_start2, y_end2 = random_select_another_image(
    #     center_x1, center_y1, math.sqrt(overlap_ratio_lower), math.sqrt(overlap_ratio_upper))
    center_x2, center_y2 = random_select_another_image(
        center_x1, center_y1, math.sqrt(overlap_ratio_lower), math.sqrt(overlap_ratio_upper))

    # Crop image
    count = 0
    while count < 100:
        image2 = random_distortion(image)
        fly = FlyDistortion(image2, x0=center_x2, z0=center_y2, h=256)
        # Height
        if h_new < 256:
            h_new = np.random.randint(2660, 3000) * 0.1
        else:
            h_new = np.random.randint(2000, 2500) * 0.1
        # Yaw angle >0 represents counterclockwise
        if psi < 0:
            psi = np.random.randint(20, 150) * 0.1
        else:
            psi = np.random.randint(-150, -20) * 0.1
        # Pitch angle
        if theta < 0:
            theta = np.random.randint(20, 60) * 0.1
        else:
            theta = np.random.randint(-60, -20) * 0.1
        # Roll angle
        if gama < 0:
            gama = np.random.randint(20, 60) * 0.1
        else:
            gama = np.random.randint(-60, -20) * 0.1

        base2 = fly.getTimeImage(h_new, psi, theta, gama)
        if check_image_black_corners(base2):
            count += 1
            print(
                f'image black corners are found, random_distortion count: {count}')
        else:
            print("No image black corners")
            break
    if color_jitter:
        print(' Random_illumination_adjustment')
        base2 = random_illumination_adjustment(base2)

    base2 = random_noise_and_blur(base2)

    # base2 = image[y_start2:y_end2, x_start2:x_end2]
    print('-------  input2 finished ---------\n')

    return base1_, base1, base2


def process_images_with_overlap(input_folder, output_folder, color_jitter=False):
    """
    Process all images in the input folder and save the cropped images to input1 and input2 subdirectories in the output folder.

    :param input_folder: Input folder path
    :param output_folder: Output folder path
    """
    # Set overlap ratio thresholds
    overlap0, overlap1, overlap2, overlap3 = 0.30, 0.50, 0.70, 0.90
    num_1, num_2, num_3 = 1, 1, 1

    # Create output folder and its subdirectories
    os.makedirs(os.path.join(output_folder, "input0"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "input1"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "input2"), exist_ok=True)

    # Get all image file paths in the input folder
    image_files = glob(os.path.join(input_folder, "*.jpg")) + \
        glob(os.path.join(input_folder, "*.png"))

    # Create log file with folder name
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'illumination_log_{os.path.basename(input_folder)}_{timestamp}.txt'
    
    with open(log_file, 'w', encoding='utf-8') as f:
        # Temporarily redirect stdout
        old_stdout = sys.stdout
        sys.stdout = Logger(log_file)

        try:
            for idx, image_path in enumerate(image_files):
                try:
                    base_name = os.path.basename(image_path).split('.')[0]
                    print(f"\n===>Processing {idx+1}|{len(image_files)}: {image_path}")
                    # Perform random cropping
                    # overlap ratio<60%
                    print(f"Low overlap ratio")
                    for i in range(num_1):
                        cropped_image0, cropped_image1, cropped_image2 = random_crop_with_overlap(
                            image_path, overlap_ratio_lower=overlap0,
                            overlap_ratio_upper=overlap1, color_jitter=color_jitter)

                        # Build output file names
                        output_path0 = os.path.join(
                            output_folder, "input0", f"{base_name}_o1" + str(i+1) + ".png")
                        output_path1 = os.path.join(
                            output_folder, "input1", f"{base_name}_o1" + str(i+1) + ".png")
                        output_path2 = os.path.join(
                            output_folder, "input2", f"{base_name}_o1" + str(i+1) + ".png")

                        # Save cropped images
                        cv2.imwrite(output_path0, cropped_image0)
                        if_exchange = random.randint(0, 1)
                        if if_exchange == 0:
                            cv2.imwrite(output_path1, cropped_image1)
                            cv2.imwrite(output_path2, cropped_image2)
                        else:
                            cv2.imwrite(output_path1, cropped_image2)
                            cv2.imwrite(output_path2, cropped_image1)

                        print(f"Processing complete: {image_path} -> {output_path1}, {output_path2}")
                    
                    # 60%<overlap ratio<90%
                    print(f"Medium overlap ratio")
                    for i in range(num_2):
                        cropped_image0, cropped_image1, cropped_image2 = random_crop_with_overlap(
                            image_path, overlap_ratio_lower=overlap1, overlap_ratio_upper=overlap2, color_jitter=color_jitter)

                        # Build output file names
                        output_path0 = os.path.join(
                            output_folder, "input0", f"{base_name}_o2" + str(i+1) + ".png")
                        output_path1 = os.path.join(
                            output_folder, "input1", f"{base_name}_o2" + str(i+1) + ".png")
                        output_path2 = os.path.join(
                            output_folder, "input2", f"{base_name}_o2" + str(i+1) + ".png")

                        # Save cropped images
                        cv2.imwrite(output_path0, cropped_image0)
                        if_exchange = random.randint(0, 1)
                        if if_exchange == 0:
                            cv2.imwrite(output_path1, cropped_image1)
                            cv2.imwrite(output_path2, cropped_image2)
                        else:
                            cv2.imwrite(output_path1, cropped_image2)
                            cv2.imwrite(output_path2, cropped_image1)

                        print(f"Processing complete: {image_path} -> {output_path1}, {output_path2}")

                    # overlap ratio>90%
                    print(f"High overlap ratio")
                    for i in range(num_3):
                        cropped_image0, cropped_image1, cropped_image2 = random_crop_with_overlap(
                            image_path, overlap_ratio_lower=overlap2, overlap_ratio_upper=overlap3, color_jitter=color_jitter)

                        # Build output file names
                        output_path0 = os.path.join(
                            output_folder, "input0", f"{base_name}_o3" + str(i+1) + ".png")
                        output_path1 = os.path.join(
                            output_folder, "input1", f"{base_name}_o3" + str(i+1) + ".png")
                        output_path2 = os.path.join(
                            output_folder, "input2", f"{base_name}_o3" + str(i+1) + ".png")

                        # Save cropped images
                        cv2.imwrite(output_path0, cropped_image0)
                        if_exchange = random.randint(0, 1)
                        if if_exchange == 0:
                            cv2.imwrite(output_path1, cropped_image1)
                            cv2.imwrite(output_path2, cropped_image2)
                        else:
                            cv2.imwrite(output_path1, cropped_image2)
                            cv2.imwrite(output_path2, cropped_image1)

                        print(f"Processing complete: {image_path} -> {output_path1}, {output_path2}")

                    print(f"===>Processing complete {idx+1}|{len(image_files)}: {image_path}")
                except ValueError as e:
                    print(f"Error processing image {image_path}: {e}")
        finally:
            # Restore stdout
            sys.stdout = old_stdout


def step2():
    # input_directory = '../../val_1'
    input_directory = '../../dataset/2021LoveDA/val_1'
    # input_directory = '../../dataset/2021LoveDA/train_1'
    output_directory = input_directory.replace('_1', '_3')
    process_images_with_overlap(
        input_directory, output_directory, color_jitter=True)


'''
Step 3: Check black corners
'''
def check_image_black_corners(image, threshold=1, corner_size=15):
    # Extract the four corner regions
    top_left = image[:corner_size, :corner_size]
    top_right = image[:corner_size, -corner_size:]
    bottom_left = image[-corner_size:, :corner_size]
    bottom_right = image[-corner_size:, -corner_size:]

    # Check if each corner is black
    def is_black_corner(corner):
        # Calculate the average pixel value of the corner region, if less than threshold it is considered black
        return np.all(corner.mean(axis=(0, 1)) < threshold)

    # Return True if any corner is black
    return (is_black_corner(top_left) or
            is_black_corner(top_right) or
            is_black_corner(bottom_left) or
            is_black_corner(bottom_right))


def check_black_corners(image_path, threshold=10):
    """
    Check if the four corners of the image are black.

    :param image_path: Image file path
    :param threshold: Black pixel threshold, default is 30
    :return: Return True if any of the four corners is black, otherwise return False
    """
    # Read image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Unable to read image file {image_path}")

    # Get image height and width
    img_height, img_width = image.shape[:2]

    # Define the size of the four corner regions
    corner_size = 10

    # Extract the four corner regions
    top_left = image[:corner_size, :corner_size]
    top_right = image[:corner_size, -corner_size:]
    bottom_left = image[-corner_size:, :corner_size]
    bottom_right = image[-corner_size:, -corner_size:]

    # Check if each corner is black
    def is_black_corner(corner):
        return np.all(corner.mean(axis=(0, 1)) < threshold)

    return (is_black_corner(top_left) or
            is_black_corner(top_right) or
            is_black_corner(bottom_left) or
            is_black_corner(bottom_right))


def find_images_with_black_corners(input_folder, threshold=1):
    """
    Find all images with black corners in the specified directory and output their paths.

    :param input_folder: Input folder path
    :param threshold: Black pixel threshold, default is 1
    :return: List of image paths with black corners
    """
    # Get all image file paths in the input folder
    image_files = glob(os.path.join(input_folder, "*.jpg")) + \
        glob(os.path.join(input_folder, "*.png"))

    black_corner_images = []

    for image_path in tqdm(image_files, desc="Checking images"):
        try:
            if check_black_corners(image_path, threshold):
                black_corner_images.append(image_path)
        except ValueError as e:
            print(f"Error processing image {image_path}: {e}")

    return black_corner_images


def step3():
    # Define input folder path
    input_folder = '../../dataset/2021LoveDA/val_2/input2'
    # input_folder = '../../dataset/2021LoveDA/train_1/input1'
    # Find images with black corners
    black_corner_images = find_images_with_black_corners(input_folder)

    # Output results
    num_black_corner_images = len(black_corner_images)
    if black_corner_images:
        print(f"\nImage paths with black corners ({num_black_corner_images} images):")
        for path in black_corner_images:
            print(path)
    else:
        print("No images with black corners found.")


def main():
    # step1()
    step2()
    # step3()


if __name__ == "__main__":
    main()
