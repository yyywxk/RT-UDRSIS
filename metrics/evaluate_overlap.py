#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   evaluate_overlap.py
@Time    :   2025/02/24 16:02:00
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''


import cv2
import numpy as np
from skimage.feature import local_binary_pattern

# edge continuity
def edge_continuity(img1, img2, mask):
    edges1 = cv2.Canny(img1, 100, 200)
    edges2 = cv2.Canny(img2, 100, 200)
    edge_diff = np.abs(edges1 - edges2) * mask[:, :, 0]
    return np.mean(edge_diff)

# gradient consistency
def gradient_consistency(img1, img2, mask):
    grad1_x = cv2.Sobel(img1, cv2.CV_64F, 1, 0)
    grad1_y = cv2.Sobel(img1, cv2.CV_64F, 0, 1)
    grad2_x = cv2.Sobel(img2, cv2.CV_64F, 1, 0)
    grad2_y = cv2.Sobel(img2, cv2.CV_64F, 0, 1)

    grad_diff = np.sqrt((grad1_x - grad2_x)**2 + \
                        (grad1_y - grad2_y)**2) * mask
    return np.mean(grad_diff)

# texture similarity
def texture_similarity(img1, img2, mask, P=8, R=1):
    lbp1 = local_binary_pattern(
        cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), P, R)
    lbp2 = local_binary_pattern(
        cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), P, R)
    texture_diff = np.abs(lbp1 - lbp2) * mask[:, :, 0]
    return np.mean(texture_diff)
