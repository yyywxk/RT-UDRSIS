#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   net_warp.py
@Time    :   2024/12/07 15:37:45
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''


import torch
import torch.nn as nn
import models.utils.torch_DLT as torch_DLT
import models.utils.torch_homo_transform as torch_homo_transform
import models.utils.torch_tps_transform as torch_tps_transform
import ssl
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Tuple
import types

import torchvision.transforms as T
from torchvision.transforms import GaussianBlur
import torchvision.models as models

from mamba_ssm import Mamba


# Covert global homo into mesh
def H2Mesh(H, rigid_mesh, grid_h=12, grid_w=12, cuda_flag=True):

    H_inv = torch.inverse(H)
    ori_pt = rigid_mesh.reshape(rigid_mesh.size()[0], -1, 2)
    ones = torch.ones(rigid_mesh.size()[0], (grid_h + 1) * (grid_w + 1), 1)
    if cuda_flag:
        ori_pt = ori_pt.cuda()
        ones = ones.cuda()

    ori_pt = torch.cat((ori_pt, ones), 2)  # bs*(grid_h+1)*(grid_w+1)*3
    tar_pt = torch.matmul(H_inv, ori_pt.permute(
        0, 2, 1))  # bs*3*(grid_h+1)*(grid_w+1)

    mesh_x = torch.unsqueeze(tar_pt[:, 0, :]/tar_pt[:, 2, :], 2)
    mesh_y = torch.unsqueeze(tar_pt[:, 1, :]/tar_pt[:, 2, :], 2)
    mesh = torch.cat((mesh_x, mesh_y), 2).reshape(
        [rigid_mesh.size()[0], grid_h + 1, grid_w + 1, 2])

    return mesh

# get rigid mesh
def get_rigid_mesh(batch_size, height, width, grid_h=12, grid_w=12, cuda_flag=True):

    ww = torch.matmul(torch.ones(
        [grid_h+1, 1]), torch.unsqueeze(torch.linspace(0., float(width), grid_w+1), 0))
    hh = torch.matmul(torch.unsqueeze(torch.linspace(
        0.0, float(height), grid_h+1), 1), torch.ones([1, grid_w+1]))
    if cuda_flag:
        ww = ww.cuda()
        hh = hh.cuda()

    ori_pt = torch.cat((ww.unsqueeze(2), hh.unsqueeze(2)),
                       2)  # (grid_h+1)*(grid_w+1)*2
    ori_pt = ori_pt.unsqueeze(0).expand(batch_size, -1, -1, -1)

    return ori_pt

# normalize mesh from -1 ~ 1
def get_norm_mesh(mesh, height, width):
    batch_size = mesh.size()[0]
    mesh_w = mesh[..., 0]*2./float(width) - 1.
    mesh_h = mesh[..., 1]*2./float(height) - 1.
    norm_mesh = torch.stack([mesh_w, mesh_h], 3)  # bs*(grid_h+1)*(grid_w+1)*2

    return norm_mesh.reshape([batch_size, -1, 2])  # bs*-1*2

# random augmentation
# it seems to do nothing to the performance
def data_aug(img1, img2):
    # Randomly shift brightness
    random_brightness = torch.randn(1).uniform_(0.7, 1.3).cuda()
    img1_aug = img1 * random_brightness
    random_brightness = torch.randn(1).uniform_(0.7, 1.3).cuda()
    img2_aug = img2 * random_brightness

    # Randomly shift color
    white = torch.ones([img1.size()[0], img1.size()[2], img1.size()[3]]).cuda()
    random_colors = torch.randn(3).uniform_(0.7, 1.3).cuda()
    color_image = torch.stack([white * random_colors[i]
                              for i in range(3)], axis=1)
    img1_aug *= color_image

    random_colors = torch.randn(3).uniform_(0.7, 1.3).cuda()
    color_image = torch.stack([white * random_colors[i]
                              for i in range(3)], axis=1)
    img2_aug *= color_image

    # clip
    img1_aug = torch.clamp(img1_aug, -1, 1)
    img2_aug = torch.clamp(img2_aug, -1, 1)

    return img1_aug, img2_aug


class MambaBlock(nn.Module):
    """Mamba block for sequence modeling with spatial awareness"""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        # Spatial feature processing
        self.spatial_conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        
        # Mamba sequence modeling
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        
        # Output projection
        self.norm2 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        # x: (B, C, H, W)
        identity = x
        
        # Spatial processing
        x = self.spatial_conv(x)
        
        # Reshape for sequence processing
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # B, H, W, C
        x = x.reshape(B, H*W, C)   # B, L, C
        
        # Sequence modeling
        x = self.norm1(x)
        x = self.mamba(x)
        x = self.norm2(x)
        x = self.proj(x)
        
        # Reshape back
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return x + identity


class CensusTransform(nn.Module):
    """Census Transform for feature extraction"""

    def __init__(self, window_size=3):
        super().__init__()
        self.window_size = window_size

    def forward(self, x):
        B, C, H, W = x.shape
        pad = self.window_size // 2
        x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')

        census = torch.zeros_like(x)
        center = x_pad[:, :, pad:-pad, pad:-pad]

        for i in range(self.window_size):
            for j in range(self.window_size):
                if i == pad and j == pad:
                    continue
                neighbor = x_pad[:, :, i:i+H, j:j+W]
                census = census + (neighbor > center).float()

        return census


class DoGExtractor(nn.Module):
    """Difference of Gaussian for feature extraction"""

    def __init__(self, sigma1=1.0, sigma2=2.0, kernel_size=5):
        super().__init__()
        self.blur1 = GaussianBlur(kernel_size, sigma1)
        self.blur2 = GaussianBlur(kernel_size, sigma2)

    def forward(self, x):
        g1 = self.blur1(x)
        g2 = self.blur2(x)
        return g1 - g2


class LBPExtractor(nn.Module):
    """Local Binary Pattern for feature extraction"""

    def __init__(self, neighbors=8, radius=1):
        super().__init__()
        self.neighbors = neighbors
        self.radius = radius

    def forward(self, x):
        B, C, H, W = x.shape
        
        # convert to grayscale
        if C == 3:
            x = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
            x = x.unsqueeze(1)

        # calculate LBP feature
        lbp = torch.zeros_like(x)
        sampling_points = []
        for i in range(self.neighbors):
            # calculate sampling point coordinates
            theta = 2 * np.pi * i / self.neighbors
            # numpy to tensor
            x_i = torch.tensor(self.radius * np.cos(theta), device=x.device)
            y_i = torch.tensor(-self.radius * np.sin(theta), device=x.device)

            # bilinear interpolation sampling
            x_low = torch.floor(x_i).long()
            y_low = torch.floor(y_i).long()

            sampling_points.append((x_low, y_low))

        pad_size = self.radius + 1
        x_padded = F.pad(x, (pad_size, pad_size, pad_size, pad_size), mode='reflect')

        center_offset = pad_size

        # calculate LBP
        for i, (x_offset, y_offset) in enumerate(sampling_points):
            neighbors = x_padded[:, :, 
                                center_offset+y_offset:center_offset+y_offset+H, 
                                center_offset+x_offset:center_offset+x_offset+W]
            center = x_padded[:, :, 
                             center_offset:center_offset+H, 
                             center_offset:center_offset+W]
            
            diff = (neighbors >= center).float()
            lbp = lbp + (diff * (2**i))

        return lbp


# define and forward
class Network(nn.Module):
    def __init__(self, height=512, width=512, grid_h=12, grid_w=12, cuda_flag=True, backbone_type='resnet101', channels=3, hidden_dim=64, in_chans=2, embed_dim=256):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.height = height
        self.width = width
        self.cuda_flag = cuda_flag

        # add illumination normalization
        self.illumination_norm = nn.Sequential(
            # normalize each channel of each sample
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU()  # learnable activation function
        )

        # add DoG feature extractor
        # self.dog_extractor = CensusTransform()
        # self.dog_extractor = LBPExtractor()
        self.dog_extractor = DoGExtractor()

        # feature fusion layer
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(channels + channels, hidden_dim, 3,
                      padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, channels, 3, padding=1)
        )

        # First regressor for homography estimation
        self.regressNet1_part1 = nn.Sequential(
            # Initial feature embedding
            nn.Conv2d(in_chans, embed_dim // 4,
                      kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4,
                      kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(embed_dim // 4, embed_dim // 2,
                      kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 2,
                      kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Mamba blocks for sequence modeling
            *[MambaBlock(embed_dim) for _ in range(2)]
        )
        
        self.regressNet1_part2 = nn.Sequential(
            # nn.Flatten(),
            nn.Linear(in_features=embed_dim * 16,
                      out_features=embed_dim * 16, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=embed_dim * 16,
                      out_features=embed_dim * 4, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim * 4, 8),
            # nn.Linear(embed_dim, (grid_w + 1) * (grid_h + 1) * 2)
        )

        # Second regressor for local deformation
        self.regressNet2_part1 = nn.Sequential(
            # Deeper feature embedding
            nn.Conv2d(in_chans, embed_dim // 4, kernel_size=3,
                      padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(embed_dim, embed_dim*2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim*2, embed_dim*2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # More Mamba blocks for fine-grained modeling
            *[MambaBlock(embed_dim*2, d_state=32) for _ in range(4)]
        )

        self.regressNet2_part2 = nn.Sequential(
            # nn.Flatten(),
            nn.Linear(in_features=embed_dim * 32,
                      out_features=embed_dim * 16, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=embed_dim * 16,
                      out_features=embed_dim * 8, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(embed_dim * 8, (grid_w + 1) * (grid_h + 1) * 2)
        )


        ssl._create_default_https_context = ssl._create_unverified_context
        resnet_model = self.choose_backbone(backbone_type)
        # resnet_model = self.choose_backbone('resnet50')
        # resnet_model = self.choose_backbone('resnet101')
        # resnet_model = self.choose_backbone('resnet152')

        # self.feature_extractor_stage1, self.feature_extractor_stage2 = self.get_resnet_FeatureMap(resnet_model)
        self.feature_extractor_stage1, self.feature_extractor_stage2 = self.get_mamba_FeatureMap(resnet_model)

        self.init_weights()

    def init_weights(self):
        # use xavier initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            # use kaiming initialization for convolutional layers
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def choose_backbone(self, backbone_type='resnet152'):
        if backbone_type == 'resnet101':
            resnet_model = models.resnet101(pretrained=True)
        elif backbone_type == 'resnet152':
            resnet_model = models.resnet152(pretrained=True)
        elif backbone_type == 'resnet50':
            resnet_model = models.resnet50(pretrained=True)
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")

        if self.cuda_flag:
            resnet_model = resnet_model.cuda()
        return resnet_model

    def get_resnet_FeatureMap(self, resnet50_model):

        layers_list = []

        layers_list.append(resnet50_model.conv1)
        layers_list.append(resnet50_model.bn1)
        layers_list.append(resnet50_model.relu)
        layers_list.append(resnet50_model.maxpool)
        layers_list.append(resnet50_model.layer1)
        layers_list.append(resnet50_model.layer2)

        feature_extractor_stage1 = nn.Sequential(*layers_list)

        feature_extractor_stage2 = nn.Sequential(resnet50_model.layer3)

        # layers_list.append(resnet50_model.layer3)

        return feature_extractor_stage1, feature_extractor_stage2

    def get_mamba_FeatureMap(self, resnet_model):
        """Simplified feature extraction with Mamba enhancement"""
        
        # Stage 1: Early and mid-level features
        feature_extractor_stage1 = nn.Sequential(
            # Early layers
            resnet_model.conv1,
            resnet_model.bn1,
            resnet_model.relu,
            resnet_model.maxpool,
            
            # Mid-level features
            resnet_model.layer1,
            resnet_model.layer2,
            
            # Mamba enhancement
            MambaBlock(512),  # Add Mamba for sequential modeling
            nn.Conv2d(512, 512, 3, padding=1, groups=512),  # Depthwise
            nn.Conv2d(512, 512, 1),  # Pointwise
            nn.InstanceNorm2d(512),
            nn.GELU(),
            nn.Dropout(0.1)  # Add dropout for regularization
        )
        
        # Stage 2: Deep features
        feature_extractor_stage2 = nn.Sequential(
            resnet_model.layer3,
            MambaBlock(1024),
            nn.Conv2d(1024, 1024, 3, padding=1, groups=1024),
            nn.Conv2d(1024, 1024, 1),
            nn.InstanceNorm2d(1024),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        return feature_extractor_stage1, feature_extractor_stage2

    def forward(self, input1_tensor: torch.Tensor, input2_tensor: torch.Tensor):
        batch_size, _, img_h, img_w = input1_tensor.size()
        
        # illumination normalization
        input1_norm = self.illumination_norm(input1_tensor)
        input2_norm = self.illumination_norm(input2_tensor)

        # extract illumination invariant feature
        input1_inv = self.dog_extractor(input1_norm)
        input2_inv = self.dog_extractor(input2_norm)

        # input1_inv = self.dog_extractor(input1_tensor)
        # input2_inv = self.dog_extractor(input1_tensor)

        # fuse illumination invariant feature with original feature
        input1_fused = self.feature_fusion(torch.cat([input1_tensor, input1_inv], dim=1))
        input2_fused = self.feature_fusion(torch.cat([input2_tensor, input2_inv], dim=1))
        
        feature_1_64 = self.feature_extractor_stage1(input1_fused)
        feature_2_64 = self.feature_extractor_stage1(input2_fused)
        feature_1_32 = self.feature_extractor_stage2(feature_1_64)
        feature_2_32 = self.feature_extractor_stage2(feature_2_64)

        # stage 1
        correlation_32 = self.CCL(feature_1_32, feature_2_32)
        feat_1 = self.regressNet1_part1(correlation_32)
        feat_1 = feat_1.contiguous().view(feat_1.size()[0], -1)
        offset_1 = self.regressNet1_part2(feat_1)
        H_motion_1 = offset_1.reshape(-1, 4, 2)

        src_p = torch.tensor(
                   [[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
        if self.cuda_flag:
            src_p = src_p.cuda()
        src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
        dst_p = src_p + H_motion_1
        H = torch_DLT.tensor_DLT(src_p/8, dst_p/8, self.cuda_flag)

        M_tensor = torch.tensor([[img_w/8 / 2.0, 0., img_w/8 / 2.0],
                                 [0., img_h/8 / 2.0, img_h/8 / 2.0],
                                 [0., 0., 1.]])

        if self.cuda_flag:
            M_tensor = M_tensor.cuda()

        M_tile = M_tensor.unsqueeze(0).expand(batch_size, -1, -1)
        M_tensor_inv = torch.inverse(M_tensor)
        M_tile_inv = M_tensor_inv.unsqueeze(0).expand(batch_size, -1, -1)
        H_mat = torch.matmul(torch.matmul(M_tile_inv, H), M_tile)

        warp_feature_2_64 = torch_homo_transform.transformer(
            feature_2_64, H_mat, (int(img_h/8), int(img_w/8)), self.cuda_flag)

        # stage 2
        correlation_64 = self.CCL(feature_1_64, warp_feature_2_64)
        feat_2 = self.regressNet2_part1(correlation_64)
        feat_2 = feat_2.contiguous().view(feat_2.size()[0], -1)
        offset_2 = self.regressNet2_part2(feat_2)

        out_dict = {
            'offset_1': offset_1,
            'offset_2': offset_2,
            'inv_input1': input1_inv,
            'inv_input2': input2_inv,
        }
        
        return out_dict

    def adaptive_softmax_scale(self, match_vol):
        # Dynamically adjust softmax scale based on match distribution
        match_std = match_vol.std(dim=1, keepdim=True)
        return 10 / (match_std + 1e-6)

    def CCL(self, feature_1, feature_2):
        bs, c, h, w = feature_1.size()

        norm_feature_1 = F.normalize(feature_1, p=2, dim=1)
        norm_feature_2 = F.normalize(feature_2, p=2, dim=1)
        # print(norm_feature_2.size())

        patches = self.extract_patches(norm_feature_2)
        if self.cuda_flag:
            patches = patches.cuda()

        matching_filters = patches.reshape(
            (patches.size()[0], -1, patches.size()[3], patches.size()[4], patches.size()[5]))

        match_vol = []
        for i in range(bs):
            single_match = F.conv2d(norm_feature_1[i].unsqueeze(
                0), matching_filters[i], padding=1)
            match_vol.append(single_match)

        match_vol = torch.cat(match_vol, 0)
        # print(match_vol .size())

        # scale softmax
        # softmax_scale = 10
        softmax_scale = self.adaptive_softmax_scale(match_vol)
        match_vol = F.softmax(match_vol*softmax_scale, 1)

        channel = match_vol.size()[1]

        h_one = torch.linspace(0, h-1, h)
        one1w = torch.ones(1, w)
        if self.cuda_flag:
            h_one = h_one.cuda()
            one1w = one1w.cuda()
        h_one = torch.matmul(h_one.unsqueeze(1), one1w)
        h_one = h_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)

        w_one = torch.linspace(0, w-1, w)
        oneh1 = torch.ones(h, 1)
        if self.cuda_flag:
            w_one = w_one.cuda()
            oneh1 = oneh1.cuda()
        w_one = torch.matmul(oneh1, w_one.unsqueeze(0))
        w_one = w_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)

        c_one = torch.linspace(0, channel-1, channel)
        if self.cuda_flag:
            c_one = c_one.cuda()
        c_one = c_one.unsqueeze(0).unsqueeze(
            2).unsqueeze(3).expand(bs, -1, h, w)

        flow_h = match_vol*(c_one // w - h_one)
        flow_h = torch.sum(flow_h, dim=1, keepdim=True)
        flow_w = match_vol*(c_one % w - w_one)
        flow_w = torch.sum(flow_w, dim=1, keepdim=True)

        feature_flow = torch.cat([flow_w, flow_h], 1)
        # print(flow.size())

        return feature_flow

    def extract_patches(self, x, kernel=3, stride=1):
        if kernel != 1:
            x = nn.ZeroPad2d(1)(x)
        x = x.permute(0, 2, 3, 1)
        all_patches = x.unfold(1, kernel, stride).unfold(2, kernel, stride)
        return all_patches

    def resize_512(self, input):
        return T.Resize((self.height, self.width))(input)

    def resize_(self, input, height, width):
        return T.Resize((height, width))(input)


# for train.py and test.py in test mode
def build_model(net, input1_tensor, input2_tensor, is_training=True):
    batch_size, _, img_h, img_w = input1_tensor.size()

    # network
    if is_training:
        aug_input1_tensor, aug_input2_tensor = data_aug(
            input1_tensor, input2_tensor)
        out_dict0 = net(aug_input1_tensor, aug_input2_tensor)
        H_motion, mesh_motion, inv_input1_tensor, inv_input2_tensor = out_dict0['offset_1'], out_dict0['offset_2'], out_dict0['inv_input1'], out_dict0['inv_input2']
    else:
        out_dict0 = net(input1_tensor, input2_tensor)
        H_motion, mesh_motion, inv_input1_tensor, inv_input2_tensor = out_dict0[
            'offset_1'], out_dict0['offset_2'], out_dict0['inv_input1'], out_dict0['inv_input2']

    H_motion = H_motion.reshape(-1, 4, 2)
    mesh_motion_fine = mesh_motion.reshape(-1, net.grid_h+1, net.grid_w+1, 2)
    
    # initialize the source points bs x 4 x 2
    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
    if net.cuda_flag:
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
    # target points
    dst_p = src_p + H_motion
    # solve homo using DLT
    H = torch_DLT.tensor_DLT(src_p, dst_p, net.cuda_flag)

    M_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0],
                             [0., img_h / 2.0, img_h / 2.0],
                             [0., 0., 1.]])

    if net.cuda_flag:
        M_tensor = M_tensor.cuda()

    M_tile = M_tensor.unsqueeze(0).expand(batch_size, -1, -1)
    M_tensor_inv = torch.inverse(M_tensor)
    M_tile_inv = M_tensor_inv.unsqueeze(0).expand(batch_size, -1, -1)
    H_mat = torch.matmul(torch.matmul(M_tile_inv, H), M_tile)

    mask = torch.ones_like(input2_tensor)
    if net.cuda_flag:
        mask = mask.cuda()
    output_H = torch_homo_transform.transformer(
        torch.cat((input2_tensor, mask), 1), H_mat, (img_h, img_w), net.cuda_flag)

    H_inv_mat = torch.matmul(torch.matmul(
        M_tile_inv, torch.inverse(H)), M_tile)
    output_H_inv = torch_homo_transform.transformer(
        torch.cat((input1_tensor, mask), 1), H_inv_mat, (img_h, img_w), net.cuda_flag)
    
    rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w, net.grid_h, net.grid_w, net.cuda_flag)
    ini_mesh = H2Mesh(H, rigid_mesh, net.grid_h, net.grid_w, net.cuda_flag)
    # mesh_coarse = rigid_mesh + mesh_motion_coarse
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)

    mesh_fine = ini_mesh + mesh_motion_fine

    norm_mesh_fine = get_norm_mesh(mesh_fine, img_h, img_w)

    output_tps = torch_tps_transform.transformer(torch.cat(
        (input2_tensor, mask), 1), norm_mesh_fine, norm_rigid_mesh, (img_h, img_w), net.cuda_flag)
    warp_mesh = output_tps[:, 0:3, ...]
    warp_mesh_mask = output_tps[:, 3:6, ...]

    # calculate the overlapping regions to apply shape-preserving constraints
    overlap = torch_tps_transform.transformer(
        warp_mesh_mask, norm_rigid_mesh, norm_mesh_fine, (img_h, img_w), net.cuda_flag)
    overlap = overlap.permute(0, 2, 3, 1).unfold(1, int(
        img_h/net.grid_h), int(img_h/net.grid_h)).unfold(2, int(img_w/net.grid_w), int(img_w/net.grid_w))
    overlap = torch.mean(overlap.reshape(
        batch_size, net.grid_h, net.grid_w, -1), 3)
    overlap_one = torch.ones_like(overlap)
    overlap_zero = torch.zeros_like(overlap)
    overlap = torch.where(overlap < 0.9, overlap_one, overlap_zero)

    # check anomaly for test mode
    if not is_training:
        width_max = torch.max(mesh_fine[..., 0])
        width_max = torch.maximum(torch.tensor(img_w).cuda(), width_max)
        width_min = torch.min(mesh_fine[..., 0])
        width_min = torch.minimum(torch.tensor(0).cuda(), width_min)
        height_max = torch.max(mesh_fine[..., 1])
        height_max = torch.maximum(torch.tensor(img_h).cuda(), height_max)
        height_min = torch.min(mesh_fine[..., 1])
        height_min = torch.minimum(torch.tensor(0).cuda(), height_min)

        out_width = width_max - width_min
        out_height = height_max - height_min
        out_dict = {}
        if out_width > 5000 or out_height > 5000:
            print('out_width: ', out_width)
            print('out_height: ', out_height)

            warp_mesh_mask = torch.zeros_like(warp_mesh_mask)
            output_H = torch.zeros_like(output_H)

    out_dict = {}
    out_dict.update(output_H=output_H, output_H_inv=output_H_inv, warp_mesh=warp_mesh,
                    warp_mesh_mask=warp_mesh_mask, mesh1=rigid_mesh, mesh2=mesh_fine, overlap=overlap, inv_input1=inv_input1_tensor, inv_input2=inv_input2_tensor
                    )

    return out_dict


# for test_output mode
def build_output_model(net, input1_tensor, input2_tensor):
    batch_size, _, img_h, img_w = input1_tensor.size()

    resized_input1 = net.resize_512(input1_tensor)
    resized_input2 = net.resize_512(input2_tensor)

    out_dict0 = net(resized_input1, resized_input2)
    H_motion = out_dict0['offset_1']
    mesh_motion = out_dict0['offset_2']

    H_motion = H_motion.reshape(-1, 4, 2)
    H_motion = torch.stack(
        [H_motion[..., 0]*img_w/net.width, H_motion[..., 1]*img_h/net.height], 2)
    mesh_motion = mesh_motion.reshape(-1, net.grid_h+1, net.grid_w+1, 2)
    mesh_motion = torch.stack(
        [mesh_motion[..., 0]*img_w/net.width, mesh_motion[..., 1]*img_h/net.height], 3)

    # initialize the source points bs x 4 x 2
    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
    if net.cuda_flag:
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
    # target points
    dst_p = src_p + H_motion
    # solve homo using DLT
    H = torch_DLT.tensor_DLT(src_p, dst_p, net.cuda_flag)

    rigid_mesh = get_rigid_mesh(
        batch_size, img_h, img_w, net.grid_h, net.grid_w, net.cuda_flag)
    ini_mesh = H2Mesh(H, rigid_mesh)
    mesh = ini_mesh + mesh_motion

    width_max = torch.max(mesh[..., 0])
    width_max = torch.maximum(torch.tensor(img_w).cuda(), width_max)
    width_min = torch.min(mesh[..., 0])
    width_min = torch.minimum(torch.tensor(0).cuda(), width_min)
    height_max = torch.max(mesh[..., 1])
    height_max = torch.maximum(torch.tensor(img_h).cuda(), height_max)
    height_min = torch.min(mesh[..., 1])
    height_min = torch.minimum(torch.tensor(0).cuda(), height_min)

    out_width = width_max - width_min
    out_height = height_max - height_min
    # print(out_width)
    # print(out_height)
    out_dict = {}
    if out_width > 5000 or out_height > 5000:
        print('out_width: ', out_width)
        print('out_height: ', out_height)
        out_dict.update(final_warp1=input1_tensor, final_warp1_mask=torch.ones_like(input1_tensor),
                        final_warp2=input2_tensor, final_warp2_mask=torch.ones_like(input2_tensor), mesh1=None, mesh2=None)
        return out_dict

    # get warped img1
    M_tensor = torch.tensor([[out_width / 2.0, 0., out_width / 2.0],
                             [0., out_height / 2.0, out_height / 2.0],
                             [0., 0., 1.]])
    N_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0],
                             [0., img_h / 2.0, img_h / 2.0],
                             [0., 0., 1.]])
    if net.cuda_flag:
        M_tensor = M_tensor.cuda()
        N_tensor = N_tensor.cuda()
    N_tensor_inv = torch.inverse(N_tensor)

    I_ = torch.tensor([[1., 0., width_min],
                      [0., 1., height_min],
                      [0., 0., 1.]])  # .unsqueeze(0)
    mask = torch.ones_like(input2_tensor)
    if net.cuda_flag:
        I_ = I_.cuda()
        mask = mask.cuda()
    I_mat = torch.matmul(torch.matmul(N_tensor_inv, I_), M_tensor).unsqueeze(0)

    homo_output = torch_homo_transform.transformer(torch.cat(
        (input1_tensor+1, mask), 1), I_mat, (out_height.int(), out_width.int()), net.cuda_flag)

    torch.cuda.empty_cache()

    # get warped img2
    mesh_trans = torch.stack(
        [mesh[..., 0]-width_min, mesh[..., 1]-height_min], 3)
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh_fine = get_norm_mesh(mesh_trans, out_height, out_width)
    tps_output = torch_tps_transform.transformer(torch.cat(
        [input2_tensor+1, mask], 1), norm_mesh_fine, norm_rigid_mesh, (out_height.int(), out_width.int()), net.cuda_flag)

    out_dict.update(final_warp1=homo_output[:, 0:3, ...]-1, final_warp1_mask=homo_output[:, 3:6, ...],
                    final_warp2=tps_output[:, 0:3, ...]-1, final_warp2_mask=tps_output[:, 3:6, ...], mesh1=rigid_mesh, mesh2=mesh_trans)

    return out_dict


# for test_other mode
def get_stitched_result(input1_tensor, input2_tensor, rigid_mesh, mesh, height=512, width=512, grid_h=12, grid_w=12, cuda_flag=True):
    batch_size, _, img_h, img_w = input1_tensor.size()

    rigid_mesh = torch.stack(
        [rigid_mesh[..., 0]*img_w/width, rigid_mesh[..., 1]*img_h/height], 3)
    mesh = torch.stack(
        [mesh[..., 0]*img_w/width, mesh[..., 1]*img_h/height], 3)

    ######################################
    width_max = torch.max(mesh[..., 0])
    width_max = torch.maximum(torch.tensor(img_w).cuda(), width_max)
    width_min = torch.min(mesh[..., 0])
    width_min = torch.minimum(torch.tensor(0).cuda(), width_min)
    height_max = torch.max(mesh[..., 1])
    height_max = torch.maximum(torch.tensor(img_h).cuda(), height_max)
    height_min = torch.min(mesh[..., 1])
    height_min = torch.minimum(torch.tensor(0).cuda(), height_min)

    out_width = width_max - width_min
    out_height = height_max - height_min
    
    out_dict = {}
    if out_width > 5000 or out_height > 5000:
        print('out_width: ', out_width)
        print('out_height: ', out_height)
        print('Failed !')
        stitched_mesh = torch.zeros_like(input1_tensor)
        out_dict.update(stitched_mesh=stitched_mesh)
        return out_dict

    if cuda_flag:
        warp1 = torch.zeros(
            [batch_size, 3, out_height.int(), out_width.int()]).cuda()
        mask1 = torch.zeros(
            [batch_size, 3, out_height.int(), out_width.int()]).cuda()
    else:
        warp1 = torch.zeros([batch_size, 3, out_height.int(), out_width.int()])
        mask1 = torch.zeros([batch_size, 3, out_height.int(), out_width.int()])

    warp1[:, :, int(torch.abs(height_min)):int(torch.abs(height_min))+img_h,  int(
        torch.abs(width_min)):int(torch.abs(width_min))+img_w] = (input1_tensor+1)*127.5
    mask1[:, :, int(torch.abs(height_min)):int(torch.abs(height_min))+img_h,
          int(torch.abs(width_min)):int(torch.abs(width_min))+img_w] = 255

    mask = torch.ones_like(input2_tensor)
    if cuda_flag:
        mask = mask.cuda()

    # get warped img2
    mesh_trans = torch.stack(
        [mesh[..., 0]-width_min, mesh[..., 1]-height_min], 3)
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh_trans, out_height, out_width)

    # check if out_height or out_width is greater than 800
    if out_height > 800 or out_width > 800:
        # calculate scale factor
        scale_factor = min(800 / out_height, 800 / out_width)
        scaled_height = int(out_height * scale_factor)
        scaled_width = int(out_width * scale_factor)

        # scale norm_mesh and norm_rigid_mesh
        scaled_norm_mesh = norm_mesh.clone()

        # apply TPS in low resolution
        scaled_input = F.interpolate(
            input2_tensor, size=(scaled_height, scaled_width), mode='bilinear', align_corners=True)
        scaled_mask = F.interpolate(
            mask, size=(scaled_height, scaled_width), mode='bilinear', align_corners=True)

        scaled_stitch_tps_out = torch_tps_transform.transformer(
            torch.cat([scaled_input+1, scaled_mask], 1),
            scaled_norm_mesh,
            norm_rigid_mesh,
            (scaled_height, scaled_width),
            cuda_flag
        )

        # resize the output back to original size
        stitch_tps_out = F.interpolate(
            scaled_stitch_tps_out,
            size=(out_height.int(), out_width.int()),
            mode='bilinear',
            align_corners=True
        )

        # clear memory
        del scaled_stitch_tps_out, scaled_input, scaled_mask
        torch.cuda.empty_cache()
    else:
        # handle the whole image at once
        stitch_tps_out = torch_tps_transform.transformer(torch.cat(
            [input2_tensor+1, mask], 1), norm_mesh, norm_rigid_mesh, (out_height.int(), out_width.int()), cuda_flag)

    stitch_tps_out = torch_tps_transform.transformer(torch.cat(
        [input2_tensor+1, mask], 1), norm_mesh, norm_rigid_mesh, (out_height.int(), out_width.int()), cuda_flag)
    
    warp2 = stitch_tps_out[:, 0:3, :, :]*127.5
    mask2 = stitch_tps_out[:, 3:6, :, :]*255

    # realse memory
    del stitch_tps_out
    torch.cuda.empty_cache()

    stitched = warp1*(warp1/(warp1+warp2+1e-6)) + \
        warp2*(warp2/(warp1+warp2+1e-6))

    if cuda_flag:
        stitched_mesh = draw_mesh_on_warp(stitched[0].cpu().detach().numpy().transpose(
            1, 2, 0), mesh_trans[0].cpu().detach().numpy(), grid_h, grid_w)
    else:
        stitched_mesh = draw_mesh_on_warp(stitched[0].detach().numpy().transpose(
            1, 2, 0), mesh_trans[0].detach().numpy(), grid_h, grid_w)

    out_dict.update(warp1=warp1, mask1=mask1, warp2=warp2,
                    mask2=mask2, stitched=stitched, stitched_mesh=stitched_mesh)

    return out_dict


# draw mesh on image
# warp: h*w*3
# f_local: grid_h*grid_w*2
def draw_mesh_on_warp(warp, f_local, grid_h=12, grid_w=12):
    warp = np.ascontiguousarray(warp)

    point_color = (0, 255, 0)  # BGR
    thickness = 2
    lineType = 8

    num = 1
    for i in range(grid_h+1):
        for j in range(grid_w+1):

            num = num + 1
            if j == grid_w and i == grid_h:
                continue
            elif j == grid_w:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(
                    f_local[i+1, j, 0]), int(f_local[i+1, j, 1])), point_color, thickness, lineType)
            elif i == grid_h:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(
                    f_local[i, j+1, 0]), int(f_local[i, j+1, 1])), point_color, thickness, lineType)
            else:
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(
                    f_local[i+1, j, 0]), int(f_local[i+1, j, 1])), point_color, thickness, lineType)
                cv2.line(warp, (int(f_local[i, j, 0]), int(f_local[i, j, 1])), (int(
                    f_local[i, j+1, 0]), int(f_local[i, j+1, 1])), point_color, thickness, lineType)

    return warp


def build_new_ft_model(net, input1_tensor, input2_tensor):
    batch_size, _, img_h, img_w = input1_tensor.size()

    out_dict0 = net(input1_tensor, input2_tensor)
    H_motion = out_dict0['offset_1']
    mesh_motion = out_dict0['offset_2']
    
    H_motion = H_motion.reshape(-1, 4, 2)
    mesh_motion = mesh_motion.reshape(-1, net.grid_h+1, net.grid_w+1, 2)

    # initialize the source points bs x 4 x 2
    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
    if net.cuda_flag:
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
    # target points
    dst_p = src_p + H_motion
    # solve homo using DLT
    H = torch_DLT.tensor_DLT(src_p, dst_p, net.cuda_flag)

    rigid_mesh = get_rigid_mesh(
        batch_size, img_h, img_w, net.grid_h, net.grid_w, net.cuda_flag)
    ini_mesh = H2Mesh(H, rigid_mesh)
    mesh = ini_mesh + mesh_motion

    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh, img_h, img_w)

    mask = torch.ones_like(input2_tensor)
    if net.cuda_flag:
        mask = mask.cuda()
    output_tps = torch_tps_transform.transformer(torch.cat(
        (input2_tensor, mask), 1), norm_mesh, norm_rigid_mesh, (img_h, img_w), net.cuda_flag)
    warp_mesh = output_tps[:, 0:3, ...]
    warp_mesh_mask = output_tps[:, 3:6, ...]

    out_dict = {}
    out_dict.update(warp_mesh=warp_mesh, warp_mesh_mask=warp_mesh_mask,
                    rigid_mesh=rigid_mesh, mesh=mesh)

    return out_dict
