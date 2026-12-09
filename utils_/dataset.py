# ------------------------------------------------------------------------
# Copyright (2023) Bytedance Inc. and/or its affiliates
# ------------------------------------------------------------------------
from torch.utils.data import Dataset, DataLoader
import os
import random
from PIL import Image
import torch
import numpy as np
from torchvision import transforms
from torchvision.transforms import ToTensor, RandomCrop, ToPILImage, Pad, RandomRotation, Resize
import torchvision.transforms as T
from torch.nn import functional as F
import torchvision.transforms.functional as F2
import glob


def to_rgb(image):
    rgb_image = Image.new("RGB", image.size)
    rgb_image.paste(image)
    return rgb_image

class EdDataset(Dataset):
    """
    Dataset for encoder-decoder
    """
    def __init__(self, filepath, transform):
        self.filepath = filepath
        self.filelist = os.listdir(self.filepath)
        self.tranform = transform

    def __getitem__(self, item):
        image = Image.open(self.filepath+'/'+self.filelist[item])
        image = to_rgb(image)
        image = self.tranform(image)
        return image

    def __len__(self):
        return len(self.filelist)


class RandomGaussianBlurPadding(object):
    def __init__(self):
        self.sigma = 3

    def __call__(self, img):
        kernel = np.random.randint(3, 8) // 2 * 2 + 1
        img = transforms.GaussianBlur(kernel_size=kernel, sigma=3)(img)
        return img

import kornia
class RandomColorPadding(object):
    def __init__(self):
        self.minr = 0.5
        self.maxr = 1.5

    def __call__(self, image):
        """颜色域失真 (亮度、对比度、饱和度变化范围[0.5, 1.5])"""
        if image.min() < 0:
            imgs_normalized = (image + 1) / 2
        else:
            imgs_normalized = image.clone()
    
        # 随机生成变换参数
        brightness = random.uniform(-0.5, 0.5)
        contrast = random.uniform(0.5, 1.5)
        saturation = random.uniform(0.5, 1.5)
        
        # 应用变换
        adjusted_imgs = kornia.enhance.adjust_brightness(imgs_normalized, brightness) 
        adjusted_imgs = kornia.enhance.adjust_contrast(adjusted_imgs, contrast) 
        adjusted_imgs = kornia.enhance.adjust_saturation(adjusted_imgs, saturation) 

        if image.min() < 0:
            adjusted_imgs = adjusted_imgs * 2 - 1
        
        return adjusted_imgs




class RandomJPEGPadding(object):
    def __init__(self, wm_path, tmp_path, quality_factor):
        self.wm_path = wm_path
        self.quality_factor = quality_factor
        self.tmp_path = tmp_path
        self.T = ToTensor()
        self.P = ToPILImage()
        if os.path.exists(self.tmp_path) == False:
            os.makedirs(self.tmp_path)

    def __call__(self, img):
        tmp_name = os.path.join(self.tmp_path, self.wm_path.split('/')[-1])
        save_path = '{}.jpeg'.format(tmp_name.split('.')[0])
        img = self.P(img)
        img.save(save_path, quality=self.quality_factor, subsampling=2)
        img = Image.open(save_path).convert('RGB')
        os.remove(save_path)
        return self.T(img)


class RandomNoisePadding(object):
    def __init__(self):
        pass
    def __call__(self, tensor_img):
        var = np.random.rand() * (10 - 3) + 3
        noise = torch.Tensor(np.random.normal(0, var ** 0.5, tensor_img.shape) / 128.)
        tensor_img = tensor_img + noise
        del noise
        return torch.clamp(tensor_img, 0, 1)


class RandomRotatePadding:
    def __init__(self, angle):
        self.Rotate = RandomRotation(angle)

    def __call__(self, img):
        return self.Rotate(img)


class RandomResizePadding:
    def __init__(self, height_ratio, width_ratio):
        self.resize_height = int(height_ratio * 512)
        self.resize_width = int(width_ratio * 512)
        self.Pad = Pad((0, 0, max(0, 512 - self.resize_width), max(0, 512 - self.resize_height)), fill=0,padding_mode='constant')

    def __call__(self, tensor_img):
        img = F.interpolate(tensor_img.unsqueeze(0), size=(self.resize_height, self.resize_width), mode='bilinear')
        img = self.Pad(img.squeeze(0))[:, :512, :512]

        return img

import torch
import torch.nn as nn
import kornia.geometry.transform as K
import random

class PerspectiveDistortion(nn.Module):
    def __init__(self, distortion_scale=0.10):
        """
        透视变换模块 (四角扰动范围为原始尺寸的指定比例)
        
        参数:
            distortion_scale (float): 扰动范围比例 (默认: 10%)
        """
        super().__init__()
        self.distortion_scale = distortion_scale

    def forward(self, img):
        """
        对输入图像执行随机透视变换
        
        参数:
            img (Tensor): 输入图像张量 [B, C, H, W]
            
        返回:
            Tensor: 透视变换后的图像 [B, C, H, W]
        """
        is_single = img.dim() == 3
        if is_single:
            img = img.unsqueeze(0)  # [C, H, W] -> [1, C, H, W]

        batch_size, _, H, W = img.shape
        device = img.device
        
        # 计算最大扰动距离
        d = max(H, W) * self.distortion_scale
        
        # 创建原始角点坐标 (左上, 左下, 右上, 右下)
        src_points = torch.tensor([
            [0, 0],
            [0, H],
            [W, 0],
            [W, H]
        ], device=device).expand(batch_size, 4, 2).float()
        
        # 生成随机扰动目标点
        dst_points = src_points.clone()
        for i in range(batch_size):
            # 左上角扰动
            dst_points[i, 0, 0] += random.uniform(-d, d)  # x_lt
            dst_points[i, 0, 1] += random.uniform(-d, d)  # y_lt
            
            # 左下角扰动
            dst_points[i, 1, 0] += random.uniform(-d, d)  # x_lb
            dst_points[i, 1, 1] += random.uniform(-d, d)  # y_lb
            
            # 右上角扰动
            dst_points[i, 2, 0] += random.uniform(-d, d)  # x_rt
            dst_points[i, 2, 1] += random.uniform(-d, d)  # y_rt
            
            # 右下角扰动
            dst_points[i, 3, 0] += random.uniform(-d, d)  # x_rb
            dst_points[i, 3, 1] += random.uniform(-d, d)  # y_rb
        
        # 计算透视变换矩阵
        M = K.get_perspective_transform(src_points, dst_points)
        
        # 应用透视变换
        result = K.warp_perspective(img.float(), M, dsize=(H, W))

         # 如果是单张图像，移除批次维度
        if is_single:
            result = result.squeeze(0)

        return result

import torch
import torch.nn as nn
import math

class MoireDistortion(nn.Module):
    def __init__(self):
        """
        摩尔纹失真模块
        在图像上生成随机摩尔纹模式
        """
        super().__init__()
        
    def forward(self, imgs):
        """
        对输入图像应用摩尔纹失真
        
        参数:
            imgs (Tensor): 输入图像张量 [B, C, H, W]
            
        返回:
            Tensor: 应用摩尔纹失真后的图像 [B, C, H, W]
        """
        is_single = imgs.dim() == 3
        if is_single:
            imgs = imgs.unsqueeze(0)  # [C, H, W] -> [1, C, H, W]
        batch_size, channels, height, width = imgs.shape
        device = imgs.device
        
        # 创建网格坐标系统 (直接在目标设备上)
        x = torch.arange(height, dtype=torch.float, device=device)
        y = torch.arange(width, dtype=torch.float, device=device)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
        
        # 初始化掩码张量
        masks = torch.zeros_like(imgs)
        
        for c in range(channels):  # 对每个通道独立处理
            for b in range(batch_size):  # 对批次中的每个样本
                # 随机生成角度和中心位置
                theta = torch.randint(0, 180, (1,), device=device).float()
                center_x = torch.rand(1, device=device) * height
                center_y = torch.rand(1, device=device) * width
                
                # 计算中心距离
                dist_x = grid_x - center_x
                dist_y = grid_y - center_y
                
                # 计算径向模式
                radial_distance = torch.sqrt(dist_x**2 + dist_y**2)
                z1 = 0.5 + 0.5 * torch.cos(2 * math.pi * radial_distance)
                
                # 计算角度模式
                angle = theta * math.pi / 180.0  # 转为弧度
                z2 = 0.5 + 0.5 * torch.cos(
                    torch.cos(angle) * grid_x + 
                    torch.sin(angle) * grid_y
                )
                
                # 组合模式并存储
                mask = torch.min(z1, z2)
                masks[b, c] = mask
        
        # 将值映射到 (-1, 1) 范围
        masks = (masks * 2) - 1
        
        # 应用摩尔纹失真到原始图像
        # 这里使用简单的加法混合，可以根据需要调整混合方式
        distorted_imgs = imgs + masks*0.3
        
        # 确保结果在合理范围内 (可选)
        distorted_imgs = torch.clamp(distorted_imgs, -1.0, 1.0)
        
         # 如果是单张图像，移除批次维度
        if is_single:
            distorted_imgs = distorted_imgs.squeeze(0)

        return distorted_imgs

import torch
import torch.nn as nn
import numpy as np

class LightDistortion(nn.Module):
    """
    点光源噪声 - 纯PyTorch版本
    """
    def __init__(self):
        super(LightDistortion, self).__init__()
    
    def forward(self, imgs):
        is_single = imgs.dim() == 3
        if is_single:
            imgs = imgs.unsqueeze(0)  # [C, H, W] -> [1, C, H, W]

        img_size = imgs.shape[-1]
        batch_size, channels = imgs.shape[0], imgs.shape[1]
        
        # 使用PyTorch替代numpy操作，确保设备一致性
        mask = torch.zeros(imgs.shape, device=imgs.device, dtype=imgs.dtype)
        
        # 随机生成光源位置
        x = torch.randint(0, img_size, (1,)).item()
        y = torch.randint(0, img_size, (1,)).item()
        
        # 计算最大距离
        max_len = max(
            np.sqrt(x**2 + y**2),
            np.sqrt((x - img_size)**2 + y**2),
            np.sqrt(x**2 + (y - img_size)**2),
            np.sqrt((x - img_size)**2 + (y - img_size)**2)
        ) / 2
        
        # 使用PyTorch操作替代numpy循环
        for i in range(mask.shape[2]):
            for j in range(mask.shape[3]):
                l = np.sqrt((i - x)**2 + (j - y)**2)
                if l < max_len:
                    mask[:, :, i, j] = 1 - l / max_len
        
        # 直接使用PyTorch张量，无需转换
        distorted_imgs = mask + imgs
        distorted_imgs = torch.clamp(distorted_imgs, -1.0, 1.0)

        # 如果是单张图像，移除批次维度
        if is_single:
            distorted_imgs = distorted_imgs.squeeze(0)
        
        return distorted_imgs
    


class SegDataset_Sim(torch.utils.data.Dataset):
    """
    Dataset for segmentation model
    """
    def __init__(self, path_wm=None, path_mask=None, tmp_path=None):
        self.wm_path = glob.glob(os.path.join(path_wm, '*'))
        self.tmp_path = tmp_path
        self.path_mask = path_mask
        self.totensor = ToTensor()
        self.n = 0

    def random_ratio(self, resize_to_small_or_big):
        if resize_to_small_or_big == 0:
            ratio = (np.random.rand() * 1 + 1)
        else:
            ratio = (np.random.rand() * 0.5 + 0.5)
        return ratio

    def __len__(self):
        return len(self.wm_path)

    def __getitem__(self, index):
        wm_path = self.wm_path[index]
        split_name = wm_path.split('/')[-1]
        mask_path = os.path.join(self.path_mask, split_name)
        wm_image = Image.open(wm_path).convert('RGB')
        mask_image = Image.open(mask_path).convert('L')

        wm_image = self.totensor(wm_image)
        mask_image = self.totensor(mask_image)

        quality_factor = random.randint(70, 90)

        resize_to_small_or_big = np.random.randint(2)
        scale_factor1 = self.random_ratio(resize_to_small_or_big)
        resize_to_small_or_big = np.random.randint(2)
        scale_factor2 = self.random_ratio(resize_to_small_or_big)

        transform_map = {
            "1": PerspectiveDistortion(0.3),
            "2": RandomRotatePadding(40),
            "3": RandomResizePadding(scale_factor1, scale_factor2),
            "4": LightDistortion(),
            "5": MoireDistortion(),
            "6": RandomNoisePadding(),
            "7": RandomColorPadding(),
            "8": RandomGaussianBlurPadding(),
            "9": RandomJPEGPadding(wm_path=wm_path, tmp_path=self.tmp_path, quality_factor=quality_factor)}

        transform_list = [random.choice([["7","1","5"], ["7","1","5"], ["7","2","3","5"], ["2","5"], ["9","7","3","1","4","5"], "5","9","9","7"])]
        transform_list_flatten = [i for item in transform_list for i in item]
        img_transform = T.Compose([transform_map[key] for key in transform_list_flatten])
        mask_transform = T.Compose([transform_map[key] for key in transform_list_flatten if key < "4"])

        seed = random.randint(0, 99999999)
        random.seed(seed)
        torch.manual_seed(seed)
        wm_image = img_transform(wm_image)
        random.seed(seed)
        torch.manual_seed(seed)
        mask_image = mask_transform(mask_image)

        seed = random.randint(0, 99999999)
        random.seed(seed)
        torch.manual_seed(seed)
        wm_image = RandomCrop((512, 512))(wm_image)
        random.seed(seed)
        torch.manual_seed(seed)
        mask_image = RandomCrop((512, 512))(mask_image)
        
        wm_image = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(wm_image)

        return wm_image, mask_image, wm_path.split('/')[-1], "_".join([key for key in transform_list_flatten]) + '_{}'.format(quality_factor)
    

class SegDatasetScale(torch.utils.data.Dataset):
    """
    Dataset for segmentation model
    """
    def __init__(self, path_wm=None, path_mask=None, tmp_path=None):
        self.wm_path = glob.glob(os.path.join(path_wm, '*'))
        self.tmp_path = tmp_path
        self.path_mask = path_mask
        self.totensor = ToTensor()
        self.n = 0

    def random_ratio(self, resize_to_small_or_big):
        if resize_to_small_or_big == 0:
            ratio = (np.random.rand() * 1 + 1)
        else:
            ratio = (np.random.rand() * 0.5 + 0.5)
        return ratio

    def __len__(self):
        return len(self.wm_path)

    def __getitem__(self, index):
        wm_path = self.wm_path[index]
        split_name = wm_path.split('/')[-1]
        mask_path = os.path.join(self.path_mask, split_name)
        wm_image = Image.open(wm_path).convert('RGB')
        mask_image = Image.open(mask_path).convert('L')

        wm_image = self.totensor(wm_image)
        mask_image = self.totensor(mask_image)

        quality_factor = random.randint(70, 90)

        resize_to_small_or_big = np.random.randint(2)
        scale_factor1 = self.random_ratio(resize_to_small_or_big)
        resize_to_small_or_big = np.random.randint(2)
        scale_factor2 = self.random_ratio(resize_to_small_or_big)

        transform_map = {
            "1": PerspectiveDistortion(0.3),
            "2": RandomRotatePadding(40),
            "3": RandomResizePadding(scale_factor1, scale_factor2),
            "4": LightDistortion(),
            "5": MoireDistortion(),
            "6": RandomNoisePadding(),
            "7": RandomColorPadding(),
            "8": RandomGaussianBlurPadding(),
            "9": RandomJPEGPadding(wm_path=wm_path, tmp_path=self.tmp_path, quality_factor=quality_factor)}

        transform_list = [random.choice([["7","1","5"], ["7","1","5"], ["7","2","3","5"], ["2","5"], ["9","7","3","1","4","5"], "5","9","9","7"])]
        # transform_list = [random.choice([["9", "3", "1", "4", "5"]])]
        transform_list_flatten = [i for item in transform_list for i in item]
        img_transform = T.Compose([transform_map[key] for key in transform_list_flatten])
        mask_transform = T.Compose([transform_map[key] for key in transform_list_flatten if key < "4"])

        seed = random.randint(0, 99999999)
        random.seed(seed)
        torch.manual_seed(seed)
        wm_image = img_transform(wm_image)
        random.seed(seed)
        torch.manual_seed(seed)
        mask_image = mask_transform(mask_image)

        # if self.n < 2:
        #     self.n += 1
        #     save_images((wm_image+1)/2, './imgs/{}_wm_w_loc.png'.format(1))
        #     save_images(mask_image, './imgs/{}_target.png'.format(1))


        wm_image = transforms.Resize((512, 512))(wm_image)
        mask_image = transforms.Resize((512, 512))(mask_image)
        
        wm_image = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(wm_image)

        return wm_image, mask_image, wm_path.split('/')[-1], "_".join([key for key in transform_list_flatten]) + '_{}'.format(quality_factor)


class SegDatasetScale1(torch.utils.data.Dataset):
    """
    Dataset for segmentation model
    """
    def __init__(self, path_wm=None, path_mask=None, tmp_path=None):
        self.wm_path = glob.glob(os.path.join(path_wm, '*'))
        self.tmp_path = tmp_path
        self.path_mask = path_mask
        self.totensor = ToTensor()
        self.n = 0

    def random_ratio(self, resize_to_small_or_big):
        if resize_to_small_or_big == 0:
            ratio = (np.random.rand() * 1 + 1)
        else:
            ratio = (np.random.rand() * 0.5 + 0.5)
        return ratio

    def __len__(self):
        return len(self.wm_path)

    def __getitem__(self, index):
        wm_path = self.wm_path[index]
        split_name = wm_path.split('/')[-1]
        mask_path = os.path.join(self.path_mask, split_name)
        wm_image = Image.open(wm_path).convert('RGB')
        mask_image = Image.open(mask_path).convert('L')

        wm_image = self.totensor(wm_image)
        mask_image = self.totensor(mask_image)

        quality_factor = random.randint(70, 90)

        resize_to_small_or_big = np.random.randint(2)
        scale_factor1 = self.random_ratio(resize_to_small_or_big)
        resize_to_small_or_big = np.random.randint(2)
        scale_factor2 = self.random_ratio(resize_to_small_or_big)

        transform_map = {
            "1": PerspectiveDistortion(0.3),
            "2": RandomRotatePadding(40),
            "3": RandomResizePadding(scale_factor1, scale_factor2),
            "4": LightDistortion(),
            "5": MoireDistortion(),
            "6": RandomNoisePadding(),
            "7": RandomColorPadding(),
            "8": RandomGaussianBlurPadding(),
            "9": RandomJPEGPadding(wm_path=wm_path, tmp_path=self.tmp_path, quality_factor=quality_factor)}

        transform_list = [random.choice([["7","1","5"], ["7","1","5"], ["7","2","3","5"], ["2","5"], ["9","7","3","1","4","5"], "5","9","9","7"])]
        # transform_list = [random.choice([["9", "3", "1", "4", "5"]])]
        transform_list_flatten = [i for item in transform_list for i in item]
        img_transform = T.Compose([transform_map[key] for key in transform_list_flatten])
        mask_transform = T.Compose([transform_map[key] for key in transform_list_flatten if key < "4"])

        # if self.n < 2:
        #     self.n += 1
        #     save_images((wm_image+1)/2, './imgs/{}_wm_w_loc.png'.format(1))
        #     save_images(mask_image, './imgs/{}_target.png'.format(1))

        # seed = random.randint(0, 99999999)
        # random.seed(seed)
        # torch.manual_seed(seed)
        # wm_image = img_transform(wm_image)
        # random.seed(seed)
        # torch.manual_seed(seed)
        # mask_image = mask_transform(mask_image)

        # seed = random.randint(0, 99999999)
        # random.seed(seed)
        # torch.manual_seed(seed)
        # wm_image = RandomCrop((512, 512))(wm_image)
        # random.seed(seed)
        # torch.manual_seed(seed)
        # mask_image = RandomCrop((512, 512))(mask_image)

        wm_image = transforms.Resize((512, 512))(wm_image)
        mask_image = transforms.Resize((512, 512))(mask_image)
        
        wm_image = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(wm_image)

        return wm_image, mask_image, wm_path.split('/')[-1], "_".join([key for key in transform_list_flatten]) + '_{}'.format(quality_factor)
