from PIL import Image
import os
from albumentations import augmentations
from torch.utils.data import Dataset
import numpy as np


class ABDataset(Dataset):
    def __init__(self, root_A, root_B, transform=None):
        # 初始化ABDataset类
        super().__init__()
        self.root_A = root_A  # 数据集A的根目录
        self.root_B = root_B  # 数据集B的根目录
        self.transform = transform  # 数据预处理变换

        # 列出A和B目录下的所有文件
        self.A_images = os.listdir(root_A)
        self.B_images = os.listdir(root_B)

        # 数据集的长度为A和B数据集长度的较大值
        self.length_dataset = max(len(self.A_images), len(self.B_images))
        self.A_len = len(self.A_images)  # A数据集的长度
        self.B_len = len(self.B_images)  # B数据集的长度

    def __len__(self):
        # 返回数据集的长度
        return self.length_dataset

    def __getitem__(self, index):
        # 根据索引获取A和B数据集的图像文件名
        A_img_name = self.A_images[index % self.A_len]
        B_img_name = self.B_images[index % self.B_len]

        # 获取图像文件的完整路径
        A_path = os.path.join(self.root_A, A_img_name)
        B_path = os.path.join(self.root_B, B_img_name)

        # 打开图像文件并转换为RGB格式的numpy数组
        A_img = np.array(Image.open(A_path).convert("RGB"))
        B_img = np.array(Image.open(B_path).convert("RGB"))

        # 如果有预处理变换，则应用于图像
        if self.transform:
            augmentations = self.transform(image0=A_img, image=B_img)
            A_img = augmentations["image0"]
            B_img = augmentations["image"]

        # 返回A和B数据集的图像
        return A_img, B_img