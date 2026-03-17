import torch
from dataset.dataset import ABDataset
import sys
from utils.utils import save_checkpoint, load_checkpoint
from torch.utils.data import DataLoader, dataset
import torch.nn as nn
import torch.optim as optim
import config
from tqdm import tqdm
from torchvision.utils import save_image
from model.Discriminator import Discriminator
from model.Generator import Generator

# 初始化生成器A和生成器B，并将它们移动到指定的设备上（如GPU）
gen_A = Generator(img_channels=3).to(config.DEVICE)
gen_B = Generator(img_channels=3).to(config.DEVICE)
# 定义生成器的优化器，使用Adam优化算法，设置学习率和beta参数
opt_gen = optim.Adam(
        list(gen_A.parameters()) + list(gen_B.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.5, 0.999),
    )

# 加载预训练的生成器A和生成器B的检查点，并将优化器的学习率进行更新
load_checkpoint(config.CHECKPOINT_GEN_A, gen_A, opt_gen, config.LEARNING_RATE)
load_checkpoint(config.CHECKPOINT_GEN_B, gen_B, opt_gen, config.LEARNING_RATE)

# 初始化验证数据集，并设置A和B目录的路径和变换
val_dataset = ABDataset(
        root_A=config.VAL_DIR + "/A", root_B=config.VAL_DIR + "/B", transform=config.transforms
    )

# 创建验证数据加载器，设置批处理大小为1，不打乱数据，启用pin memory
val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
    )

# 使用tqdm创建进度条，以便在验证过程中显示进度
loop = tqdm(val_loader, leave=True)

# 遍历验证数据加载器中的每个批次
for idx, (A, B) in enumerate(loop):
    A = A.to(config.DEVICE)
    B = B.to(config.DEVICE)

    # 使用混合精度计算
    with torch.cuda.amp.autocast():
        fake_B = gen_B(A)
        fake_A = gen_A(B)

    # 每处理一个批次，保存生成的图像和原始图像
    if idx % 1 == 0:
        # 保存生成的假A图像，假B图像以及原始的A和B图像
        save_image(fake_A * 0.5 + 0.5, f"saved_images/fake_A_{idx}.png")
        save_image(fake_B * 0.5 + 0.5, f"saved_images/fake_B_{idx}.png")
        save_image(A * 0.5 + 0.5, f"saved_images/A_{idx}.png")
        save_image(B * 0.5 + 0.5, f"saved_images/B_{idx}.png")