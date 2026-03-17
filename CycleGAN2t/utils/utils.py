import random, torch, os, numpy as np
from torch.autograd.grad_mode import F
import torch.nn as nn
import config
import copy


def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    # 打印保存检查点信息
    print("=> Saving checkpoint")

    # 创建一个字典保存模型状态字典和优化器状态字典
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }

    # 使用torch.save函数将检查点字典保存到指定的文件中
    torch.save(checkpoint, filename)

def load_checkpoint(checkpoint_file, model, optimizer, lr):
    # 打印加载检查点信息
    print("=> Loading checkpoint")

    # 加载检查点文件，并将其映射到指定的设备上（通常是GPU）
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
    # 加载模型的状态字典
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    # 加载优化器的状态字典
    optimizer.load_state_dict(checkpoint["optimizer"])

    # 更新优化器的学习率
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

def seed_everything(seed=42):
    # 设置PYTHONHASHSEED环境变量以便于Python哈希种子值的一致性
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 设置random模块的种子以确保随机数生成器的可重复性
    random.seed(seed)

    # 设置numpy模块的种子以确保随机数生成器的可重复性
    np.random.seed(seed)

    # 设置PyTorch的种子以确保随机数生成器的可重复性
    torch.manual_seed(seed)

    # 设置CUDA的种子以确保随机数生成器的可重复性
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 确保使用确定性算法，以便每次运行结果一致
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False