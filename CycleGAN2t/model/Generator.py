import torch
import torch.nn as nn


# 定义一个卷积块类ConvBlock，继承自nn.Module
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, use_act=True, **kwargs):
        super().__init__()
        # 根据参数决定使用卷积层还是转置卷积层
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, padding_mode="reflect", **kwargs)
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, **kwargs),
            nn.InstanceNorm2d(out_channels),  # 实例归一化
            nn.ReLU(inplace=True) if use_act else nn.Identity(),  # 可选的ReLU激活函数
        )

    def forward(self, x):
        return self.conv(x)  # 前向传播：将输入x通过卷积块


# 定义一个残差块类ResidualBlock，继承自nn.Module
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 残差块由两个卷积块组成
        self.residual = nn.Sequential(
            ConvBlock(channels, channels, kernel_size=3, padding=1),
            ConvBlock(channels, channels, use_act=False, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.residual(x)  # 前向传播：输入加上残差块的输出


# 定义一个生成器类Generator，继承自nn.Module
class Generator(nn.Module):
    def __init__(self, img_channels=3, features=64, residuals=9):
        super().__init__()
        # 初始化部分：包括一个卷积层，接着是实例归一化和ReLU激活函数。
        self.initial = nn.Sequential(
            nn.Conv2d(img_channels, features, 7, 1, 3, padding_mode="reflect"),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
        )

        # 下采样部分：包括两个ConvBlock模块，每个模块由一个卷积层、实例归一化和ReLU激活函数组成。用于提取更高层次的特征。
        self.down_blocks = nn.Sequential(
            ConvBlock(features, features * 2, kernel_size=3, stride=2, padding=1),
            ConvBlock(features * 2, features * 4, kernel_size=3, stride=2, padding=1),
        )

        # 残差块部分：包括多个ResidualBlock模块，每个模块包含两个ConvBlock，用于学习图像的残差信息。
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(features * 4) for _ in range(residuals)]
        )

        # 上采样部分：包括两个ConvBlock模块，每个模块由一个转置卷积层、实例归一化和ReLU激活函数组成。用于恢复图像的分辨率。
        self.up_blocks = nn.Sequential(
            ConvBlock(features * 4, features * 2, down=False, kernel_size=3, stride=2, padding=1, output_padding=1),
            ConvBlock(features * 2, features * 1, down=False, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

        # 最后是一个输出层，包括一个卷积层，使用tanh函数将输出值缩放到[-1, 1]之间。
        self.last = nn.Conv2d(features, img_channels, 7, 1, 3, padding_mode="reflect")

    def forward(self, x):
        x = self.initial(x)  # 通过初始化部分
        x = self.down_blocks(x)  # 通过下采样部分
        x = self.res_blocks(x)  # 通过残差块部分
        x = self.up_blocks(x)  # 通过上采样部分
        x = self.last(x)  # 通过输出层
        return torch.tanh(x)  # 使用tanh激活函数


def test():
    x = torch.randn((5, 3, 256, 256))  # 随机生成一个输入张量
    gen = Generator(img_channels=3)  # 创建生成器实例
    preds = gen(x)  # 将输入张量传递给生成器
    print(gen)  # 打印生成器结构
    print(preds.shape)  # 打印生成的输出张量的形状


# 如果该脚本作为主程序执行，则调用测试函数
if __name__ == "__main__":
    test()