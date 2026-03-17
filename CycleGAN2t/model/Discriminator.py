import torch
import torch.nn as nn


# 定义一个卷积块类Block，继承自nn.Module
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        # 定义卷积块，包括卷积层、实例归一化层和LeakyReLU激活函数
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=True, padding_mode="reflect"),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)  # 前向传播：将输入x通过卷积块


# 定义一个判别器类Discriminator，继承自nn.Module
class Discriminator(nn.Module):
    # 输入图片的通道数为in_channels，默认为3
    def __init__(self, in_channels=3):
        super().__init__()
        # 主体部分，首先是一个卷积层，紧接着是三个Block模块，每个Block模块包含了一系列的卷积、归一化和激活层。
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1, padding_mode="reflect"),
            nn.LeakyReLU(0.2, inplace=True),

            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            Block(256, 512, stride=1),

            # 最后是一个输出层，将经过多次卷积操作后的特征图转换为单个值的预测结果。
            nn.Conv2d(512, 1, 4, 1, 1, padding_mode="reflect"),
        )

    def forward(self, x):
        return torch.sigmoid(self.model(x))  # 前向传播：将输入x通过模型，并使用sigmoid激活函数


# 定义一个测试函数
def test():
    x = torch.randn((5, 3, 256, 256))  # 随机生成一个输入张量
    disc = Discriminator(in_channels=3)  # 创建判别器实例
    preds = disc(x)  # 将输入张量传递给判别器
    print(disc)  # 打印判别器结构
    print(preds.shape)  # 打印判别器的输出张量的形状


# 如果该脚本作为主程序执行，则调用测试函数
if __name__ == "__main__":
    test()
