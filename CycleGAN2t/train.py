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


def train_fn(disc_A, disc_B, gen_A, gen_B, loader, opt_disc, opt_gen, L1, MSE, d_scaler, g_scaler):

    loop = tqdm(loader, leave=True)

    for idx, (A, B) in enumerate(loop):
        A = A.to(config.DEVICE)
        B = B.to(config.DEVICE)

        # 训练判别器 A B
        with torch.cuda.amp.autocast():
            # 分别使用判别器真实图像A，以及生成的假图像fake_A进行前向传播，得到判别器对真实图像和假图像的输出。
            fake_A = gen_A(B)
            D_A_real = disc_A(A)
            D_A_fake = disc_A(fake_A.detach())
            # 真实图像的结果与1比较，假图像的结果与0比较，计算均方误差。
            D_A_real_loss = MSE(D_A_real, torch.ones_like(D_A_real))
            D_A_fake_loss = MSE(D_A_fake, torch.zeros_like(D_A_fake))
            D_A_loss = D_A_real_loss + D_A_fake_loss

            # # 分别使用判别器真实图像B，以及生成的假图像fake_B进行前向传播，得到判别器对真实图像和假图像的输出。
            fake_B = gen_B(A)
            D_B_real = disc_B(B)
            D_B_fake = disc_B(fake_B.detach())
            # 真实图像的结果与1比较，假图像的结果与0比较，计算均方误差。
            D_B_real_loss = MSE(D_B_real, torch.ones_like(D_B_real))
            D_B_fake_loss = MSE(D_B_fake, torch.zeros_like(D_B_fake))
            D_B_loss = D_B_real_loss + D_B_fake_loss

            D_loss = (D_A_loss + D_B_loss) / 2

        # 梯度下降更新。
        opt_disc.zero_grad()
        d_scaler.scale(D_loss).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # 训练生成器 A B
        with torch.cuda.amp.autocast():
            # adversarial loss for both generators
            D_A_fake = disc_A(fake_A) # 获得判别器对fake_A的判定
            D_B_fake = disc_B(fake_B) # 获得判别器对fake_B的判定
            # 判定值与1比较，希望接近A，这样说明生成的图像更像A域的图像
            loss_G_A = MSE(D_A_fake, torch.ones_like(D_A_fake))
            loss_G_B = MSE(D_B_fake, torch.ones_like(D_B_fake))

            # cycle loss
            cycle_B = gen_B(fake_A)
            cycle_A = gen_A(fake_B)
            # 计算经过一圈循环后生成的图片和原图的差距，差距越小，说明图像在生成过程总损失的信息越少。
            cycle_B_loss = L1(B, cycle_B)
            cycle_A_loss = L1(A, cycle_A)

            # identity loss (remove these for efficiency if you set lambda_identity=0)
            # 防止生成一个一样的？？
            identity_B = gen_B(B)
            identity_A = gen_A(A)
            identity_B_loss = L1(B, identity_B)
            identity_A_loss = L1(A, identity_A)

            G_loss = (  # 6个loss
                    loss_G_A
                    + loss_G_B
                    + cycle_B_loss * config.LAMBDA_CYCLE
                    + cycle_A_loss * config.LAMBDA_CYCLE
                    + identity_B_loss * config.LAMBDA_IDENTITY
                    + identity_A_loss * config.LAMBDA_IDENTITY
            )

        opt_gen.zero_grad()
        g_scaler.scale(G_loss).backward()
        g_scaler.step(opt_gen)
        g_scaler.update()

    # 保存生成的图片，和真实的图片
    if idx % 1 == 0:
        save_image(fake_A * 0.5 + 0.5, f"saved_images/fake_A_{idx}.png")
        save_image(fake_B * 0.5 + 0.5, f"saved_images/fake_B_{idx}.png")
        save_image(A * 0.5 + 0.5, f"saved_images/A_{idx}.png")
        save_image(B * 0.5 + 0.5, f"saved_images/B_{idx}.png")

    loop.set_postfix(A_real=D_A_real_loss / (idx + 1), A_fake=D_A_fake_loss / (idx + 1))


def main():
    # 初始化判别器
    disc_A = Discriminator(in_channels=3).to(config.DEVICE)
    disc_B = Discriminator(in_channels=3).to(config.DEVICE)
    print("判别器初始化完成")
    # 初始化生成器
    gen_B = Generator(img_channels=3).to(config.DEVICE)
    gen_A = Generator(img_channels=3).to(config.DEVICE)
    print("生成器初始化完成")
    # 定义判别器的优化器
    opt_disc = optim.Adam(
        list(disc_A.parameters()) + list(disc_B.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.5, 0.999),
    )
    # 定义生成器的优化器
    opt_gen = optim.Adam(
        list(gen_A.parameters()) + list(gen_B.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.5, 0.999),
    )
    print("优化器定义完成")

    # 定义损失函数
    L1 = nn.L1Loss()
    MSE = nn.MSELoss()
    print("损失函数初始化完成")

    # 如果需要，加载预训练模型的检查点
    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_GEN_A, gen_A, opt_gen, config.LEARNING_RATE)
        load_checkpoint(config.CHECKPOINT_GEN_B, gen_B, opt_gen, config.LEARNING_RATE)
        load_checkpoint(config.CHECKPOINT_DISC_A, disc_A, opt_disc, config.LEARNING_RATE)
        load_checkpoint(config.CHECKPOINT_DISC_B, disc_B, opt_disc, config.LEARNING_RATE)
        print("预训练模型已加载")

    # 加载训练数据集
    train_dataset = ABDataset(
        root_A=config.TRAIN_DIR + "/A", root_B=config.TRAIN_DIR + "/B", transform=config.transforms
    )

    # 加载验证数据集
    val_dataset = ABDataset(
        root_A=config.VAL_DIR + "/A", root_B=config.VAL_DIR + "/B", transform=config.transforms
    )

    # 创建训练数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    print("train数据集加载成功")

    # 创建验证数据加载器
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
    )
    print("test数据集加载成功")

    # 初始化混合精度训练的梯度缩放器
    g_scaler = torch.cuda.amp.GradScaler()
    d_scaler = torch.cuda.amp.GradScaler()

    print("训练开始")
    # 开始训练循环
    for epoch in range(config.NUM_EPOCHS):
        train_fn(disc_A, disc_B, gen_A, gen_B, train_loader, opt_disc, opt_gen, L1, MSE, d_scaler, g_scaler)

        # 如果需要，保存模型的检查点
        if config.SAVE_MODEL:
            save_checkpoint(gen_A, opt_gen, filename=config.CHECKPOINT_GEN_A)
            save_checkpoint(gen_B, opt_gen, filename=config.CHECKPOINT_GEN_B)
            save_checkpoint(disc_A, opt_disc, filename=config.CHECKPOINT_DISC_A)
            save_checkpoint(disc_B, opt_disc, filename=config.CHECKPOINT_DISC_B)


if __name__ == "__main__":
    main()
