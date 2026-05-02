
"""
Created on Sun Sep 21 19:54:12 2025

@author: FAIZALs
"""

"""
Train DCGAN on Stargardt images (100 real) and generate 50 synthetic images.
Input:  "D:\project\in\OIP.webp"\
Output: "D:\project\out"
"""

import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.utils as vutils
from torch.utils.data import DataLoader

image_size = 64
latent_dim = 100
batch_size = 16
num_epochs = 10
channels = 3 
lr = 0.0002

input_dir = r"D:\project\in"
output_dir = r"D:\project\out"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Using device: {device}")


transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * channels, [0.5] * channels)
])

dataset = datasets.ImageFolder(root=input_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
print(f" Loaded {len(dataset)} images")


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels, 128, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)


netG = Generator().to(device)
netD = Discriminator().to(device)
criterion = nn.BCELoss()
optimizerG = torch.optim.Adam(netG.parameters(), lr=lr)
optimizerD = torch.optim.Adam(netD.parameters(), lr=lr)


print("Training started...")
for epoch in range(num_epochs):
    for i, (real_images, _) in enumerate(dataloader):
        b_size = real_images.size(0)
        real_images = real_images.to(device)

       
        netD.zero_grad()

        # Real images
        output_real = netD(real_images)
        real_labels = torch.ones_like(output_real, device=device)
        loss_real = criterion(output_real, real_labels)

        # Fake images
        noise = torch.randn(b_size, latent_dim, 1, 1, device=device)
        fake_images = netG(noise)
        output_fake = netD(fake_images.detach())
        fake_labels = torch.zeros_like(output_fake, device=device)
        loss_fake = criterion(output_fake, fake_labels)

        # Total discriminator loss
        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizerD.step()

       
        netG.zero_grad()
        output_gen = netD(fake_images)
        gen_labels = torch.ones_like(output_gen, device=device)  # Try to fool D
        loss_G = criterion(output_gen, gen_labels)
        loss_G.backward()
        optimizerG.step()

    print(f"[Epoch {epoch+1}/{num_epochs}] Loss_D: {loss_D:.4f} | Loss_G: {loss_G:.4f}")

print("Training complete.")


print(" Generating synthetic images...")
netG.eval()
with torch.no_grad():
    noise = torch.randn(50, latent_dim, 1, 1, device=device)
    fake_images = netG(noise)
    for i in range(50):
        path = os.path.join(output_dir, f"synthetic_{i+1}.png")
        vutils.save_image(fake_images[i], path, normalize=True)

print(f"50 synthetic images saved in: {output_dir}")