import os
import numpy as np
from glob import glob
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# -------------------------------
# 1. Dataset Class
# -------------------------------
class DepthDataset(Dataset):
    def __init__(self, image_paths, depth_paths, transform=None):
        self.image_paths = image_paths
        self.depth_paths = depth_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        depth = Image.open(self.depth_paths[idx]).convert('L')  # grayscale depth map

        if self.transform:
            img = self.transform(img)
            depth = self.transform(depth)
        
        return img, depth

# -------------------------------
# 2. Transformations
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# -------------------------------
# 3. Load Dataset
# -------------------------------
# Replace with actual Kaggle dataset paths
image_paths = sorted(glob("path_to_images/*.png"))
depth_paths = sorted(glob("path_to_depths/*.png"))

dataset = DepthDataset(image_paths, depth_paths, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# -------------------------------
# 4. Modified U-Net
# -------------------------------
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        
        self.enc1 = conv_block(in_channels, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)
        self.enc4 = conv_block(256, 512)
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.dec4 = conv_block(512+256, 256)
        self.dec3 = conv_block(256+128, 128)
        self.dec2 = conv_block(128+64, 64)
        self.dec1 = nn.Conv2d(64, out_channels, kernel_size=1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        d4 = self.dec4(torch.cat([self.up(e4), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e1], dim=1))
        out = self.dec1(self.up(d2))
        return out

# -------------------------------
# 5. Training Setup
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
num_epochs = 20

# -------------------------------
# 6. Training Loop
# -------------------------------
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for imgs, depths in train_loader:
        imgs, depths = imgs.to(device), depths.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, depths)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * imgs.size(0)
    
    train_loss /= len(train_loader.dataset)
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, depths in val_loader:
            imgs, depths = imgs.to(device), depths.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, depths)
            val_loss += loss.item() * imgs.size(0)
    val_loss /= len(val_loader.dataset)
    
    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

print("Training complete!")
