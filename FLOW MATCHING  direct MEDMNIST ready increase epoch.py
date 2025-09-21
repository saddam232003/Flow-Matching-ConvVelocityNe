# Colab-ready: ConvVelocity (FlowMatching-style) demo for MedMNIST (noise-conditioned velocity matching)
# - Trains a noise-conditioned ConvVelocityNet to predict the velocity field v = (x_clean - x_noisy)/sigma
# - Sampling integrates the learned velocity over a descending sigma schedule (deterministic DDIM-like step)
# - Produces 9 generated images per dataset and saves 3x3 collages to /content/medmnist_generated/
# Author Dr. Muhammad Saddam Khokhar
# Paper-mapping summary:
#  - Training normalization: images normalized to [-1,1] (paper convention).
#  - Velocity target: matches the ConvVelocity concept (predicts vector field that pushes noisy x back to clean x).
#  - Sampling: discrete-time integrator approximates flow/ODE solver described in FlowMatching.
#
# Run as a single cell in Colab. Uses GPU if available.

!pip install --quiet medmnist pillow matplotlib tqdm torch torchvision

import os
import random
from tqdm import tqdm
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import math

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T

import medmnist
from medmnist import INFO

# -------------------------
# Setup / reproducibility / device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

OUT_DIR = "/content/medmnist_generated"
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# -------------------------
# Denormalize helper for visualization
# -------------------------
def denormalize_tensor_to_pil(x):
    """
    Convert tensor in [-1,1] (C,H,W) or (H,W) -> PIL RGB for display.
    """
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.array(x)
    if arr.ndim == 3 and arr.shape[0] in (1,3):
        arr = np.transpose(arr, (1,2,0))
    if np.issubdtype(arr.dtype, np.floating):
        mn, mx = arr.min(), arr.max()
        if mn < 0:
            arr = ((arr + 1.0) * 127.5).clip(0,255).astype(np.uint8)
        elif mx <= 1.0:
            arr = (arr * 255.0).clip(0,255).astype(np.uint8)
        else:
            arr = np.clip(arr,0,255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode='L').convert('RGB')
    else:
        pil = Image.fromarray(arr).convert('RGB')
    return pil

# -------------------------
# Dataset wrapper: medmnist -> tensors normalized to [-1,1]
# 3D volumes -> pick middle slice (paper choice)
# -------------------------
class MedMNISTTensor(Dataset):
    def __init__(self, medmnist_dataset, img_size=64):
        self.ds = medmnist_dataset
        # Use channel-length-aware normalization
        ch = getattr(self.ds, "channel", None)
        if ch is None:
            ch = INFO.get(self.ds.flag, {}).get('n_channels', 1) if hasattr(self.ds, 'flag') else 1
        mean = [0.5] * ch
        std = [0.5] * ch
        self.transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=Image.BILINEAR),
            T.ToTensor(),  # [0,1]
            T.Normalize(mean=mean, std=std)  # -> [-1,1]
        ])
        self.channel = ch

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        # medmnist typically returns (img,label)
        img = item[0] if isinstance(item, (tuple, list)) else item
        # handle numpy shapes and PIL
        if isinstance(img, np.ndarray):
            # volume (D,H,W)
            if img.ndim == 3 and img.shape[0] not in (1,3):
                img = Image.fromarray(img[img.shape[0] // 2].astype(np.uint8))
            else:
                # convert channels-first if needed
                if img.ndim == 3 and img.shape[0] in (1,3) and img.shape[0] < img.shape[1]:
                    img = np.transpose(img, (1,2,0))
                img = Image.fromarray(img.astype(np.uint8))
        elif not isinstance(img, Image.Image):
            img = Image.fromarray(np.array(img))
        x = self.transform(img)  # tensor in [-1,1], shape (C,H,W)
        return x

# -------------------------
# Noise conditional ConvVelocityNet
# - Input channels = image channels + 1 (sigma map)
# - Predicts velocity v with same number of image channels
# Paper mapping: velocity estimator that depends on noise level sigma
# -------------------------
class ConvVelocityNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=32):
        super().__init__()
        self.in_ch = in_ch
        # we expect an additional conditioning channel for sigma, so real input channels = in_ch + 1
        self.input_conv = nn.Conv2d(in_ch + 1, base_ch, kernel_size=3, padding=1)
        self.down1 = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1)
        self.down2 = nn.Conv2d(base_ch, base_ch*2, kernel_size=3, padding=1, stride=2)
        self.bot = nn.Conv2d(base_ch*2, base_ch*2, kernel_size=3, padding=1)
        self.up = nn.ConvTranspose2d(base_ch*2, base_ch, kernel_size=2, stride=2)
        self.merge = nn.Conv2d(base_ch*2, base_ch, kernel_size=3, padding=1)
        self.out = nn.Conv2d(base_ch, in_ch, kernel_size=3, padding=1)

        self.act = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(base_ch)
        self.bn2 = nn.BatchNorm2d(base_ch)
        self.bn3 = nn.BatchNorm2d(base_ch*2)
        self.bn4 = nn.BatchNorm2d(base_ch)
        self.tanh = nn.Tanh()

    def forward(self, x, sigma):
        """
        x: (B,C,H,W) in [-1,1]
        sigma: (B,) or (B,1,1,1) -> we will expand to (B,1,H,W) and concat as extra channel
        returns velocity v of shape (B,C,H,W)
        """
        if sigma.dim() == 1:
            sigma = sigma.view(-1,1,1,1)
        sigma_map = sigma.expand(-1,1,x.shape[2],x.shape[3])
        inp = torch.cat([x, sigma_map], dim=1)  # (B, C+1, H, W)
        h = self.act(self.bn1(self.input_conv(inp)))
        h1 = self.act(self.bn2(self.down1(h)))
        h2 = self.act(self.bn3(self.down2(h1)))
        b = self.act(self.bn3(self.bot(h2)))
        u = self.act(self.up(b))
        # if sizes match, concat with h1
        if u.shape[1] + h1.shape[1] == self.merge.in_channels:
            u = torch.cat([u, h1], dim=1)
        else:
            # project to desired channels if mismatch
            proj = nn.Conv2d(u.shape[1], self.merge.in_channels - h1.shape[1], kernel_size=1).to(u.device)
            u = torch.cat([proj(u), h1], dim=1)
        u = self.act(self.bn4(self.merge(u)))
        v = self.tanh(self.out(u))  # velocity bounded in [-1,1] (scaled; actual magnitude handled by sigma)
        return v

# -------------------------
# Training and sampling functions
# - Training objective: for random sigma ~ U(sigma_min, sigma_max)
#   create noisy image x_sigma = x0 + sigma * eps, target velocity v_target = (x0 - x_sigma) / sigma = -eps
#   Loss: MSE(v_pred, v_target).
# - Sampling: descending sigma schedule: start x_T ~ N(0, sigma_max), for each sigma compute v_pred and
#   estimate clean x0_hat = x - sigma * v_pred; then set x <- x0_hat (deterministic step). This approximates integrating
#   along the learned velocity field (paper: ODE/FlowMatching integrator).
# -------------------------
def train_on_dataset(flag,
                     max_train_samples=512,
                     img_size=64,
                     train_epochs=3,
                     batch_size=64,
                     sigma_min=0.01,
                     sigma_max=1.0):
    info = INFO[flag]
    pyclass = info.get("python_class", None)
    if pyclass is None:
        print(f"Skipping {flag}: no python_class in INFO")
        return

    # Resolve dataset class
    try:
        DataClass = getattr(medmnist, pyclass)
    except Exception:
        try:
            import medmnist.dataset as mds
            DataClass = getattr(mds, pyclass)
        except Exception:
            print(f"Skipping {flag}: class not found")
            return

    # instantiate (prefer val -> test -> train)
    split = 'val' if 'val' in ['train','val','test'] else 'train'
    try:
        ds = DataClass(split='val', download=True)
    except Exception:
        try:
            ds = DataClass(split='train', download=True)
        except Exception as e:
            print(f"Failed to load {flag}: {e}")
            return

    tensor_ds = MedMNISTTensor(ds, img_size=img_size)
    n_total = len(tensor_ds)
    if n_total == 0:
        print(f"No images for {flag}, skipping")
        return
    indices = list(range(n_total))
    if n_total > max_train_samples:
        indices = random.sample(indices, max_train_samples)
    sub = Subset(tensor_ds, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)

    # channels
    sample_x = tensor_ds[0]
    in_ch = sample_x.shape[0]

    # model (note: input conditioning channel handled inside model)
    model = ConvVelocityNet(in_ch=in_ch, base_ch=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    # train loop
    print(f"Training velocity model on {flag}: {len(sub)} samples, img {img_size}x{img_size}, ch={in_ch}")
    model.train()
    for epoch in range(train_epochs):
        total_loss = 0.0
        for xb in loader:
            xb = xb.to(device)  # clean images in [-1,1]
            B = xb.shape[0]
            # sample sigma per-sample
            sigma = torch.rand(B, device=device) * (sigma_max - sigma_min) + sigma_min  # uniform in [sigma_min, sigma_max]
            sigma = sigma.view(B,1,1,1)
            eps = torch.randn_like(xb)
            x_noisy = xb + sigma * eps
            # target velocity = (x_clean - x_noisy) / sigma = -eps
            v_target = (xb - x_noisy) / sigma
            # predict
            v_pred = model(x_noisy, sigma.view(B))
            loss = mse(v_pred, v_target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * B
        total_loss /= len(sub)
        print(f"  Epoch {epoch+1}/{train_epochs}  loss={total_loss:.6f}")

    # return trained model and metadata
    return model, in_ch

def sample_from_model(model, in_ch, img_size=64, sigma_min=0.01, sigma_max=1.0, steps=30, stochastic=False):
    """
    Deterministic DDIM-like integration using the learned velocity:
    - start x_T ~ N(0, sigma_max)
    - for sigma in descending schedule, compute v = model(x, sigma)
      x0_hat = x - sigma * v
      optionally add small noise for stochasticity; otherwise set x = x0_hat
    """
    model.eval()
    with torch.no_grad():
        # build schedule (descending)
        sigmas = np.linspace(sigma_max, sigma_min, steps)
        x = torch.randn(1, in_ch, img_size, img_size, device=device) * sigma_max  # initial noise
        for i in range(steps):
            sigma = float(sigmas[i])
            sigma_t = torch.tensor([sigma], device=device)
            v = model(x, sigma_t)  # predicted velocity
            x0_hat = x - sigma * v
            # deterministic update (DDIM-like)
            if i < steps - 1 and stochastic:
                # add small noise proportional to next sigma (optional)
                next_sigma = float(sigmas[i+1])
                noise = torch.randn_like(x) * next_sigma
                x = x0_hat + noise
            else:
                x = x0_hat
        # clamp to [-1,1]
        x = x.clamp(-1.0, 1.0)
        return x.cpu().squeeze(0)

# -------------------------
# Demo runner across MedMNIST 2D datasets (fast)
# -------------------------
flags = sorted(INFO.keys())
two_d_flags = [f for f in flags if isinstance(INFO[f].get('n_channels', None), int) and INFO[f]['n_channels'] in (1,3)]

print("Datasets selected for demo (2D):", two_d_flags)

# Hyperparams (tweak for quality vs speed)
max_train_samples = 256   # keep small for quick demo
img_size = 64
train_epochs = 2          # increase for better results
batch_size = 64
sigma_min = 0.01
sigma_max = 0.8
sampling_steps = 30

for f in two_d_flags:
    try:
        trained = train_on_dataset(f,
                                   max_train_samples=max_train_samples,
                                   img_size=img_size,
                                   train_epochs=train_epochs,
                                   batch_size=batch_size,
                                   sigma_min=sigma_min,
                                   sigma_max=sigma_max)
        if trained is None:
            continue
        model, in_ch = trained
        # generate 9 images from the model
        pil_imgs = []
        for i in range(9):
            xgen = sample_from_model(model, in_ch, img_size=img_size,
                                     sigma_min=sigma_min, sigma_max=sigma_max,
                                     steps=sampling_steps, stochastic=False)
            pil = denormalize_tensor_to_pil(xgen)
            pil_imgs.append(pil)

        # Make 3x3 collage
        thumb_size = (128,128)
        thumbs = [im.resize(thumb_size, Image.BILINEAR) for im in pil_imgs]
        collage = Image.new('RGB', (3 * thumb_size[0], 3 * thumb_size[1]), color=(0,0,0))
        for idx, im in enumerate(thumbs):
            r = idx // 3
            c = idx % 3
            collage.paste(im, (c * thumb_size[0], r * thumb_size[1]))

        out_path = os.path.join(OUT_DIR, f"{f}_convvelocity_generated_collage.png")
        collage.save(out_path)
        print(f"Saved generated collage for {f} -> {out_path}")

    except Exception as e:
        print(f"Error on {f}: {e}")

print("\nDone. Collages saved to:", OUT_DIR)
