# ================================================================
# ✅ Flow Matching for CT-like images (ChestMNIST proxy)
# Live training curves + FID/LPIPS/SSIM + Layerwise heatmaps +
# Channel deviation barplots (auto-saved each epoch)
# Run in Google Colab (Runtime -> Change runtime type -> GPU)
# ================================================================

# 1) Install dependencies
!pip install -q medmnist lpips torchmetrics scikit-image

# 2) Imports
import os, math, random, shutil
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, utils
import matplotlib.pyplot as plt
import numpy as np
from medmnist import INFO, ChestMNIST
import lpips
from torchmetrics.image.fid import FrechetInceptionDistance
from skimage.metrics import structural_similarity as ssim
import pandas as pd
from PIL import Image

# 3) Repro + folders
seed = 42
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
root_dir = "/content/data"
os.makedirs(root_dir, exist_ok=True)
os.makedirs("gen_images", exist_ok=True)
os.makedirs("viz/heatmaps", exist_ok=True)
os.makedirs("viz/chdev", exist_ok=True)

# 4) Dataset (ChestMNIST as CT-like proxy, 1-channel)
data_flag = 'chestmnist'
info = INFO[data_flag]
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5], std=[.5])  # -> [-1,1]
])
trainset = ChestMNIST(root=root_dir, split='train', transform=transform, download=True)
testset  = ChestMNIST(root=root_dir, split='test',  transform=transform, download=True)
train_loader = DataLoader(trainset, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
test_loader  = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

# 5) Model: ConvVelocityNet (Flow Matching velocity network)
class ConvVelocityNet(nn.Module):
    def __init__(self, in_ch=1, channels=[64,128,128]):
        super().__init__()
        self.time_emb = nn.Sequential(nn.Linear(1,128), nn.ReLU(), nn.Linear(128,128))
        self.conv1 = nn.Conv2d(in_ch+1, channels[0], 3, padding=1)
        self.conv2 = nn.Conv2d(channels[0], channels[1], 3, padding=1)
        self.conv3 = nn.Conv2d(channels[1], channels[2], 3, padding=1)
        self.conv4 = nn.Conv2d(channels[2], in_ch, 3, padding=1)
        self.act = nn.ReLU()

    def forward(self, x, t):
        # x: (B, 1, H, W) in [-1,1], t: (B,) in [0,1]
        te = self.time_emb(t.unsqueeze(-1))            # (B,128)
        te = te.unsqueeze(-1).unsqueeze(-1)            # (B,128,1,1)
        te = te.repeat(1,1,x.shape[2],x.shape[3])      # broadcast
        te = te[:, :1, :, :]                           # single channel
        inp = torch.cat([x, te], dim=1)
        h1 = self.act(self.conv1(inp))
        h2 = self.act(self.conv2(h1))
        h3 = self.act(self.conv3(h2))
        out = self.conv4(h3)
        # stash for hooks-less access if needed
        self._last_feats = {'conv1': h1, 'conv2': h2, 'conv3': h3}
        return out

# 6) Utilities: training, sampling, metrics, viz
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ConvVelocityNet().to(device)
opt = optim.Adam(model.parameters(), lr=1e-4)
mse = nn.MSELoss()

def sample_noise(shape):
    return torch.randn(shape, device=device)

def train_epoch(model, loader, opt):
    model.train()
    total_loss = 0.0
    for x, _ in loader:
        x = x.to(device)                       # real target x1 in [-1,1]
        b = x.shape[0]
        x0 = sample_noise(x.shape)             # noise
        t = torch.rand(b, device=device)
        xt = (1-t).view(-1,1,1,1)*x0 + t.view(-1,1,1,1)*x
        ut = x - x0
        pred = model(xt, t)
        loss = mse(pred, ut)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item()*b
    return total_loss/len(loader.dataset)

@torch.no_grad()
def sample(model, n_samples=64, steps=100, size=(1,128,128)):
    model.eval()
    x = torch.randn((n_samples,)+size, device=device)
    t_vals = torch.linspace(0,1,steps, device=device)
    dt = 1.0/steps
    for ti in t_vals:
        t_vec = torch.full((n_samples,), float(ti), device=device)
        v = model(x, t_vec)
        x = x + v*dt
    return x.clamp(-1,1)

# Metrics
loss_fn_alex = lpips.LPIPS(net='alex').to(device)
fid_metric = FrechetInceptionDistance(normalize=True).to(device)

def _to_01(x):  # [-1,1] -> [0,1]
    return (x*0.5+0.5).clamp(0,1)

def compute_metrics(gen_imgs, real_imgs):
    # gen_imgs, real_imgs: [-1,1]
    # LPIPS expects [-1,1]
    lp = loss_fn_alex(gen_imgs.to(device), real_imgs.to(device)).mean().item()

    # FID expects [0,1], 3-ch; repeat channels
    gen01 = _to_01(gen_imgs)
    real01 = _to_01(real_imgs)
    gen3  = gen01.repeat(1,3,1,1)
    real3 = real01.repeat(1,3,1,1)
    fid_metric.reset()
    fid_metric.update(gen3.to(device), real=True)
    fid_metric.update(real3.to(device), real=False)
    fid_val = fid_metric.compute().item()

    # SSIM on first 10
    gnp = gen01[:10].cpu().numpy()
    rnp = real01[:10].cpu().numpy()
    ssim_vals = [ssim(rnp[i,0], gnp[i,0], data_range=1.0) for i in range(len(gnp))]
    return fid_val, lp, float(np.mean(ssim_vals))

# Interpretability: layerwise heatmaps & channel deviation barplots
@torch.no_grad()
def layerwise_heatmaps(model, imgs, prefix="epochX", layers=("conv1","conv2","conv3")):
    """
    imgs: tensor (B,1,H,W) in [-1,1]. We forward with t=1 to keep time fixed.
    Saves one heatmap per layer (mean |activation| across channels), side-by-side with original.
    """
    model.eval()
    b = min(imgs.shape[0], 4)  # visualize first 4
    x = imgs[:b].to(device)
    t = torch.ones(b, device=device)
    _ = model(x, t)  # run to populate model._last_feats
    feats = model._last_feats

    x01 = _to_01(x).cpu().numpy()

    for lname in layers:
        f = feats[lname].detach().abs().mean(dim=1, keepdim=True)  # (B,1,H,W)
        f01 = (f - f.min()) / (f.max() - f.min() + 1e-8)
        f01 = f01.cpu().numpy()
        # Save B panels for this layer
        fig, axes = plt.subplots(b, 2, figsize=(6, 3*b))
        for i in range(b):
            axes[i,0].imshow(x01[i,0], cmap='gray'); axes[i,0].set_title("Input"); axes[i,0].axis('off')
            axes[i,1].imshow(x01[i,0], cmap='gray'); 
            axes[i,1].imshow(f01[i,0], alpha=0.5); 
            axes[i,1].set_title(f"{lname} heatmap"); axes[i,1].axis('off')
        plt.tight_layout()
        outp = f"viz/heatmaps/{prefix}_{lname}_heatmaps.png"
        plt.savefig(outp, dpi=150)
        plt.close()

@torch.no_grad()
def channel_deviation_barplot(model, real_imgs, gen_imgs, layer="conv3", prefix="epochX"):
    """
    Compares per-channel mean activations on real vs generated images for a chosen layer.
    Saves a barplot of top-20 absolute deviations and a CSV.
    """
    model.eval()
    k = min(real_imgs.shape[0], gen_imgs.shape[0], 32)
    r = real_imgs[:k].to(device)
    g = gen_imgs[:k].to(device)
    t = torch.ones(k, device=device)

    # forward real
    _ = model(r, t)
    rfeat = model._last_feats[layer].detach()  # (B,C,H,W)
    rmean = rfeat.mean(dim=(0,2,3))            # (C,)

    # forward generated
    _ = model(g, t)
    gfeat = model._last_feats[layer].detach()
    gmean = gfeat.mean(dim=(0,2,3))

    dev = (rmean - gmean).abs().cpu().numpy()
    idx = np.argsort(-dev)[:20]
    top_dev = dev[idx]

    # Plot
    plt.figure(figsize=(8,4))
    plt.bar(range(len(idx)), top_dev)
    plt.xticks(range(len(idx)), [f"ch{int(i)}" for i in idx], rotation=45, ha='right')
    plt.ylabel("Abs mean activation deviation")
    plt.title(f"Top-20 channel deviations ({layer})")
    plt.tight_layout()
    outp_plot = f"viz/chdev/{prefix}_{layer}_top20.png"
    plt.savefig(outp_plot, dpi=150)
    plt.close()

    # CSV
    df = pd.DataFrame({"channel": idx, "abs_dev": top_dev})
    outp_csv = f"viz/chdev/{prefix}_{layer}_top20.csv"
    df.to_csv(outp_csv, index=False)

# 7) Training loop with live curves + interpretability per epoch
epochs = 10
losses, fids, lpips_scores, ssims = [], [], [], []

for e in range(epochs):
    # ---- train one epoch
    loss = train_epoch(model, train_loader, opt)
    losses.append(loss)

    # ---- sample for metrics/viz
    gen = sample(model, n_samples=64, steps=75)  # [-1,1]
    utils.save_image(_to_01(gen), f"gen_images/generated_epoch{e+1}.png", nrow=8)

    # small real batch
    real_batch = next(iter(test_loader))[0][:64].to(device)  # [-1,1]

    # ---- metrics
    fid_val, lp_val, ssim_val = compute_metrics(gen[:32], real_batch[:32])
    fids.append(fid_val); lpips_scores.append(lp_val); ssims.append(ssim_val)

    # ---- interpretability: heatmaps + ch-dev barplot
    layerwise_heatmaps(model, real_batch, prefix=f"epoch{e+1}_real")
    layerwise_heatmaps(model, gen,        prefix=f"epoch{e+1}_gen")
    channel_deviation_barplot(model, real_batch, gen, layer="conv3", prefix=f"epoch{e+1}")

    # ---- logs
    print(f"Epoch {e+1}/{epochs} | Loss={loss:.4f} | FID={fid_val:.3f} | LPIPS={lp_val:.3f} | SSIM={ssim_val:.3f}")

    # ---- live curves
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(losses, label="Train Loss"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(fids, label="FID")
    plt.plot(lpips_scores, label="LPIPS")
    plt.plot(ssims, label="SSIM")
    plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout()
    plt.show()

    # checkpoint
    torch.save(model.state_dict(), f"model_epoch{e+1}.pt")

# 8) Final logs
df = pd.DataFrame({
    "epoch": list(range(1,epochs+1)),
    "loss": losses,
    "FID": fids,
    "LPIPS": lpips_scores,
    "SSIM": ssims
})
df.to_csv("metrics_log.csv", index=False)

print("✅ Done. Files saved:")
print(" - gen_images/generated_epoch*.png")
print(" - viz/heatmaps/epoch*_real_*_heatmaps.png and epoch*_gen_*_heatmaps.png")
print(" - viz/chdev/epoch*_conv3_top20.png and .csv")
print(" - metrics_log.csv, model_epoch*.pt")
