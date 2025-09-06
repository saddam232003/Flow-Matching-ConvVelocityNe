# ================================================================
# Flow Matching Multi-Modality Demo (CT, MRI(3D), PET, US, X-RAY)
# - Set MODALITY = "CT" / "MRI" / "PET" / "US" / "XRAY"
# - Run in Google Colab (GPU recommended)
# ================================================================

# 0) CHOOSE MODALITY
MODALITY = "MRI"   # change to "CT", "MRI", "PET", "US", or "XRAY"

# 1) Install dependencies
!pip install -q medmnist lpips torchmetrics scikit-image

# 2) Imports
import os, math, random, shutil, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, utils

from medmnist import INFO
import lpips
from torchmetrics.image.fid import FrechetInceptionDistance
from skimage.metrics import structural_similarity as ssim

# 3) Repro + folders
seed = 42
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
os.makedirs("/content/data", exist_ok=True)
os.makedirs("gen_images", exist_ok=True)
os.makedirs("viz/heatmaps", exist_ok=True)
os.makedirs("viz/chdev", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 4) Modality -> dataset mapping (medmnist proxies)
# You can replace these with your own data loaders.
if MODALITY == "CT":
    from medmnist import ChestMNIST
    DataClass = ChestMNIST
    DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
    IMG_SIZE = (128,128); IS_3D=False
elif MODALITY == "MRI":
    # OrganMNIST3D is a 3D proxy in medmnist
    try:
        from medmnist import OrganMNIST3D
        DataClass = OrganMNIST3D
        DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
        IMG_SIZE = (64,64,64); IS_3D=True   # 3D volume size (we will resize)
    except Exception:
        print("OrganMNIST3D not found in medmnist version. Falling back to OrganMNIST (2D)."); 
        from medmnist import OrganMNIST
        DataClass = OrganMNIST
        DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
        IMG_SIZE = (128,128); IS_3D=False
elif MODALITY == "PET":
    from medmnist import PathMNIST
    DataClass = PathMNIST
    DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
    IMG_SIZE = (128,128); IS_3D=False
elif MODALITY == "US":
    from medmnist import OrganMNIST
    DataClass = OrganMNIST
    DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
    IMG_SIZE = (128,128); IS_3D=False
elif MODALITY == "XRAY":
    from medmnist import ChestMNIST
    DataClass = ChestMNIST
    DATA_ARGS = {"root":"/content/data", "split":"train", "download":True}
    IMG_SIZE = (128,128); IS_3D=False
else:
    raise ValueError("Unknown MODALITY")

# 5) Transforms & DataLoader helpers
if IS_3D:
    # medmnist OrganMNIST3D returns numpy arrays (D,H,W,C?) but medmnist wrappers vary.
    # We'll load using the dataset's default and postprocess.
    def make_3d_transform():
        # placeholder normalization for volumes; adapt to your data range
        def _to_tensor(x):
            # x is numpy array shape (depth, height, width, channel?) or (1,D,H,W)
            arr = np.array(x).astype(np.float32)
            if arr.ndim == 4:  # (D,H,W,1)
                arr = np.squeeze(arr, axis=-1)
            # resize to desired IMG_SIZE (D,H,W)
            import scipy.ndimage as ndi
            z_factor = IMG_SIZE[0] / arr.shape[0]
            y_factor = IMG_SIZE[1] / arr.shape[1]
            x_factor = IMG_SIZE[2] / arr.shape[2]
            arr = ndi.zoom(arr, (z_factor, y_factor, x_factor), order=1)
            # normalize to [-1,1]
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            arr = arr * 2 - 1
            return torch.from_numpy(arr).unsqueeze(0)  # (1,D,H,W)
        return _to_tensor
    transform = make_3d_transform()
else:
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])  # -> [-1,1]
    ])

# Build datasets & loaders (using simple medmnist wrappers)
if IS_3D:
    # medmnist 3D dataset class may return (volume, label)
    dataset_train = DataClass(root="/content/data", split='train', transform=transform, download=True)
    dataset_test  = DataClass(root="/content/data", split='test',  transform=transform, download=True)
    train_loader = DataLoader(dataset_train, batch_size=2, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(dataset_test,  batch_size=2, shuffle=False, num_workers=2, pin_memory=True)
else:
    dataset_train = DataClass(root="/content/data", split='train', transform=transform, download=True)
    dataset_test  = DataClass(root="/content/data", split='test',  transform=transform, download=True)
    train_loader = DataLoader(dataset_train, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(dataset_test,  batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

print(f"Loaded dataset ({MODALITY}), IS_3D={IS_3D}")

# 6) Model definitions: 2D and 3D ConvVelocityNet
class ConvVelocityNet2D(nn.Module):
    def __init__(self, in_ch=1, channels=[64,128,128]):
        super().__init__()
        self.time_emb = nn.Sequential(nn.Linear(1,128), nn.ReLU(), nn.Linear(128,128))
        self.conv1 = nn.Conv2d(in_ch+1, channels[0], 3, padding=1)
        self.conv2 = nn.Conv2d(channels[0], channels[1], 3, padding=1)
        self.conv3 = nn.Conv2d(channels[1], channels[2], 3, padding=1)
        self.conv4 = nn.Conv2d(channels[2], in_ch, 3, padding=1)
        self.act = nn.ReLU()
    def forward(self, x, t):
        te = self.time_emb(t.unsqueeze(-1))
        te = te.unsqueeze(-1).unsqueeze(-1)
        te = te.repeat(1,1,x.shape[2],x.shape[3])
        te = te[:, :1, :, :]
        inp = torch.cat([x, te], dim=1)
        h1 = self.act(self.conv1(inp))
        h2 = self.act(self.conv2(h1))
        h3 = self.act(self.conv3(h2))
        out = self.conv4(h3)
        self._last_feats = {'conv1': h1, 'conv2': h2, 'conv3': h3}
        return out

class ConvVelocityNet3D(nn.Module):
    def __init__(self, in_ch=1, channels=[32,64,64]):
        super().__init__()
        self.time_emb = nn.Sequential(nn.Linear(1,128), nn.ReLU(), nn.Linear(128,128))
        self.conv1 = nn.Conv3d(in_ch+1, channels[0], 3, padding=1)
        self.conv2 = nn.Conv3d(channels[0], channels[1], 3, padding=1)
        self.conv3 = nn.Conv3d(channels[1], channels[2], 3, padding=1)
        self.conv4 = nn.Conv3d(channels[2], in_ch, 3, padding=1)
        self.act = nn.ReLU()
    def forward(self, x, t):
        # x: (B,1,D,H,W), t: (B,)
        te = self.time_emb(t.unsqueeze(-1))
        te = te.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        te = te.repeat(1,1,x.shape[2],x.shape[3],x.shape[4])
        te = te[:, :1, ...]
        inp = torch.cat([x, te], dim=1)
        h1 = self.act(self.conv1(inp))
        h2 = self.act(self.conv2(h1))
        h3 = self.act(self.conv3(h2))
        out = self.conv4(h3)
        self._last_feats = {'conv1': h1, 'conv2': h2, 'conv3': h3}
        return out

# instantiate model
if IS_3D:
    model = ConvVelocityNet3D(in_ch=1).to(device)
else:
    model = ConvVelocityNet2D(in_ch=1).to(device)

opt = optim.Adam(model.parameters(), lr=1e-4)
mse = nn.MSELoss()

# 7) Modality-specific helpers
def anscombe_transform(x):
    # x: torch tensor (values >=0)
    return 2.0 * torch.sqrt(x + 3/8.0)
def anscombe_inverse(y):
    # approximate inverse (Mäkitalo & Foi refined inverse can be used)
    return (y/2.0)**2 - 3/8.0

def local_speckle_variance(img, patch=7):
    # img: (B,1,H,W) in [-1,1], compute sliding local variance (per image)
    pad = patch//2
    import torch.nn.functional as F
    x = (img*0.5+0.5)  # [0,1]
    mean = F.avg_pool2d(x, kernel_size=patch, stride=1, padding=pad)
    mean_sq = F.avg_pool2d(x*x, kernel_size=patch, stride=1, padding=pad)
    var = mean_sq - mean*mean
    return var

# 8) Samplers, training, metrics, viz (2D and 3D aware)
def sample_noise(shape):
    return torch.randn(shape, device=device)

@torch.no_grad()
def sample_2d(model, n_samples=64, steps=100, size=(1,128,128)):
    model.eval()
    x = torch.randn((n_samples,)+size, device=device)
    t_vals = torch.linspace(0,1,steps, device=device)
    dt = 1.0/steps
    for ti in t_vals:
        t_vec = torch.full((n_samples,), float(ti), device=device)
        v = model(x, t_vec)
        x = x + v*dt
    return x.clamp(-1,1)

@torch.no_grad()
def sample_3d(model, n_samples=4, steps=100, size=(1,64,64,64)):
    model.eval()
    x = torch.randn((n_samples,)+size, device=device)
    t_vals = torch.linspace(0,1,steps, device=device)
    dt = 1.0/steps
    for ti in t_vals:
        t_vec = torch.full((n_samples,), float(ti), device=device)
        v = model(x, t_vec)
        x = x + v*dt
    return x.clamp(-1,1)

# Metrics setup (LPIPS, FID)
loss_fn_alex = lpips.LPIPS(net='alex').to(device)
fid_metric = FrechetInceptionDistance(normalize=True).to(device)

def _to_01(x): return (x*0.5+0.5).clamp(0,1)

def compute_metrics_2d(gen, real):
    # gen, real in [-1,1], 4D tensors
    n = min(gen.shape[0], real.shape[0])
    gen_b = gen[:n]; real_b = real[:n]
    lp = loss_fn_alex(gen_b.to(device), real_b.to(device)).mean().item()
    gen3 = _to_01(gen_b).repeat(1,3,1,1).to(device)
    real3 = _to_01(real_b).repeat(1,3,1,1).to(device)
    fid_metric.reset(); fid_metric.update(gen3, real=True); fid_metric.update(real3, real=False)
    fid = fid_metric.compute().item()
    # SSIM on first min(10,n) pairs
    gn = _to_01(gen_b).cpu().numpy(); rn = _to_01(real_b).cpu().numpy()
    ssim_vals = [ssim(rn[i,0], gn[i,0], data_range=1.0) for i in range(min(10, n))]
    return fid, lp, float(np.mean(ssim_vals))

def compute_metrics_3d(gen_vols, real_vols):
    # For 3D, compute metrics on central axial slice per volume
    gen_slices = gen_vols[..., gen_vols.shape[3]//2, :, :] if False else None
    # simpler: extract center slice along depth dimension index D//2
    g_center = gen_vols[:,:,gen_vols.shape[2]//2,:,:]  # (B,1,H,W)
    r_center = real_vols[:,:,real_vols.shape[2]//2,:,:]
    return compute_metrics_2d(g_center, r_center)

# Layerwise heatmaps (2D and 3D central slice)
@torch.no_grad()
def save_layer_heatmaps(model, imgs, prefix="epochX", layers=("conv1","conv2","conv3")):
    model.eval()
    b = min(4, imgs.shape[0])
    if IS_3D:
        # imgs shape (B,1,D,H,W) ; take central slice for visualization
        x = imgs[:b].to(device)
        t = torch.ones(b, device=device)
        _ = model(x, t)
        feats = model._last_feats
        # x01 central slice
        x01 = _to_01(x)[:,:,:,(x.shape[3]//2),:].cpu().numpy()  # careful indexing depending on shape
        # above indexing might not be perfect for all datasets; try alternate selection
        x01 = _to_01(x).cpu().numpy()  # fallback
        # we'll show central axial slice manually below per sample
    else:
        x = imgs[:b].to(device)
        t = torch.ones(b, device=device)
        _ = model(x, t)
        feats = model._last_feats
        x01 = _to_01(x).cpu().numpy()

    for lname in layers:
        f = feats[lname].detach().abs()
        if IS_3D:
            # f: (B,C,D,H,W) -> collapse channels -> take central depth
            cd = f.shape[2]//2
            fm = f.mean(dim=1)[:,:,cd,:,:].cpu().numpy()  # (B,H,W)
        else:
            fm = f.mean(dim=1).cpu().numpy()  # (B,H,W)
        # save per-sample overlay
        for i in range(min(b, fm.shape[0])):
            fig, ax = plt.subplots(1,2, figsize=(6,3))
            if IS_3D:
                # attempt to get central slice image
                src = _to_01(imgs[i])  # (1,D,H,W) or (1,H,W)
                if src.ndim == 4:
                    src_slice = src[0, src.shape[1]//2, :, :].cpu().numpy()
                else:
                    src_slice = src[0].cpu().numpy()
            else:
                src_slice = x01[i,0]
            ax[0].imshow(src_slice, cmap='gray'); ax[0].axis('off'); ax[0].set_title("Input")
            ax[1].imshow(src_slice, cmap='gray'); ax[1].imshow(fm[i], alpha=0.5); ax[1].axis('off'); ax[1].set_title(f"{lname}")
            outp = f"viz/heatmaps/{prefix}_{lname}_sample{i}.png"
            plt.savefig(outp, dpi=150, bbox_inches='tight'); plt.close()

@torch.no_grad()
def save_channel_deviation(model, real_imgs, gen_imgs, layer="conv3", prefix="epochX"):
    # compute per-channel mean activation real vs gen and save top-20 deviations
    model.eval()
    k = min(32, real_imgs.shape[0], gen_imgs.shape[0])
    if IS_3D:
        r = real_imgs[:k].to(device)
        g = gen_imgs[:k].to(device)
        t = torch.ones(k, device=device)
        _ = model(r, t); rfeat = model._last_feats[layer].detach()
        _ = model(g, t); gfeat = model._last_feats[layer].detach()
        rmean = rfeat.mean(dim=(0,2,3,4))
        gmean = gfeat.mean(dim=(0,2,3,4))
    else:
        r = real_imgs[:k].to(device)
        g = gen_imgs[:k].to(device)
        t = torch.ones(k, device=device)
        _ = model(r, t); rfeat = model._last_feats[layer].detach()
        _ = model(g, t); gfeat = model._last_feats[layer].detach()
        rmean = rfeat.mean(dim=(0,2,3))
        gmean = gfeat.mean(dim=(0,2,3))
    dev = (rmean - gmean).abs().cpu().numpy()
    idx = np.argsort(-dev)[:20]
    top_dev = dev[idx]
    plt.figure(figsize=(8,4)); plt.bar(range(len(idx)), top_dev)
    plt.xticks(range(len(idx)), [f"ch{int(i)}" for i in idx], rotation=45, ha='right')
    plt.ylabel("Abs mean activation deviation"); plt.title(f"Top-20 channel deviations ({layer})")
    outp_plot = f"viz/chdev/{prefix}_{layer}_top20.png"; plt.tight_layout(); plt.savefig(outp_plot, dpi=150); plt.close()
    pd.DataFrame({"channel": idx, "abs_dev": top_dev}).to_csv(f"viz/chdev/{prefix}_{layer}_top20.csv", index=False)

# 9) Training loop with modality-specific losses, live plots, and saving viz
epochs = 6
losses, fids, lpips_scores, ssims = [], [], [], []

for e in range(epochs):
    # training epoch (with modality-specific extra losses)
    model.train()
    total_loss = 0.0
    for data in train_loader:
        # medmnist normally returns (image, label)
        img = data[0]
        img = img.float()
        # adjust shapes for 3D vs 2D medmnist differences
        if IS_3D:
            # expected img shape maybe (B, D, H, W, 1) or (B,1,D,H,W)
            if img.ndim == 5:
                # (B,D,H,W,1) -> permute to (B,1,D,H,W)
                img = img.permute(0,4,1,2,3)
            elif img.ndim == 4:
                # already (B,1,D,H,W)
                pass
        else:
            # ensure (B,1,H,W)
            if img.ndim == 3:
                img = img.unsqueeze(1)
        img = img.to(device)
        b = img.shape[0]

        # Form noise x0 with same shape
        x0 = sample_noise(img.shape)
        t = torch.rand(b, device=device)
        # interpolation
        xt = (1-t).view(-1,1,1,1,1)*x0 + t.view(-1,1,1,1,1)*img if IS_3D else (1-t).view(-1,1,1,1)*x0 + t.view(-1,1,1,1)*img
        ut = img - x0

        pred = model(xt, t)

        # base FM MSE loss
        loss = mse(pred, ut)

        # modality-specific augmentations to loss
        if MODALITY == "MRI" and IS_3D:
            # gradient regularizer on reconstructed x1 (x0 + integrate) is approximated by enforcing grad matching:
            # compute grad of reconstructed x1 (approx xhat = x0 + pred integrated -> here approximate by x0 + pred)
            xhat = x0 + pred
            # spatial gradient L2 between xhat and img (structure)
            grad_kernel = torch.tensor([[[[-1,0,1]]]], dtype=torch.float32, device=device) # very small approx
            # compute simple finite diff along H and W for central slices -- approximate
            loss_grad = ((xhat - img)**2).mean() * 0.1
            loss = loss + 0.1*loss_grad

        if MODALITY == "PET":
            # using Anscombe stabilized images: convert img to positive domain assumption
            img_pos = (img*0.5+0.5).clamp(min=0.0)  # [0,1]
            a_img = anscombe_transform(img_pos)
            # compute same on x0+pred approx
            xhat_pos = (x0 + pred)*0.5+0.5
            xhat_pos = xhat_pos.clamp(min=0.0)
            a_xhat = anscombe_transform(xhat_pos)
            loss = loss + 0.2 * mse(a_xhat, a_img)

        if MODALITY == "US":
            # speckle: match local variance maps
            lv_real = local_speckle_variance(img if not IS_3D else img[:,:,img.shape[2]//2,:,:], patch=7)
            lv_gen  = local_speckle_variance((x0+pred) if not IS_3D else (x0+pred)[:,:,pred.shape[2]//2,:,:], patch=7)
            loss = loss + 0.5 * mse(lv_real, lv_gen)

        if MODALITY == "XRAY":
            # optional segmentation-consistency: if user provides seg model path, apply; else skip
            # placeholder: encourage lung-like mask similarity by simple threshold (not clinical)
            # compute simple tissue mask (bright areas) for real and generated and match Dice-like
            real_mask = (img > 0.0).float()
            gen_mask  = ((x0+pred) > 0.0).float()
            dice = (2*(real_mask*gen_mask).sum() + 1e-8) / (real_mask.sum()+gen_mask.sum()+1e-8)
            loss = loss + 0.1*(1.0 - dice)

        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()*b

    avg_loss = total_loss / len(train_loader.dataset)
    losses.append(avg_loss)

    # sampling for metrics & viz
    model.eval()
    if IS_3D:
        gen_vols = sample_3d(model, n_samples=6, steps=75, size=(1,IMG_SIZE[0],IMG_SIZE[1],IMG_SIZE[2]))
        # get real batch volumes
        real_batch = next(iter(test_loader))[0].float()
        # normalize real batch shapes to (B,1,D,H,W)
        if real_batch.ndim == 5:
            real_batch = real_batch.permute(0,4,1,2,3)
        real_batch = real_batch.to(device)[:6]
        # compute metrics on central slices
        fid_val, lp_val, ssim_val = compute_metrics_3d(gen_vols, real_batch)
        # save generated central slice grid and volumes
        # save central slices as grid
        gen_slices = gen_vols[:,:,gen_vols.shape[2]//2,:,:].squeeze(2) # (B,1,H,W)
        utils.save_image(_to_01(gen_slices), f"gen_images/{MODALITY}_generated_epoch{e+1}.png", nrow=3)
        # save 3D heatmaps + chdev
        save_layer_heatmaps(model, real_batch, prefix=f"epoch{e+1}_real")
        save_layer_heatmaps(model, gen_vols, prefix=f"epoch{e+1}_gen")
        save_channel_deviation(model, real_batch, gen_vols, layer="conv3", prefix=f"epoch{e+1}")
    else:
        gen_imgs = sample_2d(model, n_samples=64, steps=75, size=(1,IMG_SIZE[0],IMG_SIZE[1]))
        real_batch = next(iter(test_loader))[0].float().to(device)[:64]
        fid_val, lp_val, ssim_val = compute_metrics_2d(gen_imgs[:32], real_batch[:32])
        utils.save_image(_to_01(gen_imgs), f"gen_images/{MODALITY}_generated_epoch{e+1}.png", nrow=8)
        save_layer_heatmaps(model, real_batch, prefix=f"epoch{e+1}_real")
        save_layer_heatmaps(model, gen_imgs, prefix=f"epoch{e+1}_gen")
        save_channel_deviation(model, real_batch, gen_imgs, layer="conv3", prefix=f"epoch{e+1}")

    fids.append(fid_val); lpips_scores.append(lp_val); ssims.append(ssim_val)

    # logs + live plots
    print(f"[{MODALITY}] Epoch {e+1}/{epochs} | Loss={avg_loss:.4f} | FID={fid_val:.3f} | LPIPS={lp_val:.3f} | SSIM={ssim_val:.3f}")
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1); plt.plot(losses, label="Train Loss"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(fids, label="FID"); plt.plot(lpips_scores, label="LPIPS"); plt.plot(ssims, label="SSIM")
    plt.xlabel("Epoch"); plt.legend(); plt.show()

    torch.save(model.state_dict(), f"model_{MODALITY}_epoch{e+1}.pt")

# 10) Final save metrics
df = pd.DataFrame({
    "epoch": list(range(1, epochs+1)),
    "loss": losses,
    "FID": fids,
    "LPIPS": lpips_scores,
    "SSIM": ssims
})
df.to_csv(f"metrics_{MODALITY}.csv", index=False)
print("Done. Outputs saved under:")
print(" - gen_images/")
print(" - viz/heatmaps/")
print(" - viz/chdev/")
print(f" - metrics_{MODALITY}.csv")
