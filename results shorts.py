# ==========================
# Colab demo: MedMNIST tiny experiments
# Trains FM, DDPM-lite, VAE on MedMNIST proxies for CT/MRI/PET/US/XRAY
# Produces: PNG visualizations (generated grids, layer heatmaps, channel deviation),
# CSV per-run metrics, and LaTeX table files in results_tables/
# ==========================

# Configuration
MODALITIES = ["CT","MRI","PET","US","XRAY"]   # will loop and run each
EPOCHS = 2          # demo: raise this for real experiments
BATCH_SIZE = 16
SAMPLES_PER_MODEL = 64   # generated samples saved per model
IMG_SIZE = 64            # small for speed (use 128+ for final experiments)
SEEDS = [42]             # seeds to run (add more for mean/std)
OUTDIR = "results"
os_imports = """
"""
# ------------------------------------------------
# Installs (will run in Colab)
# ------------------------------------------------
!pip install -q medmnist lpips torchmetrics scikit-image tqdm einops

# ------------------------------------------------
# Imports
# ------------------------------------------------
import os, random, time, math
import numpy as np, pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, utils

from medmnist import INFO
import lpips
from torchmetrics.image.fid import FrechetInceptionDistance
from skimage.metrics import structural_similarity as ssim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device:", device)

# helper to ensure folders exist
def makedirs(p): os.makedirs(p, exist_ok=True)

# ------------------------------------------------
# Dataset mapping (MedMNIST proxies)
# ------------------------------------------------
from medmnist import ChestMNIST, OrganMNIST, PathMNIST
DATASET_MAP = {
    "CT": ChestMNIST,
    "MRI": OrganMNIST,   # OrganMNIST used as 2D MRI proxy for demo
    "PET": PathMNIST,
    "US": OrganMNIST,
    "XRAY": ChestMNIST
}

# Basic transforms
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])   # -> [-1,1]
])

# ------------------------------------------------
# Small models
# ------------------------------------------------
class ConvVelocityNet(nn.Module):
    def __init__(self, in_ch=1, channels=[32,64,64]):
        super().__init__()
        self.time_emb = nn.Sequential(nn.Linear(1,64), nn.ReLU(), nn.Linear(64,64))
        self.conv1 = nn.Conv2d(in_ch+1, channels[0], 3, padding=1)
        self.conv2 = nn.Conv2d(channels[0], channels[1], 3, padding=1)
        self.conv3 = nn.Conv2d(channels[1], channels[2], 3, padding=1)
        self.conv4 = nn.Conv2d(channels[2], in_ch, 3, padding=1)
        self.act = nn.ReLU()
    def forward(self, x, t):
        # x: (B,1,H,W) t: (B,)
        te = self.time_emb(t.unsqueeze(-1))           # (B,64)
        te = te.unsqueeze(-1).unsqueeze(-1)           # (B,64,1,1)
        te = te.repeat(1,1,x.shape[2],x.shape[3])     # broadcast
        te = te[:,:1,:,:]                             # single time channel
        inp = torch.cat([x, te], dim=1)
        h1 = self.act(self.conv1(inp))
        h2 = self.act(self.conv2(h1))
        h3 = self.act(self.conv3(h2))
        out = self.conv4(h3)
        # stash for interpretability
        self._last_feats = {"conv1": h1.detach(), "conv2": h2.detach(), "conv3": h3.detach()}
        return out

class TinyUNet(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(base, base*2, 3, padding=1), nn.ReLU())
        self.mid  = nn.Sequential(nn.Conv2d(base*2, base*2, 3, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Conv2d(base*2, base, 3, padding=1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Conv2d(base, in_ch, 3, padding=1))
    def forward(self, x, t=None):
        e1 = self.enc1(x); e2 = self.enc2(e1)
        m  = self.mid(e2)
        d2 = self.dec2(m) + e1
        out= self.dec1(d2)
        self._last_feats = {"enc1": e1.detach(), "enc2": e2.detach(), "mid": m.detach()}
        return out

class SmallVAE(nn.Module):
    def __init__(self, in_ch=1, zdim=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(in_ch,32,4,2,1), nn.ReLU(), nn.Conv2d(32,64,4,2,1), nn.ReLU())
        h = IMG_SIZE//4
        self.fc_mu = nn.Linear(64*h*h, zdim)
        self.fc_logvar = nn.Linear(64*h*h, zdim)
        self.fc_dec = nn.Linear(zdim, 64*h*h)
        self.dec = nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1), nn.ReLU(), nn.ConvTranspose2d(32,1,4,2,1), nn.Tanh())
    def encode(self, x):
        h = self.enc(x).view(x.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)
    def reparam(self, mu, logvar):
        std = (0.5*logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps*std
    def decode(self, z):
        h = self.fc_dec(z).view(-1,64,IMG_SIZE//4,IMG_SIZE//4)
        return self.dec(h)
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        return self.decode(z), mu, logvar

# ------------------------------------------------
# Utilities: sampling, metrics, viz
# ------------------------------------------------
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
seed_all(42)

lpips_fn = lpips.LPIPS(net='alex').to(device)
fid_metric = FrechetInceptionDistance(normalize=True).to(device)

def to01(x): return (x*0.5+0.5).clamp(0,1)

def compute_metrics(gen, real, max_n=32):
    # gen, real: tensors in [-1,1], shape (B,1,H,W)
    n = min(len(gen), len(real), max_n)
    gen_b = gen[:n].to(device)
    real_b = real[:n].to(device)
    # LPIPS expects 3ch; repeat channel
    gen_lp = gen_b.repeat(1,3,1,1)
    real_lp = real_b.repeat(1,3,1,1)
    with torch.no_grad():
        lp = lpips_fn(gen_lp, real_lp).mean().item()
    # FID: needs [0,1] 3ch
    gen3 = to01(gen_b).repeat(1,3,1,1)
    real3 = to01(real_b).repeat(1,3,1,1)
    fid_metric.reset()
    fid_metric.update(gen3, real=True)
    fid_metric.update(real3, real=False)
    fid = fid_metric.compute().item()
    # SSIM: numpy on single channel
    gn = to01(gen_b).cpu().numpy(); rn = to01(real_b).cpu().numpy()
    svals = []
    for i in range(min(8, n)):
        svals.append(ssim(rn[i,0], gn[i,0], data_range=1.0))
    return fid, lp, float(np.mean(svals))

@torch.no_grad()
def sample_fm(model, n=64, steps=50, size=(1,IMG_SIZE,IMG_SIZE)):
    model.eval()
    x = torch.randn((n,)+size, device=device)
    t_vals = torch.linspace(0,1,steps, device=device)
    dt = 1.0/steps
    for ti in t_vals:
        tvec = torch.full((n,), float(ti), device=device)
        v = model(x, tvec)
        x = x + v*dt
    return x.clamp(-1,1)

@torch.no_grad()
def sample_ddpm(model, n=64, steps=50, size=(1,IMG_SIZE,IMG_SIZE)):
    model.eval()
    x = torch.randn((n,)+size, device=device)
    for i in range(steps):
        pred = model(x, None)
        x = x - 0.1*pred + 0.05*torch.randn_like(x)
    return x.clamp(-1,1)

@torch.no_grad()
def sample_vae(model, n=64):
    model.eval()
    z = torch.randn((n,32), device=device)
    return model.decode(z).clamp(-1,1)

def save_image_grid(tensor, path, nrow=8):
    utils.save_image((tensor*0.5+0.5).cpu(), path, nrow=nrow)

def save_layer_heatmaps(model, imgs, outdir, prefix, max_samples=4):
    model.eval()
    b = min(max_samples, imgs.shape[0])
    x = imgs[:b].to(device)
    # ensure model has _last_feats by doing a forward
    try:
        if isinstance(model, ConvVelocityNet):
            _ = model(x, torch.ones(b, device=device))
        else:
            _ = model(x, None) if isinstance(model, TinyUNet) else model(x)
    except Exception:
        try: _ = model(x)
        except: pass
    feats = getattr(model, "_last_feats", {})
    x01 = to01(x).cpu().numpy()
    for lname, fmap in feats.items():
        arr = fmap.abs().mean(dim=1).cpu().numpy()  # (B,H,W)
        for i in range(arr.shape[0]):
            fig, axs = plt.subplots(1,2, figsize=(6,3))
            axs[0].imshow(x01[i,0], cmap='gray'); axs[0].axis('off'); axs[0].set_title('Input')
            axs[1].imshow(x01[i,0], cmap='gray'); axs[1].imshow(arr[i], alpha=0.5); axs[1].axis('off'); axs[1].set_title(f"{lname}")
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, f"{prefix}_{lname}_sample{i}.png"), dpi=150)
            plt.close()

def save_channel_dev_plot(model, real_imgs, gen_imgs, outdir, prefix, layer_name=None):
    model.eval()
    k = min(32, real_imgs.shape[0], gen_imgs.shape[0])
    r = real_imgs[:k].to(device); g = gen_imgs[:k].to(device)
    # forward to set _last_feats
    try:
        _ = model(r, torch.ones(k, device=device)) if isinstance(model, ConvVelocityNet) else model(r, None)
        _ = model(g, torch.ones(k, device=device)) if isinstance(model, ConvVelocityNet) else model(g, None)
    except Exception:
        try: _ = model(r)
        except: pass
    feats = getattr(model, "_last_feats", {})
    if len(feats)==0: return
    if layer_name is None:
        layer_name = list(feats.keys())[-1]
    rfeat = feats[layer_name][:k]
    # we need gen feats computed using model forward on gen_imgs
    try:
        _ = model(g, torch.ones(k, device=device)) if isinstance(model, ConvVelocityNet) else model(g, None)
    except Exception:
        pass
    gfeats = getattr(model, "_last_feats", {})
    gfeat = gfeats.get(layer_name, None)
    if gfeat is None:
        # fallback use rfeat as both -> zero dev
        dev = np.zeros(rfeat.shape[1])
    else:
        rmean = rfeat.mean(dim=(0,2,3)).cpu().numpy()
        gmean = gfeat.mean(dim=(0,2,3)).cpu().numpy()
        dev = np.abs(rmean - gmean)
    idx = np.argsort(-dev)[:20]
    top = dev[idx]
    # plot
    plt.figure(figsize=(8,4))
    plt.bar(range(len(idx)), top)
    plt.xticks(range(len(idx)), [f"ch{int(i)}" for i in idx], rotation=45)
    plt.ylabel("Abs mean activation deviation")
    plt.title(f"Top-20 channel deviations ({layer_name})")
    plt.tight_layout()
    outpath = os.path.join(outdir, f"{prefix}_{layer_name}_chdev.png")
    plt.savefig(outpath, dpi=150)
    plt.close()
    # csv
    pd.DataFrame({"channel": idx, "abs_dev": top}).to_csv(os.path.join(outdir, f"{prefix}_{layer_name}_chdev.csv"), index=False)

# ------------------------------------------------
# Training loops (FM, DDPM-lite, VAE)
# ------------------------------------------------
mse = nn.MSELoss()

def train_fm_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x,_ in loader:
        x = x.to(device); b = x.size(0)
        x0 = torch.randn_like(x).to(device)
        t = torch.rand(b, device=device)
        xt = (1-t).view(-1,1,1,1)*x0 + t.view(-1,1,1,1)*x
        ut = x - x0
        pred = model(xt, t)
        loss = mse(pred, ut)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()*b
    return total / len(loader.dataset)

def train_ddpm_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x,_ in loader:
        x = x.to(device); b = x.size(0)
        noise = torch.randn_like(x).to(device)
        t = torch.rand(b, device=device)
        noisy = x + noise * t.view(-1,1,1,1)
        pred = model(noisy, None)
        loss = mse(pred, noise)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()*b
    return total / len(loader.dataset)

def train_vae_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x,_ in loader:
        x = x.to(device)
        recon, mu, logvar = model(x)
        rec_loss = mse(recon, x)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = rec_loss + 1e-4 * kld
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()*x.size(0)
    return total / len(loader.dataset)

# ------------------------------------------------
# Main experiment loop over modalities and models
# ------------------------------------------------
makedirs(OUTDIR)
all_summary_rows = []
for modality in MODALITIES:
    print("="*60)
    print("MODALITY:", modality)
    DatasetClass = DATASET_MAP[modality]
    # create output dirs
    mod_dir = os.path.join(OUTDIR, modality)
    makedirs(mod_dir)
    makedirs(os.path.join(mod_dir, "gen"))
    makedirs(os.path.join(mod_dir, "viz"))
    # load data
    ds_train = DatasetClass(root="/content/data", split='train', transform=transform, download=True)
    ds_test  = DatasetClass(root="/content/data", split='test',  transform=transform, download=True)
    loader_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    loader_test  = DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    for seed in SEEDS:
        seed_all(seed)
        # instantiate models
        fm = ConvVelocityNet().to(device)
        ddpm = TinyUNet().to(device)
        vae = SmallVAE().to(device)
        fm_opt = optim.Adam(fm.parameters(), lr=1e-4)
        ddpm_opt = optim.Adam(ddpm.parameters(), lr=1e-4)
        vae_opt = optim.Adam(vae.parameters(), lr=1e-4)

        # metrics logs for CSV
        metrics_rows = []

        for epoch in range(1, EPOCHS+1):
            # train each model one epoch
            loss_fm = train_fm_epoch(fm, loader_train, fm_opt)
            loss_ddpm = train_ddpm_epoch(ddpm, loader_train, ddpm_opt)
            loss_vae = train_vae_epoch(vae, loader_train, vae_opt)

            # sample
            gen_fm = sample_fm(fm, n=SAMPLES_PER_MODEL, steps=30)
            gen_ddpm = sample_ddpm(ddpm, n=SAMPLES_PER_MODEL, steps=30)
            gen_vae = sample_vae(vae, n=SAMPLES_PER_MODEL)

            # real batch for metrics
            real_batch = next(iter(loader_test))[0][:SAMPLES_PER_MODEL]

            # compute metrics (smaller subsets)
            fid_fm, lp_fm, ss_fm = compute_metrics(gen_fm, real_batch)
            fid_dd, lp_dd, ss_dd = compute_metrics(gen_ddpm, real_batch)
            fid_v, lp_v, ss_v = compute_metrics(gen_vae, real_batch)

            # save generated grids
            save_image_grid(gen_fm[:64], os.path.join(mod_dir, "gen", f"{modality}_FM_s{seed}_e{epoch}.png"), nrow=8)
            save_image_grid(gen_ddpm[:64], os.path.join(mod_dir, "gen", f"{modality}_DDPM_s{seed}_e{epoch}.png"), nrow=8)
            save_image_grid(gen_vae[:64], os.path.join(mod_dir, "gen", f"{modality}_VAE_s{seed}_e{epoch}.png"), nrow=8)

            # interpretability viz & ch-dev
            save_layer_heatmaps(fm, real_batch, os.path.join(mod_dir,"viz"), f"{modality}_FM_s{seed}_e{epoch}_real")
            save_layer_heatmaps(fm, gen_fm, os.path.join(mod_dir,"viz"), f"{modality}_FM_s{seed}_e{epoch}_gen")
            save_channel_dev_plot(fm, real_batch, gen_fm, os.path.join(mod_dir,"viz"), f"{modality}_FM_s{seed}_e{epoch}", layer_name="conv3")

            # append metrics rows
            metrics_rows.append({
                "modality": modality, "seed": seed, "epoch": epoch,
                "model": "FM", "loss": loss_fm, "fid": fid_fm, "lpips": lp_fm, "ssim": ss_fm
            })
            metrics_rows.append({
                "modality": modality, "seed": seed, "epoch": epoch,
                "model": "DDPM", "loss": loss_ddpm, "fid": fid_dd, "lpips": lp_dd, "ssim": ss_dd
            })
            metrics_rows.append({
                "modality": modality, "seed": seed, "epoch": epoch,
                "model": "VAE", "loss": loss_vae, "fid": fid_v, "lpips": lp_v, "ssim": ss_v
            })

            print(f"[{modality}][seed {seed}] epoch {epoch} | FM FID {fid_fm:.3f} LPIPS {lp_fm:.3f} SSIM {ss_fm:.3f} | DDPM FID {fid_dd:.3f} | VAE FID {fid_v:.3f}")

        # save metrics CSV for this modality+seed
        df_metrics = pd.DataFrame(metrics_rows)
        csv_path = os.path.join(mod_dir, f"metrics_{modality}_s{seed}.csv")
        df_metrics.to_csv(csv_path, index=False)
        print("Saved metrics CSV:", csv_path)

        # produce summary for this modality & seed
        summary = df_metrics.groupby("model").agg(fid_mean=("fid","mean"), fid_std=("fid","std"),
                                                  lp_mean=("lpips","mean"), lp_std=("lpips","std"),
                                                  ss_mean=("ssim","mean"), ss_std=("ssim","std")).reset_index()
        # add to all_summary_rows
        for _, r in summary.iterrows():
            all_summary_rows.append({
                "modality": modality, "seed": seed, "model": r['model'],
                "fid_mean": r['fid_mean'], "fid_std": r['fid_std'],
                "lp_mean": r['lp_mean'], "lp_std": r['lp_std'],
                "ss_mean": r['ss_mean'], "ss_std": r['ss_std']
            })

# after all modalities, save combined CSV and produce LaTeX tables
all_df = pd.DataFrame(all_summary_rows)
makedirs("results_tables")
all_df.to_csv("results_tables/summary_all_modalities.csv", index=False)

# produce CT table if CT present
for modality in MODALITIES:
    sub = all_df[all_df.modality==modality]
    if len(sub)==0: continue
    rows = []
    for _, r in sub.iterrows():
        rows.append({
            "Model": r['model'],
            "FID": f"{r['fid_mean']:.3f} $\\pm$ {r['fid_std']:.3f}",
            "LPIPS": f"{r['lp_mean']:.3f} $\\pm$ {r['lp_std']:.3f}",
            "SSIM": f"{r['ss_mean']:.3f} $\\pm$ {r['ss_std']:.3f}",
            "Downstream Dice": "--", "Params (M)": "--", "Inf. time (s/img)": "--"
        })
    table_df = pd.DataFrame(rows)
    latex_ct = table_df.to_latex(index=False, caption=f"Quantitative comparison on {modality} (MedMNIST proxy).", label=f"tab:{modality.lower()}_results", escape=False)
    open(f"results_tables/{modality}_results.tex","w").write(latex_ct)

# produce multi-modality summary table (Flow Matching rows aggregated)
fm_rows = all_df[all_df.model=="FM"]
multi_rows = []
for _, r in fm_rows.iterrows():
    multi_rows.append({
        "Modality": r['modality'],
        "Dataset": "MedMNIST (proxy)",
        "Model": r['model'],
        "FID": f"{r['fid_mean']:.3f} $\\pm$ {r['fid_std']:.3f}",
        "LPIPS": f"{r['lp_mean']:.3f} $\\pm$ {r['lp_std']:.3f}",
        "SSIM": f"{r['ss_mean']:.3f} $\\pm$ {r['ss_std']:.3f}",
    })
multi_df = pd.DataFrame(multi_rows)
multi_latex = multi_df.to_latex(index=False, caption="Multi-modality summary (FM rows) — MedMNIST proxies (demo).", label="tab:multi_mod", escape=False)
open("results_tables/multi_modality_results.tex","w").write(multi_latex)

# Ablation template saved
open("results_tables/ablation_template.tex","w").write(r"""\begin{table}[h]
\centering
\caption{Ablation summary (populate after full experiments).}
\begin{tabular}{lcccc}
\toprule
Ablation axis & Setting & FID (↓) & SSIM (↑) & Notes \\
\midrule
Sampling steps & 25 & -- & -- & \\
Sampling steps & 100 & -- & -- & \\
Time encoding & sinusoidal & -- & -- & \\
Time encoding & MLP & -- & -- & \\
\bottomrule
\end{tabular}
\end{table>
""")

print("All done. Outputs saved under 'results/'. Summary CSV at 'results_tables/summary_all_modalities.csv'.")
print("LaTeX tables in 'results_tables/'. Generated images & visualizations under results/<MODALITY>/.")
