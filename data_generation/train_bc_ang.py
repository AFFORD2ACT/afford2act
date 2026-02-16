# =========================
# Colab Training: Keypoint-Policy with Masked Gated Attention
# =========================
import os, sys, csv, re, math, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import argparse
import random 
# -------------------------
# Config (edit as needed)
# -------------------------
p = argparse.ArgumentParser()
p.add_argument("--dir", type=Path, required=True)
p.add_argument("--k_points", type=int, default=15)
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--learning_rate", type=int, default=1.0e-4)
p.add_argument("--num_demos", type=int, default=40)
p.add_argument("--save_dir", type=str, default = "models")
args = p.parse_args()
DATA_ROOT   = args.dir  # folder with */merged_coords.csv + robot_states.csv
SAVE_DIR    = Path(f'{DATA_ROOT.name}_{args.save_dir}')
KP_WINDOW  = 1
ACTION_WINDOW = 10
K_POINTS    = 19           # total KP columns encoded per frame (including EE + object)
BATCH       = 128
EPOCHS      = 1000    # try smaller first; ramp once stable
LR          = 5.0e-5
D_MODEL     = 256
NHEAD       = 4
LAYERS      = 3
D_FF        = 512
VAL_FRAC    = 0.1
GLOBAL_XY_JITTER_STD = 0.00  # try 0.02–0.05 (normalized units)
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Gating regularizers (set small; tune later)
LAMBDA_ENTROPY = 0.0     # minimize entropy → peaky weights
LAMBDA_TV      = 0.0       # temporal smoothness (only if WINDOW>1), e.g. 1e-4
TEMPERATURE = 1.00
MASK_PERCENTAGE = 0.00

os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------
# IO helpers
# -------------------------
def load_obs_csv(path: Path, k_expected=None):
    df = pd.read_csv(path)
    df = df.iloc[:-1] # Drop last row as a lot of times its off
    if 'gz' in df.columns:
        df = df.drop(columns=['gz'])  # <- remove the intruder

    # get XY columns by name, in correct order
    def sort_key(c):
        # c like 'ee_x1', 'obj_y12'
        m = re.match(r'^(ee|obj)_(x|y)(\d+)$', c)
        grp, axis, idx = m.group(1), m.group(2), int(m.group(3))
        # order: ee before obj, then index, then x before y
        grp_o = 0 if grp=='ee' else 1
        axis_o = 0 if axis=='x' else 1
        return (grp_o, idx, axis_o)

    xy_cols = [c for c in df.columns if re.match(r'^(ee|obj)_(x|y)\d+$', c)]
    xy_cols = sorted(xy_cols, key=sort_key)

    T = len(df) 
    feats = df[xy_cols].to_numpy(dtype=float)
    # make sure even number of XY columns
    if feats.shape[1] % 2 != 0:
        raise ValueError(f"Odd # of XY columns after dropping gz in {path.name}")
    K = feats.shape[1] // 2
    if k_expected is not None:
        # pad/trim to k_expected if needed
        if K < k_expected:
            pad = np.full((T, 2*(k_expected-K)), -1.0, dtype=float)
            feats = np.concatenate([feats, pad], axis=1)
            K = k_expected
        elif K > k_expected:
            feats = feats[:, :2*k_expected]
            K = k_expected

    # add frame
    if 'frame' in df.columns:
        frame = df[['frame']].to_numpy(dtype=float)
    else:
        frame = np.arange(T, dtype=float).reshape(T,1)

    tok = feats.reshape(T, K, 2)
    tok = np.where(np.isnan(tok), -1.0, tok)
    tok = np.concatenate([tok, np.repeat(frame[:,None,:], K, axis=1)], axis=2)  # (T,K,3)
    return tok, K


_EE_POS_RE = re.compile(r"'ee_pos'\s*:\s*\[\s*([^\]]*?)\s*\]", re.DOTALL)

def _parse_ee_pos_from_dict_str(dstr: str):
    m = _EE_POS_RE.search(dstr)
    if not m:
        return None
    try:
        vals = [float(x) for x in m.group(1).split(',') if x.strip() != ""]
    except:
        return None
    if len(vals) < 7:
        vals += [0.0]*(7-len(vals))
    return np.array(vals[:7], dtype=float)

def extract_actions(robot_states_csv: Path):
    """
    Returns actions shape (T-1, 4): [dx,dy,dz, gz_next_binary]
    """
    ee = []
    with robot_states_csv.open('r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        _ = next(reader, None)  # header
        for parts in reader:
            if len(parts) < 5:
                continue
            dstr = parts[4]
            if dstr.count('{') != dstr.count('}'):
                for extra in parts[5:]:
                    dstr += ',' + extra
                    if dstr.count('{') == dstr.count('}'):
                        break
            vals = _parse_ee_pos_from_dict_str(dstr)
            if vals is not None:
                ee.append(vals)
    ee = np.stack(ee, axis=0) if len(ee) else None
    if ee is None or len(ee) < 2:
        return None
    xyz = ee[:, :6]
    rots = xyz[:, 3:4]
    rots_adj = np.where(rots < -0.1, rots + 2*np.pi, rots)
    xyz[:, 3:4] = rots_adj
    gz  = np.round(ee[:, 6:7])          # binarize gripper channel
    dxyz = np.diff(xyz, axis=0)
    gz_n = gz[1:]
    return np.hstack([dxyz, gz_n])

def collect_pairs(root: Path):
    """
    Finds all (merged_coords.csv, robot_states.csv) pairs and returns:
      obs_list: list of arrays (T, K_POINTS, 3)
      act_list: list of arrays (T', 4)
    """
    print(f"Scanning demos under: {root}")
    obs_list, act_list = [], []
    merged_paths = sorted(root.rglob('merged_coords.csv'))
    random.shuffle(merged_paths)
    if not merged_paths:
        raise FileNotFoundError(f"No merged_coords.csv found under {root}")

    for mp in merged_paths:
        rs = mp.parent / 'robot_states.csv'
        if not rs.exists():
            print(f"[WARN] {rs} not found; skipping")
            continue

        # Force each demo to the same K by passing k_expected=K_POINTS
        obs_tok, K_this = load_obs_csv(mp, k_expected=K_POINTS)  # <- UNPACK the tuple
        act = extract_actions(rs)                                # (T-1,4)
        if obs_tok is None or act is None:
            continue
        L = min(len(obs_tok), len(act))
        obs_list.append(obs_tok[:L])   # (L, K_POINTS, 3)
        act_list.append(act[:L])       # (L, 7)
        print(f"  Loaded {mp.parent.name}: obs {obs_tok[:L].shape} | act {act[:L].shape}")

    return obs_list, act_list


# -------------------------
# Dataset
# -------------------------
class KeypointWindowDataset(Dataset):
    def __init__(self, obs_norm, act_reg_norm, act_grip, masks, kp_window=1, num_kp=19, action_window=1):
        self.W, self.K = kp_window, num_kp
        X, Xm, Yr, Yg = [], [], [], []
        N = obs_norm.shape[0]
        obs_kp = obs_norm.reshape(N, self.K, 3)      # (N,K,3)
        for t in range(kp_window, N-action_window):
            X.append(obs_kp[t-kp_window:t])            # (W,K,3)
            Xm.append(masks[t-kp_window:t])            # (W,K) bool
            Yr.append(act_reg_norm[t-1:t+action_window-1])              # (3,)
            Yg.append(act_grip[t-1:t+action_window-1])                  # scalar in {0,1}
        self.X        = torch.tensor(np.stack(X), dtype=torch.float32)               # [M,W,K,3]
        self.X_masks  = torch.tensor(np.stack(Xm), dtype=torch.bool)                 # [M,W,K]
        self.Y        = torch.tensor(np.stack(Yr), dtype=torch.float32)              # [M,6]
        self.Y_grip   = torch.tensor(np.array(Yg)[:, None], dtype=torch.float32)     # [M,1]

    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.X_masks[i], self.Y[i], self.Y_grip[i]

# -------------------------
# Model: Transformer + Learned Gating
# -------------------------
class TinyTransformer(nn.Module):
    def __init__(self, kp_window, k_points, action_window, d_model=128, nhead=4, layers=2, d_ff=512):
        super().__init__()
        self.W, self.K = kp_window, k_points
        self.seq = kp_window * k_points

        self.embed = nn.Linear(3, d_model)
        self.kp_emb = nn.Embedding(k_points, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, layers)

        # learned token gating
        self.gate = nn.Sequential(
            nn.Linear(d_model, int(d_model *2)), nn.ReLU(), nn.Linear(int(d_model *2), 1)

        )
        print("gate!!!!", self.gate)
        
        # shared -> heads
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d_ff, d_ff),   nn.GELU(), nn.Dropout(0.1),
        )
        self.head_reg  = nn.Linear(d_ff, 6 * action_window)
        self.head_grip = nn.Sequential(nn.Linear(d_ff, 1 * action_window), nn.Sigmoid())

    def forward(self, x, mask=None, return_weights=False, temperature=TEMPERATURE):
        """
        x:    [B,W,K,3]
        mask: [B,W,K] (True for invalid/pad)
        """
        B = x.size(0)
        z = self.embed(x.view(B, self.seq, 3))          # [B,seq,d]
        # token id embedding (time-major order: [0..K-1, 0..K-1, ...])
        # k_idx = torch.arange(self.K, device=x.device).repeat(self.W)
        # z = z + self.kp_emb(k_idx)[None]

        mask_flat = None
        if mask is not None:
            mask_flat = mask.view(B, self.seq)          # [B,seq] bool

        z = self.encoder(z, src_key_padding_mask=mask_flat)  # [B,seq,d]

        # gating over tokens
        logits = self.gate(z).squeeze(-1)               # [B,seq]
        if mask_flat is not None:
            logits = logits.masked_fill(mask_flat, -1e9)
        weights = torch.softmax(logits * temperature, dim=1)    
            
        # valid = (~mask_flat).float()                 # [B,seq], 1 for valid, 0 for pad
        # denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)  # avoid div-by-zero
        # weights = valid / denom                      # [B,seq], uniform over valids

        pooled = torch.bmm(weights.unsqueeze(1), z).squeeze(1)  # [B,d]
        h = self.shared(pooled)
        out_reg  = self.head_reg(h)                     # [B,3]
        out_grip = self.head_grip(h)                    # [B,1]

        if return_weights:
            return out_reg, out_grip, weights
        return out_reg, out_grip

# -------------------------
# Train / Eval epoch
# -------------------------
def run_epoch(model, loader, optim=None, device=DEVICE, lam_ent=LAMBDA_ENTROPY, lam_tv=LAMBDA_TV, window=KP_WINDOW, mask_percentage=MASK_PERCENTAGE):
    mse = nn.MSELoss()
    bce = nn.BCELoss()
    train = optim is not None
    model.train() if train else model.eval()
    total, n = 0.0, 0

    for X, Xmask, Y, Yg in loader:
        X, Xmask, Y, Yg = X.to(device), Xmask.to(device), Y.to(device), Yg.to(device)
        if train: optim.zero_grad()

        X_in, Xmask_in = X, Xmask
        if train and GLOBAL_XY_JITTER_STD > 0:
            X_in = X.clone()
            Xmask_in = Xmask.clone()
            # per-batch global XY shift (translation invariance)
            g = torch.randn(X_in.size(0), 1, 1, 2, device=X_in.device) * GLOBAL_XY_JITTER_STD
            g = g * (~Xmask_in)[..., None].float()   # don't move invalid/padded tokens
            X_in[..., :2] += g
        Xmask_random = torch.rand(Xmask.shape, device=device) < mask_percentage

        Xmask_in = Xmask_in | Xmask_random
        pred_reg, pred_grip, w = model(X_in, Xmask_in, return_weights=True)
        Y = torch.flatten(Y, start_dim=1)  # [B,6] (flattened actions)
        Yg = torch.flatten(Yg, start_dim=1)  # [B,1] (gripper action)
        
        loss = mse(pred_reg, Y) + bce(pred_grip, Yg)

        # entropy penalty (minimize entropy → peaky)
        # H = -sum_i w_i log w_i
        ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(dim=1).mean()
        H = ent                         # entropy
        K_eff = torch.exp(H)            # since H is natural log entropy
        K_target = 4.0                  # want ≥ ~4 effective tokens
        pen = torch.relu(K_target - K_eff).pow(2).mean()
        # loss = loss + lam_ent * pen  # lam_k ~ 1e-3 … 1e-2

        # temporal smoothness (if W>1): encourage stable weights over time for same kp
        if window > 1 and lam_tv > 0.0:
            w_rt = w.view(w.size(0), window, -1)       # [B,W,K]
            # valid mask for weights (1=valid token)
            valid = (~Xmask).float()                   # [B,W,K]
            diff = (w_rt[:,1:,:] - w_rt[:,:-1,:])**2   # [B,W-1,K]
            val  = valid[:,1:,:] * valid[:,:-1,:]      # both timesteps valid
            tv   = (diff * val).sum() / (val.sum().clamp_min(1.0))
            loss = loss + lam_tv * tv

        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

        total += loss.item() * X.size(0); n += X.size(0)

    return total / max(n,1)

# =========================
# Data prep
# =========================
obs_list, act_list = collect_pairs(DATA_ROOT)
if len(obs_list) > args.num_demos:
    obs_list = obs_list[:args.num_demos]
    act_list = act_list[:args.num_demos]
    
print(f"Found {len(obs_list)} demos.")
assert len(obs_list) > 0, "No demos found."

# Stack all (now already aligned to K_POINTS)
obs_all  = np.vstack(obs_list)   # [N, K_POINTS, 3]
acts_all = np.vstack(act_list)   # [N, 4]
print("Obs shape:", obs_all.shape, "Acts shape:", acts_all.shape)

# Build mask from raw XY == -1
masks = np.all(obs_all[..., :2] == -1, axis=-1)  # [N,K_POINTS] True=invalid

# Robust StandardScaler fit: only on valid tokens
flat = obs_all.reshape(-1, 3)
valid_rows = ~((flat[:,0] == -1) & (flat[:,1] == -1))
scaler = StandardScaler().fit(flat[valid_rows])
obs_norm = scaler.transform(flat).reshape(obs_all.shape)

# Split actions
act_reg  = acts_all[:, :6]                         # dx,dy,dz
act_grip = (acts_all[:, 6] > 0.5).astype(float)    # 0/1
act_scaler = StandardScaler().fit(act_reg)
act_reg_norm = act_scaler.transform(act_reg)

# Dataset / loaders
ds = KeypointWindowDataset(obs_norm, act_reg_norm, act_grip, masks,
                           kp_window=KP_WINDOW, num_kp=K_POINTS, action_window=ACTION_WINDOW)
idx_train, idx_val = train_test_split(np.arange(len(ds)), test_size=VAL_FRAC,
                                      random_state=42, shuffle=True)
train_loader = DataLoader(torch.utils.data.Subset(ds, idx_train), batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(torch.utils.data.Subset(ds, idx_val),   batch_size=BATCH, shuffle=False)
print(f"Dataset → train={len(idx_train)}  val={len(idx_val)}  (W={KP_WINDOW}, K={K_POINTS})")


# =========================
# Train
# =========================
model = TinyTransformer(KP_WINDOW, K_POINTS, ACTION_WINDOW, d_model=D_MODEL, nhead=NHEAD, layers=LAYERS, d_ff=D_FF).to(DEVICE)
optim = torch.optim.Adam(model.parameters(), lr=LR)

best_val = float('inf')
for ep in range(1, EPOCHS+1):
    tr = run_epoch(model, train_loader, optim=optim, device=DEVICE, lam_ent=LAMBDA_ENTROPY, lam_tv=LAMBDA_TV, window=KP_WINDOW)
    va = run_epoch(model, val_loader,   optim=None, device=DEVICE, lam_ent=LAMBDA_ENTROPY, lam_tv=LAMBDA_TV, window=KP_WINDOW)
    print(f"Epoch {ep:03d} | train {tr:.4f} | val {va:.4f}")
    if va < best_val:
        best_val = va
        torch.save({
            'model_state': model.state_dict(),
            'scaler_state': (scaler.mean_, scaler.scale_),
            'act_scaler_state': (act_scaler.mean_, act_scaler.scale_),
            'config': dict(KP_WINDOW=KP_WINDOW, K=K_POINTS, D_MODEL=D_MODEL, NHEAD=NHEAD, LAYERS=LAYERS, D_FF=D_FF, ACTION_WINDOW=ACTION_WINDOW)
        }, SAVE_DIR/'best_bc_model.pt')
        print(f"  → saved best @ {ep} (val {va:.4f})")

torch.save({
            'model_state': model.state_dict(),
            'scaler_state': (scaler.mean_, scaler.scale_),
            'act_scaler_state': (act_scaler.mean_, act_scaler.scale_),
            'config': dict(KP_WINDOW=KP_WINDOW, K=K_POINTS, D_MODEL=D_MODEL, NHEAD=NHEAD, LAYERS=LAYERS, D_FF=D_FF, ACTION_WINDOW=ACTION_WINDOW)
        }, SAVE_DIR/'final_bc_model.pt')

# =========================
# Diagnostics (weights)
# =========================
model.eval()
all_w = []
with torch.no_grad():
    for X, Xmask, _, _ in val_loader:
        _, _, w = model(X.to(DEVICE), Xmask.to(DEVICE), return_weights=True)
        all_w.append(w.cpu().numpy())
all_w = np.vstack(all_w)                 # [N_val, W*K]
w_rt  = all_w.reshape(-1, KP_WINDOW, K_POINTS)  # [N_val, W, K]

# Effective K per sample (global tokens)
effK = 1.0 / (all_w**2).sum(axis=1)
plt.figure(figsize=(5,3)); plt.hist(effK, bins=30)
plt.title("Effective #tokens (val)"); plt.xlabel("K_eff"); plt.ylabel("count"); plt.show()

# Per-keypoint average weight (averaged over time + samples)
avg_w_per_k = w_rt.mean(axis=0).mean(axis=0)  # [K]
plt.figure(figsize=(7,3)); plt.bar(np.arange(K_POINTS), avg_w_per_k)
plt.title("Avg attention weight per keypoint (val)")
plt.xlabel("keypoint id"); plt.ylabel("avg w"); plt.show()

# If WINDOW>1: per-timestep curves
if WINDOW > 1:
    avg_tk = w_rt.mean(axis=0)  # [W,K]
    plt.figure(figsize=(6,3))
    for k in range(K_POINTS):
        plt.plot(avg_tk[:,k], alpha=0.7)
    plt.title("Attention over time per keypoint (val)")
    plt.xlabel("timestep in window"); plt.ylabel("avg w")
    plt.show()

# =========================
# Quick Pred vs GT dump (val split)
# =========================
# Run model on the entire val set (normalized), invert action scaling
Xp, Xm, Yr, Yg = [], [], [], []
for idx in idx_val:
    Xp.append(ds.X[idx].numpy())
    Xm.append(ds.X_masks[idx].numpy())
    Yr.append(ds.Y[idx].numpy())
    Yg.append(ds.Y_grip[idx].numpy())
Xp = torch.tensor(np.stack(Xp), dtype=torch.float32).to(DEVICE)
Xm = torch.tensor(np.stack(Xm), dtype=torch.bool).to(DEVICE)
Yr = np.stack(Yr)               # norm space
Yg = np.stack(Yg)

with torch.no_grad():
    pred_reg_norm, pred_grip = model(Xp, Xm)

pred_reg = act_scaler.inverse_transform(pred_reg_norm.cpu().numpy())
gt_reg   = act_scaler.inverse_transform(Yr)

df = pd.DataFrame({
    'pred_dx': pred_reg[:,0], 'pred_dy': pred_reg[:,1], 'pred_dz': pred_reg[:,2],
    'pred_grip_prob': pred_grip.cpu().numpy().squeeze(),
    'gt_dx':   gt_reg[:,0],   'gt_dy':   gt_reg[:,1],   'gt_dz':   gt_reg[:,2],
    'gt_grip': Yg.squeeze(),
})
df.to_csv(SAVE_DIR/'pred_vs_gt_val.csv', index=False)
print(f"Saved pred_vs_gt_val.csv → {SAVE_DIR/'pred_vs_gt_val.csv'}")
