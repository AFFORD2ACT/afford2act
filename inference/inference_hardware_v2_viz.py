#!/usr/bin/env python3
"""
run_bc_hardware_v5_ref.py

Live BC inference using a saved "reference pack".
Changes vs prior:
- Cross-DINO mapping/filtering now mirrors the batch code (two-mask filter, no sorting).
- Saves a visualization of the selected DINO points on the first live frame.
- Keeps DINO stride/load_size exactly as in the reference pack (OOM-safe).

Outputs (in --out_dir):
  - live_cropped.png
  - live_mask_overlay.png
  - live_anchors_vis.png    # final live DINO points drawn on the first frame
  - live_selected_anchors_xy.npy (Nx2, (x,y))
"""

import os
import cv2
import json
import time
import argparse
import logging
import numpy as np
from pathlib import Path
from collections import deque
import datetime
import random

import torch
torch.cuda.empty_cache()
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from sklearn.preprocessing import StandardScaler
import pyrealsense2 as rs

# --- project deps ---
from models.ooal import Net as OOALNet
from data.agd20k_ego import SEEN_AFF
from d3_utils.correspondences import find_correspondences
from urtde_controller2 import URTDEController, URTDEControllerConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("bc_live_ref")
# ---------------- Colors (BGR) for affordance-driven viz ----------------
AFFORDANCE_COLORS = {
    "hold": (128, 0, 128),         # red
    "pour": (0, 255, 0),         # green
    "brush_with": (255, 0, 0),   # blue
    "stir": (0, 128, 64),       # yellow
    "cut_with": (255, 0, 255),   # magenta
    "kick": (0, 0, 138),       # cyan
    "press": (128, 0, 128),      # purple
    "turn": (0, 128, 128),       # teal
}
def get_color_for_affordance(aff, idx=0):
    c = AFFORDANCE_COLORS.get(aff)
    if c is not None:
        return c
    random.seed(aff)
    return (random.randint(60,220), random.randint(60,220), random.randint(60,220))


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
parser = argparse.ArgumentParser()
# reference pack + checkpoints
parser.add_argument("--ref_dir", required=True, help="directory produced by make_reference.py")
parser.add_argument("--aff_ckpt", required=True, help="affordance checkpoint")
parser.add_argument("--cot_ckpt", required=True, help="CoTracker checkpoint")
parser.add_argument("--bc_ckpt",  required=True, help="BC checkpoint (.pt) with scalers+config")
# runtime knobs
parser.add_argument("--num_anchors", type=int, default=15, help="object points to keep (<=15)")
parser.add_argument("--gate_to_ref_anchors", action="store_true",
                    help="keep only cross-matches that are near saved ref anchors")
parser.add_argument("--anchor_tol", type=float, default=100.0, help="px radius when gating to ref anchors")
parser.add_argument("--affs", nargs='+', default=["hold"], help="live affordances (override if desired)")
parser.add_argument("--mask_thresh", type=float, default=0.6, help="live affordance mask threshold")
parser.add_argument("--dilate", type=int, default=0, help="live mask dilation iterations")
parser.add_argument("--pad", type=int, default=20, help="live ROI pad")
# robust affordance options
parser.add_argument("--robust", action="store_true", default=True, help="use robust quantile-based thresholding (default: True)")
parser.add_argument("--no_robust", dest="robust", action="store_false", help="use legacy absolute thresholding")
parser.add_argument("--keep_frac", type=float, default=0.10, help="fraction of top activations to keep when robust=True")
# camera + control
parser.add_argument("--width",  type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--control_hz", type=int, default=10)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--out_dir", default="outputs_infer")

# ---- attention viz flags ----
parser.add_argument("--show_attn", action="store_true",
                    help="overlay per-keypoint attention weights on the live frame")
parser.add_argument("--attn_mode", choices=["last","mean"], default="last",
                    help="'last' = weights from the last timestep in the window; 'mean' = average over window")
parser.add_argument("--attn_alpha", type=float, default=0.55, help="overlay opacity")
parser.add_argument("--attn_rmin",  type=int,   default=5,    help="min circle radius")
parser.add_argument("--attn_rmax",  type=int,   default=18,   help="max circle radius")
parser.add_argument("--attn_topk",  type=int,   default=0,    help="show legend of top-k weights (0 = off)")
# ---- sleek viz + glow mask (from single_cotracker_v2) ----
parser.add_argument("--viz_glow", action="store_true", help="Save first-frame glow + sleek point viz")
parser.add_argument("--glow_radius", type=int, default=23)
parser.add_argument("--glow_alpha", type=float, default=0.55)
parser.add_argument("--core_alpha", type=float, default=0.55)
parser.add_argument("--point_radius", type=int, default=5, help="radius for sleek points (tracked + first-frame)")

args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
DEVICE = torch.device(args.device)


# ---------------------------------------------------------
# Affordance model + transforms (same as reference pack)
# ---------------------------------------------------------
_aff_tf = T.Compose([
    T.Resize(256),                 # keep aspect ratio like inference_pretty.py
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])

def build_affordance_model(ckpt_path, device):
    model = OOALNet(type("A", (), {"class_names": SEEN_AFF})(), 768, 512).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    return model

@torch.no_grad()
def compute_affordance_mask(
    frame_bgr,
    model,
    affordance_list,
    mask_thresh=0.6,
    dilate=0,
    robust=True,
    keep_frac=0.10
):
    """
    Returns:
      mask_bool: H×W boolean mask
      combined:  H×W float heatmap in [0,1]
    robust=True  -> quantile threshold + gentle blur (+ optional small dilation)
    robust=False -> absolute threshold (old behavior) + stronger blur + re-binarize
    """
    H, W = frame_bgr.shape[:2]
    dev  = next(model.parameters()).device
    pil  = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    t = _aff_tf(pil).unsqueeze(0).to(dev)

    maps = []
    for a in affordance_list:
        idx = SEEN_AFF.index(a)
        out = model(t, gt_aff=torch.tensor([idx], device=dev))
        hm  = F.interpolate(out.unsqueeze(1), (H, W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        # per-aff normalization
        hm  = (hm - hm.min()) / (hm.ptp() + 1e-6)
        maps.append(hm)

    combined = np.maximum.reduce(maps) if maps else np.zeros((H, W), np.float32)

    if robust:
        thr  = np.quantile(combined, 1.0 - float(keep_frac))
        mask = (combined > thr).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
        mask = (mask > 0.2).astype(np.uint8)
        if dilate > 0:
            mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=int(dilate))
    else:
        binary = (combined >= float(mask_thresh)).astype(np.float32)
        binary = cv2.GaussianBlur(binary, (7, 7), 0)
        mask   = (binary >= 0.5).astype(np.uint8)
        if dilate > 0:
            mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=int(dilate))

    return mask.astype(bool), combined

def crop_to_mask_simple(img, mask, pad=20):
    ys, xs = np.where(mask)
    if len(ys) == 0: return None, None
    H, W = img.shape[:2]
    y0, y1 = max(0, ys.min()-pad), min(H, ys.max()+pad)
    x0, x1 = max(0, xs.min()-pad), min(W, xs.max()+pad)
    return img[y0:y1, x0:x1], {"y0": int(y0), "y1": int(y1), "x0": int(x0), "x1": int(x1)}

def load_reference_pack(ref_dir):
    pack = {}
    pack["ref_img"]  = cv2.imread(os.path.join(ref_dir, "ref_image.png"))
    if pack["ref_img"] is None:
        raise FileNotFoundError("ref_image.png not found or unreadable in ref_dir")

    ref_mask_path = os.path.join(ref_dir, "ref_mask.png")
    rm = cv2.imread(ref_mask_path, cv2.IMREAD_GRAYSCALE)
    if rm is None:
        raise FileNotFoundError("ref_mask.png not found or unreadable in ref_dir")
    pack["ref_mask"] = rm > 0

    pack["ref_roi"]  = cv2.imread(os.path.join(ref_dir, "ref_roi.png"))
    if pack["ref_roi"] is None:
        raise FileNotFoundError("ref_roi.png not found or unreadable in ref_dir")

    with open(os.path.join(ref_dir, "ref_crop_coords.json")) as f:
        pack["ref_crop"] = json.load(f)
    with open(os.path.join(ref_dir, "params.json")) as f:
        pack["params"] = json.load(f)

    anchors_path = os.path.join(ref_dir, "ref_anchors.npy")
    pack["ref_anchors"] = np.load(anchors_path) if os.path.exists(anchors_path) else None  # (N,2) (y,x)
    return pack

# ---------------------------------------------------------
# Batch-identical mapping + filtering (no sorting of matches)
# ---------------------------------------------------------
def scale_back_and_filter_like_batch(
    pts_ref_yx, pts_live_yx, pil_ref, pil_live,
    ref_mask, live_mask, ref_crop, live_crop
):
    """
    Exactly mirror batch: map crop->full, then keep only pairs inside BOTH masks.
    Inputs pts_* are (y,x) from find_correspondences; outputs are lists of (y,x) in full image.
    """
    # Crop boxes
    y0r, y1r, x0r, x1r = ref_crop["y0"], ref_crop["y1"], ref_crop["x0"], ref_crop["x1"]
    y0l, y1l, x0l, x1l = live_crop["y0"], live_crop["y1"], live_crop["x0"], live_crop["x1"]

    # PIL sizes are (w,h)
    h_ref_crop, w_ref_crop  = pil_ref.size[1],  pil_ref.size[0]
    h_live_crop, w_live_crop= pil_live.size[1], pil_live.size[0]

    sx_ref, sy_ref   = (x1r - x0r) / w_ref_crop,  (y1r - y0r) / h_ref_crop
    sx_live, sy_live = (x1l - x0l) / w_live_crop, (y1l - y0l) / h_live_crop

    # Map to full-frame
    ref_full_yx  = [(y*sy_ref  + y0r, x*sx_ref  + x0r) for (y, x) in pts_ref_yx]
    live_full_yx = [(y*sy_live + y0l, x*sx_live + x0l) for (y, x) in pts_live_yx]

    # Two-mask filter
    H_r, W_r = ref_mask.shape
    H_l, W_l = live_mask.shape
    out_ref, out_live = [], []
    for (yr, xr), (yl, xl) in zip(ref_full_yx, live_full_yx):
        ir, jr = int(round(yr)), int(round(xr))
        il, jl = int(round(yl)), int(round(xl))
        if (0 <= ir < H_r and 0 <= jr < W_r and 0 <= il < H_l and 0 <= jl < W_l
            and ref_mask[ir, jr] and live_mask[il, jl]):
            out_ref.append((float(yr), float(xr)))
            out_live.append((float(yl), float(xl)))
    return out_ref, out_live

# ---------------------------------------------------------
# Simple helpers for saving debug images
# ---------------------------------------------------------
def save_cropped_region(img, crop_coords, save_path):
    y0, y1, x0, x1 = crop_coords["y0"], crop_coords["y1"], crop_coords["x0"], crop_coords["x1"]
    cropped = img[y0:y1, x0:x1]
    cv2.imwrite(save_path, cropped)

def save_mask_overlay(img, mask, save_path):
    vis = img.copy()
    mask3 = np.dstack([mask.astype(np.uint8)*255]*3)
    overlay = cv2.addWeighted(vis, 0.6, mask3, 0.3, 0)
    cv2.imwrite(save_path, overlay)

def save_points_vis(img_bgr, pts_xy, save_path, color=(0,0,255), r=4):
    vis = img_bgr.copy()
    for i, (x, y) in enumerate(pts_xy):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(vis, (cx, cy), r, color, -1)
        cv2.putText(vis, f"{i+1}", (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.imwrite(save_path, vis)

def _attn_colors_from_weights(w_norm_0to1: np.ndarray) -> np.ndarray:
    """
    Map normalized weights (N,) in [0,1] -> BGR colors (N,3) using OpenCV colormap.
    """
    w_bytes = (np.clip(w_norm_0to1, 0, 1) * 255).astype(np.uint8).reshape(-1, 1)
    cmap = cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET
    return cv2.applyColorMap(w_bytes, cmap).reshape(-1, 3)  # BGR

def draw_attn_overlay(frame_bgr: np.ndarray,
                      coords_kx2: np.ndarray,   # (K,2) float (x,y), -1 for invalid
                      weights_k: np.ndarray,    # (K,) float (unnormalized ok)
                      ee_count: int = 4,
                      rmin: int = 5, rmax: int = 18,
                      alpha: float = 0.55, gamma: float = 0.7,
                      topk: int = 0) -> np.ndarray:
    """
    Draw filled circles at each token with color/size proportional to weight.
    EE tokens (first ee_count) get a white ring.
    """
    vis = frame_bgr.copy()
    H, W = vis.shape[:2]

    # keep only in-frame + non-negative coords
    valid = (coords_kx2[:,0] >= 0) & (coords_kx2[:,1] >= 0) & \
            (coords_kx2[:,0] < W)  & (coords_kx2[:,1] < H)
    w = weights_k.astype(np.float32).copy()
    w[~valid] = 0.0
    if w.sum() > 0:
        w = w / w.sum()

    colors = _attn_colors_from_weights(w)  # (K,3) BGR

    overlay = vis.copy()
    for i, (xy, col) in enumerate(zip(coords_kx2, colors)):
        if not valid[i]:
            continue
        x, y = int(round(xy[0])), int(round(xy[1]))
        r = int(rmin + (float(w[i]) ** gamma) * (rmax - rmin))
        cv2.circle(overlay, (x, y), r, col.tolist(), thickness=-1)
        cv2.circle(overlay, (x, y), r, (0, 0, 0), 1)  # thin outline

    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)

    # ring EE points
    for i in range(min(ee_count, len(coords_kx2))):
        x, y = int(round(coords_kx2[i,0])), int(round(coords_kx2[i,1]))
        if 0 <= x < W and 0 <= y < H:
            r = int(rmin + (float(w[i]) ** gamma) * (rmax - rmin))
            cv2.circle(vis, (x, y), r + 2, (255, 255, 255), 1)

    # optional small legend of top-k
    if topk > 0 and w.size > 0:
        idx = np.argsort(-w)[:topk]
        cv2.rectangle(vis, (10, 6), (190, 6 + 18*(topk+1)), (0,0,0), -1)
        cv2.putText(vis, "Top weights:", (14, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
        for j, k in enumerate(idx):
            cv2.putText(vis, f"{k+1:02d}: {w[k]:.3f}", (14, 22 + 18*(j+1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
    return vis



# ---------------------------------------------------------
# Affordance-driven glow + sleek points (ported from single_cotracker_v2)
# ---------------------------------------------------------
def _prep_ooal_tensor_viz(frame_rgb, device):
    from torchvision import transforms as T
    from PIL import Image
    pil = Image.fromarray(frame_rgb).resize((256, 256))
    pil = pil.crop((16, 16, 240, 240))  # 224x224 center crop
    t = T.Compose([
        T.ToTensor(),
        T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])(pil).unsqueeze(0).to(device)
    return t

@torch.no_grad()
def compute_affordance_masks_viz(frame_bgr, model, affordance_list, keep_frac=0.10):
    """Return per-affordance boolean masks + heatmaps using quantile thresholding.
    keep_frac: fraction of top activations to keep (e.g., 0.10 keeps top 10%)
    """
    import torch.nn.functional as F
    H, W = frame_bgr.shape[:2]
    t = _prep_ooal_tensor_viz(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), next(model.parameters()).device)
    masks, heats = [], []
    for a in affordance_list:
        if a not in SEEN_AFF:
            masks.append(np.zeros((H,W), bool)); heats.append(np.zeros((H,W), np.float32)); continue
        idx = SEEN_AFF.index(a)
        out = model(t, gt_aff=torch.tensor([idx], device=t.device))
        hm = F.interpolate(out.unsqueeze(1), size=(224,224), mode="bilinear", align_corners=False).squeeze()
        hm = F.interpolate(hm.unsqueeze(0).unsqueeze(0), size=(H,W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        hm = (hm - hm.min()) / (hm.ptp() + 1e-6)
        heats.append(hm)
        thr = np.quantile(hm, 1 - float(keep_frac))
        raw = (hm > thr).astype(np.float32)
        blurred = cv2.GaussianBlur(raw, (7,7), 0)
        masks.append(blurred > 0.5)
    return masks, heats

def overlay_glow_mask(base_bgr, affordance_list, masks, heatmaps,
                      glow_radius=21, glow_alpha=0.55, core_alpha=0.22):
    """Soft bloom around affordance regions; no borders."""
    out = base_bgr.astype(np.float32) / 255.0
    for i, (aff, mask, hm) in enumerate(zip(affordance_list, masks, heatmaps)):
        if mask.sum() == 0:
            continue
        color = np.array(get_color_for_affordance(aff, i), np.float32) / 255.0
        m = mask.astype(np.float32)
        inten = m * hm
        if inten.max() > 0:
            inten /= (inten.max() + 1e-6)
        # core tint
        core = (inten[..., None]) * core_alpha
        out = np.clip(out * (1 - core) + core * color[None, None, :], 0, 1)
        # multi-scale glow
        k = int(max(3, glow_radius) // 2 * 2 + 1)
        glow1 = cv2.GaussianBlur(inten, (k, k), 0)
        glow2 = cv2.GaussianBlur(glow1, (k*2+1, k*2+1), 0)
        g = np.clip(0.6*glow1 + 0.4*glow2, 0, 1)
        glow = (g[..., None]) * glow_alpha
        out = np.clip(out + glow * color[None, None, :], 0, 1)
    return (out * 255).astype(np.uint8)

def draw_points_sleek(vis_bgr, pts_xy, color_or_aff=None, radius=8):
    """Filled anti-aliased circles; no labels or borders.
    color_or_aff: tuple(B,G,R) or affordance string to use AFFORDANCE_COLORS.
    """
    vis = vis_bgr.copy()
    if isinstance(color_or_aff, str):
        color = get_color_for_affordance(color_or_aff)
    elif isinstance(color_or_aff, (list, tuple)) and len(color_or_aff)==3:
        color = tuple(map(int, color_or_aff))
    else:
        color = (0, 255, 255)  # default yellowish
    for (x, y) in pts_xy:
        p = (int(round(x)), int(round(y)))
        cv2.circle(vis, p, int(radius), color, thickness=-1, lineType=cv2.LINE_AA)
    return vis

# ---------------------------------------------------------
# CoTracker (online) wrapper
# ---------------------------------------------------------
class OnlinePointTracker:
    def __init__(self, ckpt_path, device="cuda", window_len=16):
        self.device = device
        self.window_len = window_len
        self.cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online").to(device).eval()
        raw = torch.load(ckpt_path, map_location=device)
        sd  = raw.get("model", raw.get("state_dict", raw))
        clean = {k.replace("model.", ""): v for k, v in sd.items()}
        self.cotracker.model.load_state_dict(clean)
        self.buffer = []

    def _buf_slice(self):
        if len(self.buffer) < self.window_len:
            pad_n = self.window_len - len(self.buffer)
            return [self.buffer[0]] * pad_n + self.buffer
        return self.buffer[-self.window_len:]

    def warmup(self, first_frame_bgr, query_pts_xy):
        if len(query_pts_xy) == 0:
            raise RuntimeError("No query points for tracker warmup.")
        self.buffer = [first_frame_bgr.copy() for _ in range(self.window_len)]
        chunk = np.stack(self._buf_slice(), 0)  # [T,H,W,3]
        video = (torch.from_numpy(chunk).permute(0,3,1,2)[None].float().to(self.device) / 255.0)
        K = query_pts_xy.shape[0]
        t_idx = torch.full((K,1), self.window_len-1, device=self.device, dtype=torch.float32)
        pts   = torch.tensor(query_pts_xy, device=self.device, dtype=torch.float32)
        queries = torch.cat([t_idx, pts], dim=1)[None]
        _ = self.cotracker(video_chunk=video, is_first_step=True, add_support_grid=False, queries=queries)

    def track(self, new_frame_bgr, one_frame=True):
        self.buffer.append(new_frame_bgr.copy())
        chunk = np.stack(self._buf_slice(), 0)
        video = (torch.from_numpy(chunk).permute(0,3,1,2)[None].float().to(self.device) / 255.0)
        tr, _ = self.cotracker(video_chunk=video)
        out = tr[0]
        return out[-1].cpu().numpy() if one_frame else out.cpu().numpy()

# ---------------------------------------------------------
# Tiny Transformer (gated) + checkpoint/scalers
# ---------------------------------------------------------
class TinyTransformerGated(nn.Module):
    def __init__(self, window: int, k_points: int, d_model: int = 128, nhead: int = 4, layers: int = 2, d_ff: int = 512):
        super().__init__()
        self.W, self.K = window, k_points
        self.seq = window * k_points
        self.embed  = nn.Linear(3, d_model)
        self.kp_emb = nn.Embedding(k_points, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_ff, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.gate   = nn.Sequential(
            nn.Linear(d_model, int(d_model * 2)), nn.ReLU(), nn.Linear(int(d_model * 2), 1)
        )
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d_ff, d_ff),   nn.GELU(), nn.Dropout(0.1),
        )
        self.head_reg  = nn.Linear(d_ff, 6 * 10)
        self.head_grip = nn.Sequential(nn.Linear(d_ff, 1 * 10), nn.Sigmoid())

    def forward(self, x, mask=None, return_weights=False):
        B = x.size(0)
        z = self.embed(x.view(B, self.seq, 3))
        k_idx = torch.arange(self.kp_emb.num_embeddings, device=x.device).repeat(self.seq // self.kp_emb.num_embeddings)
        # z = z + self.kp_emb(k_idx)[None]
        mask_flat = mask.view(B, self.seq) if mask is not None else None
        z = self.encoder(z, src_key_padding_mask=mask_flat)
        logits = self.gate(z).squeeze(-1)
        if mask_flat is not None:
            logits = logits.masked_fill(mask_flat, -1e9)
        w = torch.softmax(2 * logits, dim=1)
        pooled = torch.bmm(w.unsqueeze(1), z).squeeze(1)
        h = self.shared(pooled)
        out_reg  = self.head_reg(h)
        out_grip = self.head_grip(h)
        if return_weights: return out_reg, out_grip, w
        return out_reg, out_grip

class TinyTransformerUngated(nn.Module):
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

    def forward(self, x, mask=None, return_weights=False, temperature=1.0):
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
            
        valid = (~mask_flat).float()                 # [B,seq], 1 for valid, 0 for pad
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)  # avoid div-by-zero
        weights = valid / denom                      # [B,seq], uniform over valids

        pooled = torch.bmm(weights.unsqueeze(1), z).squeeze(1)  # [B,d]
        h = self.shared(pooled)
        out_reg  = self.head_reg(h)                     # [B,3]
        out_grip = self.head_grip(h)                    # [B,1]

        if return_weights:
            return out_reg, out_grip, weights
        return out_reg, out_grip

def load_bc_checkpoint(path: Path, device: torch.device):
    path_str = str(path)
    try:
        ck = torch.load(path_str, map_location=device)
    except Exception as e:
        print(f"First load attempt failed: {e}")
        import pickle
        with open(path_str, 'rb') as f:
            class CustomUnpickler(pickle.Unpickler):
                def persistent_load(self, pid): return pid
            ck = CustomUnpickler(f).load()
    required = ['model_state', 'scaler_state', 'act_scaler_state', 'config']
    for k in required:
        if k not in ck:
            raise ValueError(f"Checkpoint missing required key: {k}")
    return ck

def build_token_raw(ee_px8, obj_px_xy, frame_idx, K=19, sentinel=-1.0):
    tok = np.full((K,3), sentinel, dtype=float)
    if ee_px8 is not None and len(ee_px8) >= 8:
        for i in range(4):
            tok[i,0] = float(ee_px8[2*i])
            tok[i,1] = float(ee_px8[2*i+1])
            tok[i,2] = float(frame_idx)
    if obj_px_xy is not None and len(obj_px_xy) > 0:
        m = min(len(obj_px_xy), K-4)
        tok[4:4+m, 0:2] = obj_px_xy[:m, :2]
        tok[4:4+m, 2]   = float(frame_idx)
    return tok

def scale_token_like_training(tok_raw, scaler: StandardScaler):
    flat = tok_raw.reshape(-1, 3)
    flat_n = scaler.transform(flat)
    return flat_n.reshape(tok_raw.shape)

def mask_from_raw(tok_raw):
    return np.all(tok_raw[:, :2] == -1.0, axis=1)

# ---------------------------------------------------------
# UR + Camera (EE = ArUco + CSRT)
# ---------------------------------------------------------
class UR3eKeypointController:
    def __init__(self, control_hz=10, width=1280, height=720):
        controller_cfg = URTDEControllerConfig(
            task="hang",
            controller_type="CARTESIAN_DELTA",
            max_delta=1.0,
            mock=0,
            hostname="192.168.77.203",
            robot_port=30004,
            robot_ip="192.168.77.22",
            hz=control_hz
        )
        self.controller = URTDEController(controller_cfg, task=controller_cfg.task)
        time.sleep(5)

        # Camera
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
        
        self.profile = self.pipeline.start(cfg)
        
        time.sleep(1.0)
        for _ in range(30): self.pipeline.wait_for_frames()

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.video_out = cv2.VideoWriter(
        os.path.join(args.out_dir, f'bc_inference_{timestamp}.mp4'),
        cv2.VideoWriter_fourcc(*'mp4v'),  # MP4 codec that works on Ubuntu
        args.control_hz,  # fps
        (args.width, args.height)  # frame size
    )

        # EE trackers
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.tracker = None
        self.tracking_initialized = False
        self.ee_corners = None
        self.kp_radius = 5
        self.kp_thick = 2
        self.ee_color = (0, 255, 0)
        self.hz = control_hz

    def get_frame(self):
        frames = self.pipeline.wait_for_frames()
        cf = frames.get_color_frame()
    # Get the color sensor
        color_sensor = self.profile.get_device().query_sensors()[1]  # usually 1 is the RGB sensor

        
        wb_temp = 3800
        color_sensor.set_option(rs.option.white_balance, wb_temp)           # set manual WB
        color_sensor.set_option(rs.option.exposure, 100)        # set manual exposure
        color_sensor.set_option(rs.option.gain, 1)        # set manual gain
        print(f"Manual White balance set to {wb_temp}K")
        if not cf: return None
        return np.asanyarray(cf.get_data())

    def detect_aruco(self, frame):
        corners, ids, _ = cv2.aruco.detectMarkers(frame, self.aruco_dict, parameters=self.aruco_params)
        if ids is not None and len(ids) > 0:
            return corners[0].reshape(4,2)
        return None

    def init_csrt(self, frame, bbox):
        tr = cv2.TrackerCSRT_create()
        tr.init(frame, bbox)
        return tr

    def ensure_ee_tracking(self):
        if self.tracking_initialized: return True
        frame = self.get_frame()
        if frame is None: return False
        c = self.detect_aruco(frame)
        if c is None: return False
        x_min = int(np.min(c[:,0])); y_min = int(np.min(c[:,1]))
        x_max = int(np.max(c[:,0])); y_max = int(np.max(c[:,1]))
        bbox = (x_min, y_min, x_max-x_min, y_max-y_min)
        self.tracker = self.init_csrt(frame, bbox)
        self.tracking_initialized = True
        self.ee_corners = c
        return True

    def track_ee(self, frame):
        ok, bbox = self.tracker.update(frame)
        if not ok:
            self.tracking_initialized = False
            return None
        x, y, w, h = [int(v) for v in bbox]
        c = np.array([[x, y],[x+w, y],[x+w, y+h],[x, y+h]], dtype=float)
        return c

    def ee_pixels(self):
        if not self.tracking_initialized and not self.ensure_ee_tracking():
            return None
        f = self.get_frame()
        if f is None:
            return None
        c = self.track_ee(f)
        if c is None:
            return None
        self.ee_corners = c
        return c.flatten(), f

    def draw_ee(self, img, corners):
        for i, (x, y) in enumerate(corners.astype(int)):
            cv2.circle(img, (x,y), self.kp_radius, self.ee_color, self.kp_thick)
            cv2.putText(img, f"EE{i+1}", (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.ee_color, 1)
        return img

    def execute_action(self, action_torch):
        action = action_torch.numpy().flatten()
        action[6] = 0.0 if action[6] < 0.5 else 1.0
        cmd = np.concatenate([action[:6], [action[6]]])
        if hasattr(self.controller, "update_fast"):
            cmd[2] = cmd[2] * 1.3  # scale down Z velocity for safety
            self.controller.update_fast(cmd)
        else:
            self.controller.update(cmd)
        time.sleep(1.0 / self.hz)

    def close(self):
        self.controller.close()
        self.pipeline.stop()
        cv2.destroyAllWindows()

# ---------------------------------------------------------
# Setup (BC model + scalers)
# ---------------------------------------------------------
ckpt = load_bc_checkpoint(Path(args.bc_ckpt), DEVICE)
cfg  = ckpt.get("config", {})
WINDOW = int(cfg.get("WINDOW", 1))
K      = int(cfg.get("K", 19))
D_MODEL= int(cfg.get("D_MODEL", 128))
NHEAD  = int(cfg.get("NHEAD", 4))
LAYERS = int(cfg.get("LAYERS", 2))
D_FF   = int(cfg.get("D_FF", 512))
log.info(f"BC config -> WINDOW={WINDOW}, K={K}, d={D_MODEL}, heads={NHEAD}, layers={LAYERS}, ff={D_FF}")

state_mean, state_scale = ckpt["scaler_state"]
state_scaler = StandardScaler()
state_scaler.mean_ = np.array(state_mean, dtype=float)
state_scaler.scale_= np.array(state_scale, dtype=float)
state_scaler.var_  = state_scaler.scale_**2
state_scaler.n_features_in_ = state_scaler.mean_.shape[0]

act_mean, act_scale = ckpt["act_scaler_state"]
act_scaler = StandardScaler()
act_scaler.mean_ = np.array(act_mean, dtype=float)
act_scaler.scale_= np.array(act_scale, dtype=float)
act_scaler.var_  = act_scaler.scale_**2
act_scaler.n_features_in_ = act_scaler.mean_.shape[0]

model = TinyTransformerGated(WINDOW, K, d_model=D_MODEL, nhead=NHEAD, layers=LAYERS, d_ff=D_FF).to(DEVICE).eval()
# model = TinyTransformerUngated(WINDOW, K, d_model=D_MODEL, nhead=NHEAD, layers=LAYERS, d_ff=D_FF, action_window=10).to(DEVICE).eval()
missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
if missing or unexpected:
    log.info(f"[state_dict] missing={missing} | unexpected={unexpected}")

# Affordance
log.info("Loading affordance model...")
aff_model = build_affordance_model(args.aff_ckpt, DEVICE)
log.info("Affordance ready.")

# Reference pack + DINO params (kept exactly for OOM safety)
ref_pack = load_reference_pack(args.ref_dir)
ref_roi  = ref_pack["ref_roi"]
ref_crop = ref_pack["ref_crop"]
ref_params = ref_pack["params"]
dino = ref_params["dino"]  # model_type, layer, facet, load_size, stride, thresh
log.info(f"Using ref-pack DINO params: stride={dino['stride']}, load_size={dino['load_size']}")

# Camera/robot
ur = UR3eKeypointController(control_hz=args.control_hz, width=args.width, height=args.height)
for _ in range(30): ur.get_frame()  # warmup

# ---------------------------------------------------------
# Seed object anchors from *first* live frame via cross-DINO (batch-identical)
# ---------------------------------------------------------
first = ur.get_frame()
if first is None:
    raise RuntimeError("No camera frame available to extract anchors.")

live_affs         = args.affs if args.affs else ref_params["affordances"]
live_mask_thresh  = float(args.mask_thresh)
live_dilate       = int(args.dilate)
live_pad          = int(args.pad)

live_mask, _ = compute_affordance_mask(first, aff_model, live_affs,
                                       mask_thresh=live_mask_thresh,
                                       dilate=live_dilate,
                                       robust=args.robust,
                                       keep_frac=args.keep_frac)
live_roi, live_crop = crop_to_mask_simple(first, live_mask, pad=live_pad)
if live_roi is None:
    raise RuntimeError("Live affordance mask empty; cannot seed points.")

# Save first-frame debug views
save_cropped_region(first, live_crop, os.path.join(args.out_dir, "live_cropped.png"))
save_mask_overlay(first, live_mask, os.path.join(args.out_dir, "live_mask_overlay.png"))

# Cross-DINO (use ref-pack params as-is)
num_pairs = max(args.num_anchors * 2, args.num_anchors + 10)
pts_ref, pts_live, pil_ref, pil_live = find_correspondences(
    cv2.cvtColor(ref_roi,  cv2.COLOR_BGR2RGB),
    cv2.cvtColor(live_roi, cv2.COLOR_BGR2RGB),
    num_pairs=num_pairs,
    load_size=dino["load_size"],
    layer=dino["layer"], facet=dino["facet"], bin=True,
    thresh=dino["thresh"], model_type=dino["model_type"],
    stride=dino["stride"]
)

# Map to full and filter by BOTH masks (identical to batch)
ref_mask_full = ref_pack["ref_mask"]
anchors_ref_yx, anchors_live_yx = scale_back_and_filter_like_batch(
    pts_ref, pts_live, pil_ref, pil_live,
    ref_mask_full, live_mask, ref_crop, live_crop
)

# Optional gating to saved ref anchors (operate in (y,x) space)
if args.gate_to_ref_anchors and ref_pack["ref_anchors"] is not None and len(ref_pack["ref_anchors"]) > 0:
    ref_anchor_yx = ref_pack["ref_anchors"]  # (N,2) as (y,x)
    keep = []
    for i, (yr, xr) in enumerate(anchors_ref_yx):
        d2 = ((ref_anchor_yx[:,0] - yr)**2 + (ref_anchor_yx[:,1] - xr)**2)
        j = int(np.argmin(d2))
        if np.sqrt(d2[j]) <= args.anchor_tol:
            keep.append(i)
    if keep:
        anchors_ref_yx  = [anchors_ref_yx[i]  for i in keep]
        anchors_live_yx = [anchors_live_yx[i] for i in keep]

if len(anchors_live_yx) == 0:
    raise RuntimeError("No valid cross correspondences on live frame after two-mask filtering.")

# Keep original DINO order (NO SORT), and cap to num_anchors
anchors_live_yx = anchors_live_yx[:args.num_anchors]

# Convert to (x,y) for CoTracker
queries_xy = np.array([(x, y) for (y, x) in anchors_live_yx], dtype=float)

# Save a visualization of these final points on the first live frame
np.save(os.path.join(args.out_dir, "live_selected_anchors_xy.npy"), queries_xy)
# --- sleek first-frame viz: optional glow + filled dots ---
if args.viz_glow:
    masks_list, heats_list = compute_affordance_masks_viz(first, aff_model, live_affs, keep_frac=args.keep_frac)
    glow = overlay_glow_mask(first, live_affs, masks_list, heats_list,
                              glow_radius=args.glow_radius,
                              glow_alpha=args.glow_alpha,
                              core_alpha=args.core_alpha)
    sleek = draw_points_sleek(glow, queries_xy, color_or_aff=live_affs[0] if len(live_affs)>0 else None,
                              radius=args.point_radius)
    cv2.imwrite(os.path.join(args.out_dir, "live_anchors_vis.png"), sleek)
else:
    sleek = draw_points_sleek(first, queries_xy, color_or_aff=live_affs[0] if len(live_affs)>0 else None,
                              radius=args.point_radius)
    cv2.imwrite(os.path.join(args.out_dir, "live_anchors_vis.png"), sleek)


# Warm up CoTracker
tracker = OnlinePointTracker(args.cot_ckpt, device=args.device)
tracker.warmup(first, queries_xy)

# ---------------------------------------------------------
# Main loop
# ---------------------------------------------------------
frame_idx = 0
buf_tokens = deque(maxlen=WINDOW)
buf_masks  = deque(maxlen=WINDOW)

log.info("Entering live loop. Press 'q' to stop.")
try:
    while True:
        img = ur.get_frame()
        if img is None:
            time.sleep(0.01)
            continue

        # EE 4 keypoints
        ee_pack = ur.ee_pixels()
        if ee_pack is None:
            log.warning("EE not available yet; trying to reinitialize.")
            time.sleep(0.05)
            continue
        ee_px8, frame_for_viz = ee_pack

        # Object pts from tracker (same identity/order as queries_xy)
        pts = tracker.track(img)
        if pts is None:
            log.warning("CoTracker returned no points; skipping frame.")
            time.sleep(0.05)
            continue

        # Build tokens -> scale -> buffer
        tok_raw  = build_token_raw(ee_px8, pts, frame_idx, K=K, sentinel=-1.0)
        mask_raw = mask_from_raw(tok_raw)
        tok_norm = scale_token_like_training(tok_raw, state_scaler)

        buf_tokens.append(tok_norm)
        buf_masks.append(mask_raw)

        if len(buf_tokens) == WINDOW:
            X_np = np.stack(list(buf_tokens), axis=0) # (W,K,3)
            M_np = np.stack(list(buf_masks),  axis=0) # (W,K)
            X = torch.tensor(X_np[None,...], dtype=torch.float32, device=DEVICE)
            M = torch.tensor(M_np[None,...], dtype=torch.bool,   device=DEVICE)

            with torch.no_grad():
                dxyz_norm, gprob, w_seq = model(X, M, return_weights=True)  # <-- get weights
                print(dxyz_norm)
                dxyz_norm = dxyz_norm[0][0:6]
                gprob     = gprob[0][0]
                dxyz = act_scaler.inverse_transform(dxyz_norm.cpu().numpy().reshape(1,-1)).flatten()
                grip = float(gprob.cpu().numpy().reshape(-1)[0])

            action = np.array([dxyz[0], dxyz[1], dxyz[2], dxyz[3], dxyz[4], dxyz[5],grip], dtype=float)
            act_t  = torch.tensor(action, dtype=torch.float32)
            log.info(f"frame {frame_idx:05d} action = {act_t.numpy()}")
            ur.execute_action(act_t)

        # Visualization window
        vis = frame_for_viz.copy()
        if ur.ee_corners is not None:
            vis = ur.draw_ee(vis, ur.ee_corners)
        pt_color = get_color_for_affordance(live_affs[0]) if len(live_affs)>0 else (0,255,255)
        for (x, y) in pts:
            cv2.circle(vis, (int(x), int(y)), int(args.point_radius), pt_color, -1, lineType=cv2.LINE_AA)

        # ---- attention overlay on current frame ----
        if args.show_attn:
            # (1) get per-K weights from seq = WINDOW*K
            w_np = w_seq.squeeze(0).detach().cpu().numpy()  # shape [WINDOW*K]
            w_rt = w_np.reshape(WINDOW, K)

            if args.attn_mode == "mean" and WINDOW > 1:
                w_k = w_rt.mean(axis=0)     # average over window
            else:
                w_k = w_rt[-1]              # last timestep only

            # (2) zero out invalid tokens (those we filled with -1)
            #     mask for *this* frame's tokens:
            w_k = w_k.copy()
            w_k[mask_raw] = 0.0

            # (3) current-frame pixel coords for all tokens: first 4 = EE; rest = object tracks/padding
            coords_kx2 = tok_raw[:, :2].copy()  # (K,2) float (x,y); invalid are -1

            # (4) draw overlay (returns a new frame)
            vis = draw_attn_overlay(
                frame_bgr=vis,
                coords_kx2=coords_kx2,
                weights_k=w_k,
                ee_count=4,
                rmin=args.attn_rmin, rmax=args.attn_rmax,
                alpha=args.attn_alpha, gamma=0.7,
                topk=args.attn_topk
            )

        ur.video_out.write(vis)

        cv2.imshow("BC Inference (ref-pack)", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_idx += 1

except KeyboardInterrupt:
    log.info("Interrupted by user.")
finally:
    ur.close()
    ur.video_out.release()
    cv2.destroyAllWindows()