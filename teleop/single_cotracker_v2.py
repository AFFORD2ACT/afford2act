#!/usr/bin/env python3
# single_cotracker_v2.py
# Crop → OOAL affordances → DINO anchors → pick EXACT 15 points → glow mask + sleek dots → tracker warmup

import datetime
import os, argparse, logging, random
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image

import pyrealsense2 as rs
from models.ooal import Net as OOALNet
# from data.agd20k_ego import SEEN_AFF, UNSEEN_AFF
from d3_utils.correspondences import find_correspondences

def _norm_aff(s: str) -> str:
    return s.lower().replace(" ", "_")


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("cotracker_v2")

# ---------------- Colors (BGR) ----------------
AFFORDANCE_COLORS = {
    "hold": (128, 0, 128),         # red
    "pick_up": (128, 0, 128),         # red
    "lift": (128, 0, 128),         # red
    "pour": (0, 255, 0),         # green
    "brush_with": (255, 0, 0),   # blue
    "stir": (0, 128, 64),       # yellow
    "mix": (0, 128, 64),       # yellow
    "cut_with": (255, 0, 255),   # magenta
    "kick": (0, 0, 138),       # cyan
    "press": (128, 0, 128),      # purple
    "turn": (0, 128, 128),       # teal
}

def get_color_for_affordance(aff, idx):
    if aff in AFFORDANCE_COLORS:
        return AFFORDANCE_COLORS[aff]
    random.seed(aff)
    return (random.randint(60,220), random.randint(60,220), random.randint(60,220))

# ---------------- Affordance model ----------------
# def build_affordance_model(checkpoint_path, device):
#     model = OOALNet(type("A", (), {"class_names": SEEN_AFF})(), 768, 512).to(device).eval()
#     ckpt = torch.load(checkpoint_path, map_location=device)
#     model.load_state_dict(ckpt["model_state_dict"], strict=False)
#     return model

def build_affordance_model(checkpoint_path, device, class_names):
    model = OOALNet(type("A", (), {"class_names": class_names})(), 768, 512).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device)
    sd = ckpt.get("model_state_dict", ckpt)  # handle raw or wrapped dicts
    msd = model.state_dict()

    # Keep only keys whose shapes match the current model
    keep, dropped = {}, []
    for k, v in sd.items():
        if k in msd and msd[k].shape == v.shape:
            keep[k] = v
        else:
            dropped.append(k)

    missing, unexpected = model.load_state_dict(keep, strict=False)
    if dropped:
        log.warning(f"Skipped {len(dropped)} keys due to shape mismatch: "
                    f"{[k for k in dropped if 'prompt_learner' in k or 'linear_cls' in k][:6]} ...")
        # Typical mismatches: prompt_learner.token_prefix/suffix, linear_cls.weight/bias

    return model


def _prep_ooal_tensor(frame_rgb, device):
    pil = Image.fromarray(frame_rgb).resize((256, 256))
    pil = pil.crop((16, 16, 240, 240))  # 224x224 center crop
    t = T.Compose([
        T.ToTensor(),
        T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])(pil).unsqueeze(0).to(device)
    return t

def compute_affordance_masks(frame_bgr, model, affordance_list, mask_thresh):
    H, W = frame_bgr.shape[:2]
    t = _prep_ooal_tensor(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), next(model.parameters()).device)
    masks, heats = [], []
    # with torch.no_grad():
    #     for a in affordance_list:
    #         if a not in SEEN_AFF:
    #             log.warning(f"{a} not in SEEN_AFF; skipping.")
    #             masks.append(np.zeros((H,W), bool)); heats.append(np.zeros((H,W), np.float32)); continue
    #         idx = SEEN_AFF.index(a)
    #         out = model(t, gt_aff=torch.tensor([idx], device=t.device))
    #         hm = F.interpolate(out.unsqueeze(1), size=(224,224), mode="bilinear", align_corners=False).squeeze()
    #         hm = F.interpolate(hm.unsqueeze(0).unsqueeze(0), size=(H,W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    #         hm = (hm - hm.min()) / (hm.ptp() + 1e-6)
    #         heats.append(hm)
    #         thr = np.quantile(hm, 1 - mask_thresh)  # keep hottest p%
    #         raw = (hm > thr).astype(np.float32)
    #         blurred = cv2.GaussianBlur(raw, (7,7), 0)
    #         masks.append(blurred > 0.5)

    with torch.no_grad():
        for idx, _ in enumerate(affordance_list):
            out = model(t, gt_aff=torch.tensor([idx], device=t.device))
            hm = F.interpolate(out.unsqueeze(1), size=(224,224), mode="bilinear", align_corners=False).squeeze()
            hm = F.interpolate(hm.unsqueeze(0).unsqueeze(0), size=(H,W), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            hm = (hm - hm.min()) / (hm.ptp() + 1e-6)
            heats.append(hm)
            thr = np.quantile(hm, 1 - mask_thresh)
            raw = (hm > thr).astype(np.float32)
            blurred = cv2.GaussianBlur(raw, (7,7), 0)
            masks.append(blurred > 0.5)

    combined = np.maximum.reduce([m.astype(np.float32) for m in masks]) > 0
    return masks, combined, heats

def get_affordance_anchors(img_bgr, masks, affordance_list, K=50, pad=5):
    anchors_by_aff = {}
    for mask, aff in zip(masks, affordance_list):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            anchors_by_aff[aff] = []; continue
        H, W = img_bgr.shape[:2]
        y0,y1 = max(0, ys.min()-pad), min(H, ys.max()+pad)
        x0,x1 = max(0, xs.min()-pad), min(W, xs.max()+pad)
        roi = img_bgr[y0:y1, x0:x1]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pts_crop, _, pil_crop, _ = find_correspondences(
            roi_rgb, roi_rgb,
            num_pairs=K, load_size=112, layer=9, facet="key",
            bin=True, thresh=0.0, model_type="dino_vits8", stride=8
        )
        h_crop, w_crop = pil_crop.size[1], pil_crop.size[0]
        sx, sy = (x1 - x0) / w_crop, (y1 - y0) / h_crop
        pts_full = []
        for (y, x) in pts_crop:
            xf, yf = x*sx + x0, y*sy + y0
            iy, ix = int(round(yf)), int(round(xf))
            if 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and mask[iy, ix]:
                pts_full.append((yf, xf))  # (y, x)
        anchors_by_aff[aff] = pts_full
    return anchors_by_aff

# ---------------- Glow mask (no borders) ----------------
def overlay_glow_mask(base_bgr, affordance_list, masks, heatmaps,
                      glow_radius=21, glow_alpha=0.55, core_alpha=0.22):
    """
    Soft bloom around affordance regions (nice on light backgrounds).
    - No strokes/borders; just glow + gentle core tint.
    """
    out = base_bgr.astype(np.float32) / 255.0

    for i, (aff, mask, hm) in enumerate(zip(affordance_list, masks, heatmaps)):
        if mask.sum() == 0:
            continue
        color = np.array(get_color_for_affordance(aff, i), np.float32) / 255.0

        # intensity from mask * heatmap
        m = mask.astype(np.float32)
        inten = m * hm
        if inten.max() > 0:
            inten /= (inten.max() + 1e-6)

        # core tint
        core = (inten[..., None]) * core_alpha
        out = np.clip(out * (1 - core) + core * color[None, None, :], 0, 1)

        # multi-scale glow (bloom)
        k = int(max(3, glow_radius) // 2 * 2 + 1)  # odd
        glow1 = cv2.GaussianBlur(inten, (k, k), 0)
        glow2 = cv2.GaussianBlur(glow1, (k*2+1, k*2+1), 0)
        g = np.clip(0.6*glow1 + 0.4*glow2, 0, 1)
        glow = (g[..., None]) * glow_alpha
        # additive-ish blend
        out = np.clip(out + glow * color[None, None, :], 0, 1)

    return (out * 255).astype(np.uint8)

# ---------------- Pick EXACT 15 points (KMeans or FPS) ----------------
def select_points_kmeans(anchors_by_aff, heatmaps_by_aff, final_k=15, top_candidates=50, seed=0):
    try:
        from sklearn.cluster import KMeans
    except Exception:
        KMeans = None

    all_xy, all_sc, aff_map = [], [], []
    for ai,(aff, anchors) in enumerate(anchors_by_aff.items()):
        hm = heatmaps_by_aff[ai] if ai < len(heatmaps_by_aff) else None
        for (y,x) in anchors:
            s = float(hm[int(round(y)), int(round(x))]) if hm is not None else 1.0
            all_xy.append((x,y)); all_sc.append(s); aff_map.append(aff)

    if not all_xy:
        return np.zeros((0,2), float), []

    all_xy = np.array(all_xy, np.float32)
    all_sc = np.array(all_sc, np.float32)
    aff_map = np.array(aff_map)

    order = np.argsort(-all_sc)[:max(final_k, top_candidates)]
    cand_xy, cand_sc, cand_aff = all_xy[order], all_sc[order], aff_map[order]

    if len(cand_xy) <= final_k or KMeans is None:
        # farthest point sampling fallback
        sel=[int(np.argmax(cand_sc))]
        d=np.linalg.norm(cand_xy-cand_xy[sel[0]], axis=1)
        for _ in range(1, min(final_k, len(cand_xy))):
            nxt=int(np.argmax(d)); sel.append(nxt)
            d=np.minimum(d, np.linalg.norm(cand_xy-cand_xy[nxt], axis=1))
        return cand_xy[sel], cand_aff[sel].tolist()

    k=min(final_k, len(cand_xy))
    km=KMeans(n_clusters=k, n_init=10, random_state=seed)
    km.fit(cand_xy, sample_weight=np.clip(cand_sc, 1e-3, None))

    chosen=[]
    for c in range(k):
        idx=np.where(km.labels_==c)[0]
        if len(idx)==0: continue
        d=np.linalg.norm(cand_xy[idx]-km.cluster_centers_[c], axis=1)
        rank=d - 0.25*cand_sc[idx]   # smaller is better
        chosen.append(idx[int(np.argmin(rank))])
    chosen=np.array(chosen[:final_k])
    return cand_xy[chosen], cand_aff[chosen].tolist()

# ---------------- Sleek points (no borders, no numbers) ----------------
def draw_points_sleek(vis_bgr, pts_xy, aff_map, affordance_list, radius=6):
    vis = vis_bgr.copy()
    for (x, y), aff in zip(pts_xy, aff_map):
        color = get_color_for_affordance(aff, affordance_list.index(aff) if aff in affordance_list else 0)
        p = (int(round(x)), int(round(y)))
        cv2.circle(vis, p, int(radius), color, thickness=-1, lineType=cv2.LINE_AA)
    return vis

# ---------------- CoTracker ----------------
class OnlinePointTracker:
    def __init__(self, ckpt_path, device="cuda", window_len=16):
        self.device=device; self.window_len=window_len
        self.cotracker=torch.hub.load("facebookresearch/co-tracker","cotracker3_online").to(device).eval()
        raw=torch.load(ckpt_path, map_location=device)
        sd=raw.get("model", raw.get("state_dict", raw))
        clean={k.replace("model.",""):v for k,v in sd.items()}
        self.cotracker.model.load_state_dict(clean); self.buffer=[]

    def _buf(self):
        if len(self.buffer)<self.window_len:
            pad=self.window_len-len(self.buffer)
            return [self.buffer[0]]*pad + self.buffer
        return self.buffer[-self.window_len:]

    def warmup(self, frame_bgr, query_pts_xy):
        if len(query_pts_xy)==0: raise RuntimeError("No query points provided")
        self.buffer=[frame_bgr.copy() for _ in range(self.window_len)]
        chunk=np.stack(self._buf(),0)
        video=(torch.from_numpy(chunk).permute(0,3,1,2)[None].float().to(self.device)/255.0)
        K=query_pts_xy.shape[0]
        t_idx=torch.full((K,1), self.window_len-1, device=self.device, dtype=torch.float32)
        pts=torch.tensor(query_pts_xy, device=self.device, dtype=torch.float32)
        queries=torch.cat([t_idx, pts], dim=1)[None]
        _=self.cotracker(video_chunk=video, is_first_step=True, add_support_grid=False, queries=queries)

    def track(self, new_frame, one_frame=True):
        self.buffer.append(new_frame.copy())
        chunk=np.stack(self._buf(),0)
        video=(torch.from_numpy(chunk).permute(0,3,1,2)[None].float().to(self.device)/255.0)
        tr,_=self.cotracker(video_chunk=video); out=tr[0]
        return out[-1].cpu().numpy() if one_frame else out.cpu().numpy()

# ---------------- Helpers ----------------
def get_rgb_sensor(profile):
    dev=profile.get_device()
    for s in dev.query_sensors():
        try:
            name=s.get_info(rs.camera_info.name).lower()
            if "rgb" in name: return s
        except: pass
    return dev.query_sensors()[1]

# ---------------- Main ----------------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--aff_ckpt", required=True)
    ap.add_argument("--cot_ckpt", required=True)
    ap.add_argument("--affs", nargs='+', default=["hold"])
    ap.add_argument("--mask_thresh", type=float, default=0.12)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crop_xyxy", type=int, nargs=4, default=[280,120,1280,680], help="x1 y1 x2 y2")
    ap.add_argument("--num_anchors", type=int, default=50, help="candidates per ROI")
    ap.add_argument("--final_points", type=int, default=15)
    # new style knobs
    ap.add_argument("--glow_radius", type=int, default=21)
    ap.add_argument("--glow_alpha", type=float, default=0.55)
    ap.add_argument("--core_alpha", type=float, default=0.22)
    ap.add_argument("--point_radius", type=int, default=8)  # <— your control
    args=ap.parse_args()
    affs_norm = [_norm_aff(a) for a in args.affs]


    os.makedirs(args.out_dir, exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Loading OOAL model...")
    # aff_model=build_affordance_model(args.aff_ckpt, device)
    aff_model = build_affordance_model(args.aff_ckpt, device, affs_norm)


    pipeline=rs.pipeline(); cfg=rs.config()
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, 30)
    pipeline.start(cfg)

    x1,y1,x2,y2=args.crop_xyxy

    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prof=pipeline.get_active_profile()
        rgb=get_rgb_sensor(prof)
        for opt,val in [(rs.option.enable_auto_exposure,0),(rs.option.enable_auto_white_balance,0),
                        (rs.option.white_balance,3800),(rs.option.exposure,125),(rs.option.gain,1)]:
            try:
                if rgb.supports(opt): rgb.set_option(opt, float(val))
            except: pass

        for _ in range(15): pipeline.wait_for_frames()
        frames=pipeline.wait_for_frames(); cf=frames.get_color_frame()
        if not cf: raise RuntimeError("No color frame")
        full=np.asanyarray(cf.get_data())

        # ---- crop immediately ----
        first=full[y1:y2, x1:x2].copy()
        cv2.imwrite(os.path.join(args.out_dir,f"cropped_first_frame_{timestamp}.png"), first)

        # ---- affordances ----
        # masks, _, heats = compute_affordance_masks(first, aff_model, args.affs, args.mask_thresh)
        masks, _, heats = compute_affordance_masks(first, aff_model, affs_norm, args.mask_thresh)


        # ---- glow mask (no borders) ----
        # shaded = overlay_glow_mask(first, args.affs, masks, heats,
        #                            glow_radius=args.glow_radius,
        #                            glow_alpha=args.glow_alpha,
        #                            core_alpha=args.core_alpha)
        shaded = overlay_glow_mask(first, affs_norm, masks, heats,
                                glow_radius=args.glow_radius,
                                glow_alpha=args.glow_alpha,
                                core_alpha=args.core_alpha)



        # ---- DINO anchors → EXACT 15 points ----
        # anchors_by_aff = get_affordance_anchors(first, masks, args.affs, K=args.num_anchors, pad=5)
        # pts_xy, aff_map = select_points_kmeans(anchors_by_aff, heats,
        #                                        final_k=args.final_points,
        #                                        top_candidates=max(args.num_anchors, 50))
        anchors_by_aff = get_affordance_anchors(first, masks, affs_norm, K=args.num_anchors, pad=5)
        pts_xy, aff_map = select_points_kmeans(anchors_by_aff, heats,
                                            final_k=args.final_points,
                                            top_candidates=max(args.num_anchors, 50))
        


        if len(pts_xy)==0:
            log.warning("No anchors found; saving mask only.")
            cv2.imwrite(os.path.join(args.out_dir,f"aff_mask_points_{timestamp}.png"), shaded)
            return

        # ---- fused viz (sleek dots; no labels, no borders) ----
        # combo = draw_points_sleek(shaded, pts_xy, aff_map, args.affs, radius=args.point_radius)
        combo = draw_points_sleek(shaded, pts_xy, aff_map, affs_norm, radius=args.point_radius)
        cv2.imwrite(os.path.join(args.out_dir,f"aff_mask_points_{timestamp}.png"), combo)

        # ---- tracker warmup on these 15 ----
        tracker=OnlinePointTracker(args.cot_ckpt, device=device)
        tracker.warmup(first, pts_xy)  # pts are (x,y)
        cv2.imwrite(os.path.join(args.out_dir,f"first_frame_with_points_{timestamp}.png"), combo)

    finally:
        pipeline.stop()
        log.info("Pipeline stopped. Done.")

if __name__ == "__main__":
    main()
