#!/usr/bin/env python3
import os, glob, json, csv, argparse, logging
import numpy as np
import cv2, torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from models.ooal import Net as OOALNet
from data.agd20k_ego import SEEN_AFF
from d3_utils.correspondences import find_correspondences

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("refpack")

# match inference_pretty.py
_aff_tf = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop((224, 224)),
    T.ToTensor(),
    T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])

def build_affordance_model(ckpt, device):
    model = OOALNet(type("A", (), {"class_names": SEEN_AFF})(), 768, 512).to(device).eval()
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"], strict=False)
    return model

def load_first_image(path):
    if os.path.isdir(path):
        paths = glob.glob(os.path.join(path, "*.png")) + glob.glob(os.path.join(path, "*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No images in {path}")
        try:
            paths = sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        except Exception:
            paths = sorted(paths)
        img_path = paths[0]
    else:
        img_path = path
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    log.info(f"Loaded reference image: {img_path}  (W×H={img.shape[1]}×{img.shape[0]})")
    return img, img_path

@torch.no_grad()
def compute_affordance_mask(frame_bgr, model, affordances, mask_thresh, dilate_iter, device):
    H, W = frame_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    t = _aff_tf(pil).unsqueeze(0).to(device)

    maps = []
    for a in affordances:
        idx = SEEN_AFF.index(a)
        out = model(t, gt_aff=torch.tensor([idx], device=device))
        hm  = F.interpolate(out.unsqueeze(1), (H, W), mode="bilinear", align_corners=False)\
               .squeeze().cpu().numpy()
        hm = (hm - hm.min()) / (hm.ptp() + 1e-6)
        maps.append(hm)
    combined = np.maximum.reduce(maps)

    raw = (combined > mask_thresh).astype(np.float32)
    raw = cv2.GaussianBlur(raw, (7,7), 0)
    mask = (raw > 0).astype(np.uint8)
    if dilate_iter > 0:
        mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=dilate_iter)
    return mask.astype(bool), combined

def crop_to_mask(img, mask, pad):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None, None
    H, W = img.shape[:2]
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    return img[y0:y1, x0:x1], (int(y0), int(y1), int(x0), int(x1))

def self_match_anchors(img_bgr, mask, crop_coords, K, load_size, stride, thresh):
    """ROI→ROI self match with DINO, then map back to FULL image and filter by mask."""
    if crop_coords is None:
        return []
    y0, y1, x0, x1 = crop_coords
    roi = img_bgr[y0:y1, x0:x1]

    pts_crop, _, pil_crop, _ = find_correspondences(
        cv2.cvtColor(roi, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(roi, cv2.COLOR_BGR2RGB),
        num_pairs=K,
        load_size=load_size,
        layer=9,
        facet="key",
        bin=True,
        thresh=thresh,
        model_type="dino_vits8",
        stride=stride
    )

    h_crop, w_crop = pil_crop.size[1], pil_crop.size[0]
    sx = (x1 - x0) / w_crop
    sy = (y1 - y0) / h_crop

    anchors = [(y*sy + y0, x*sx + x0) for (y, x) in pts_crop]

    out = []
    H, W = mask.shape
    for y, x in anchors:
        iy, ix = int(round(y)), int(round(x))
        if 0 <= iy < H and 0 <= ix < W and mask[iy, ix]:
            out.append((float(y), float(x)))
    return out

def save_reference_pack(out_dir, ref_img, ref_mask, crop_coords, roi_img, anchors, args, src_path):
    os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, "ref_image.png"), ref_img)
    cv2.imwrite(os.path.join(out_dir, "ref_mask.png"), (ref_mask.astype(np.uint8) * 255))

    mask3 = np.dstack([ref_mask.astype(np.uint8) * 255] * 3)
    overlay = cv2.addWeighted(ref_img, 0.6, mask3, 0.3, 0)
    cv2.imwrite(os.path.join(out_dir, "aff_mask_overlay.png"), overlay)

    if roi_img is not None:
        cv2.imwrite(os.path.join(out_dir, "ref_roi.png"), roi_img)

    y0, y1, x0, x1 = map(int, crop_coords)
    with open(os.path.join(out_dir, "ref_crop_coords.json"), "w") as f:
        json.dump({"y0": y0, "y1": y1, "x0": x0, "x1": x1}, f, indent=2)

    params = {
        "source": src_path,
        "aff_ckpt": args.aff_ckpt,
        "affordances": args.affs,
        "mask_thresh": args.mask_thresh,
        "dilate": args.dilate,
        "pad": args.pad,
        "initial_anchors": args.initial_anchors,
        "max_points": args.max_points,
        "dino": {
            "model_type": "dino_vits8",
            "layer": 9,
            "facet": "key",
            "load_size": args.load_size,
            "stride": args.stride,
            "thresh": args.thresh
        },
        "image_size": {"H": int(ref_img.shape[0]), "W": int(ref_img.shape[1])}
    }
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(params, f, indent=2)

    if anchors:
        np.save(os.path.join(out_dir, "ref_anchors.npy"), np.array(anchors, dtype=np.float32))
        with open(os.path.join(out_dir, "ref_anchors.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["y", "x"]); w.writerows(anchors)

        vis = ref_img.copy()
        for (y, x) in anchors[:args.max_points]:
            cv2.circle(vis, (int(round(x)), int(round(y))), 5, (0, 255, 0), -1)
        cv2.imwrite(os.path.join(out_dir, "ref_anchors_vis.png"), vis)

def main():
    p = argparse.ArgumentParser()
    # same names + defaults as your batch script
    p.add_argument("--input", required=True, help="reference image file OR folder (uses first image)")
    p.add_argument("--out_dir", required=True, help="where to save the reference pack")
    p.add_argument("--aff_ckpt", required=True)
    p.add_argument("--affs", nargs="+", default=["hold"])
    p.add_argument("--mask_thresh", type=float, default=0.1)   # <- match batch
    p.add_argument("--cot_ckpt", default="", help="(unused here, kept for CLI parity)")
    p.add_argument("--initial_anchors", type=int, default=100) # <- match batch
    p.add_argument("--max_points", type=int, default=15)       # <- match batch
    p.add_argument("--pad", type=int, default=20)              # <- match batch
    p.add_argument("--dilate", type=int, default=1)            # <- match batch
    p.add_argument("--stride", type=int, default=8)            # <- match batch
    p.add_argument("--load_size", type=int, default=112)       # <- match batch
    p.add_argument("--thresh", type=float, default=0.0)        # <- match batch
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    model = build_affordance_model(args.aff_ckpt, device)

    ref_img, src_path = load_first_image(args.input)
    ref_mask, _ = compute_affordance_mask(
        ref_img, model, args.affs, args.mask_thresh, args.dilate, device
    )

    roi_img, crop_coords = crop_to_mask(ref_img, ref_mask, pad=args.pad)
    if roi_img is None:
        raise RuntimeError("Affordance mask is empty; cannot create reference ROI.")

    anchors = self_match_anchors(
        ref_img, ref_mask, crop_coords,
        K=args.initial_anchors, load_size=args.load_size,
        stride=args.stride, thresh=args.thresh
    )
    log.info(f"Valid self-match anchors on mask: {len(anchors)} (requested {args.initial_anchors})")

    save_reference_pack(args.out_dir, ref_img, ref_mask, crop_coords, roi_img, anchors, args, src_path)
    log.info(f"Reference pack saved to: {args.out_dir}")

if __name__ == "__main__":
    main()