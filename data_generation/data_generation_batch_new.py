import torch, cv2, numpy as np, imageio
import logging
import os
import argparse
import glob
import csv
from models.ooal import Net as OOALNet
from data.agd20k_ego import SEEN_AFF
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image
from d3_utils.correspondences import find_correspondences, draw_correspondences
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def build_affordance_model(checkpoint_path, device):
    """Load affordance model once at startup"""
    model = OOALNet(
        type("A", (), {"class_names": SEEN_AFF})(),
        768, 512
    ).to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    return model

# — exactly match inference_pretty.py's transform
_aff_tf = T.Compose([
    T.Resize(256),                 # was (256, 256) — this keeps AR
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
])

# ---- Pretty affordance overlay (identical to inference_pretty.py) ----
def render_affordance_pretty_overlay(
    frame_bgr,
    model,
    affordances,
    class_names,
    threshold=0.6,
    colors_rgb=None
):
    """
    Returns:
      overlay_bgr: (224,224,3) uint8 image with pretty affordance overlay
      preds_224:   dict {aff: 224x224 float heatmap in [0,1]} for each affordance
    Behavior matches inference_pretty.py exactly.
    """
    if colors_rgb is None:
        colors_rgb = {
            'hold': (255, 0, 0),   # red
            'cut' : (255, 255, 0), # yellow
        }
    colors_bgr = {k: (v[2], v[1], v[0]) for k, v in colors_rgb.items()}

    # 1) preprocess EXACTLY like inference_pretty.py
    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    img_tensor = _aff_tf(img_pil).unsqueeze(0).to(next(model.parameters()).device)

    # 2) forward per-aff, per-aff normalize to [0,1]
    preds_224 = {}
    with torch.no_grad():
        for aff in affordances:
            idx = class_names.index(aff)
            pred = model(img_tensor, gt_aff=torch.tensor([idx], device=img_tensor.device))
            pred = pred.squeeze().cpu().numpy()
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            preds_224[aff] = pred

    # 3) build overlay EXACTLY like inference_pretty.py
    # background = 224x224 BGR, slightly darkened
    img_for_overlay = np.array(img_pil.resize((224, 224)))[:, :, ::-1]  # RGB->BGR
    img_for_overlay = (img_for_overlay * 0.7).astype(np.uint8)

    mask_canvas = np.zeros_like(img_for_overlay)  # (224,224,3)
    for aff, pred in preds_224.items():
        binary = (pred > threshold).astype(np.float32)
        binary = cv2.GaussianBlur(binary, (7, 7), 0)

        color = colors_bgr.get(aff, (0, 255, 0))  # default green
        colored = np.zeros_like(mask_canvas)
        for i in range(3):
            colored[:, :, i] = binary * color[i]

        # MAX-compose, same style as your script
        mask_canvas = np.maximum(mask_canvas, colored)

    overlay_bgr = cv2.addWeighted(img_for_overlay, 0.6, mask_canvas, 0.8, 0)
    return overlay_bgr, preds_224

@torch.no_grad()
def compute_affordance_mask(
    frame_bgr,
    model,
    affordance_list,
    mask_thresh=0.6,      # used only when robust=False
    dilate=0,
    robust=True,          # <- single toggle; True mimics vis_repr + blade-safe behavior
    keep_frac=0.10        # fraction to keep when robust=True (top 10%)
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
        # vis_repr-style: keep top keep_frac area; gentle smoothing; optional light dilation
        thr  = np.quantile(combined, 1.0 - float(keep_frac))
        mask = (combined > thr).astype(np.float32)

        # gentle blur so thin structures survive
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
        mask = (mask > 0.2).astype(np.uint8)

        # reconnect skinny bits (blades) if requested
        if dilate > 0:
            mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=int(dilate))
    else:
        # legacy absolute threshold path
        binary = (combined >= float(mask_thresh)).astype(np.float32)
        binary = cv2.GaussianBlur(binary, (7, 7), 0)
        mask   = (binary >= 0.5).astype(np.uint8)
        if dilate > 0:
            mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=int(dilate))

    return mask.astype(bool), combined

def get_affordance_anchors(img, mask, K=200, pad=5, load_size=112, stride=8, thresh=0.0):
    """
    Extract dense DINO anchors from affordance ROI.
    
    Args:
        img: H×W×3 BGR numpy array
        mask: H×W boolean mask where True = affordance regions
        K: number of anchors to extract
        pad: padding around the ROI bounding box
        load_size: DINO load_size parameter
        stride: DINO stride parameter
        thresh: DINO threshold parameter
    
    Returns:
        list of (y, x) coordinates in full-image resolution
    """
    # 1) Get tight bounding box around affordance mask
    ys, xs = np.where(mask)
    if len(ys) == 0:  # No active pixels in mask
        return []
    
    H, W = img.shape[:2]
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    
    # 2) Crop image to ROI
    roi = img[y0:y1, x0:x1]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    
    # 3) Run DINO self-match on the ROI crop
    pts_crop, _, pil_crop, _ = find_correspondences(
        roi_rgb, roi_rgb,
        num_pairs=K, load_size=load_size,
        layer=9, facet="key", bin=True,
        thresh=thresh, model_type="dino_vits8",
        stride=stride
    )
    
    # 4) Scale and re-offset points back to full-image coordinates
    h_crop, w_crop = pil_crop.size[1], pil_crop.size[0]
    scale_x = (x1 - x0) / w_crop
    scale_y = (y1 - y0) / h_crop
    
    anchors_px = [
        (y * scale_y + y0, x * scale_x + x0)
        for (y, x) in pts_crop
    ]
    
    # 5) Final mask filter to ensure points are in affordance region
    anchors_px = [
        (y, x) for (y, x) in anchors_px
        if 0 <= int(y) < mask.shape[0] and 0 <= int(x) < mask.shape[1]
        and mask[int(y), int(x)]
    ]
    
    return anchors_px

def crop_to_mask(img, mask, pad=5):
    """
    Crop image to the bounding box of the mask with padding.
    
    Args:
        img: H×W×3 BGR numpy array
        mask: H×W boolean mask
        pad: padding around the bounding box
    
    Returns:
        cropped image and the crop coordinates (y0, y1, x0, x1)
    """
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None, None
    
    H, W = img.shape[:2]
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    
    roi = img[y0:y1, x0:x1]
    return roi, (y0, y1, x0, x1)

def scale_back_and_filter(pts_ref, pts_tgt, pil_ref, pil_tgt, ref_mask, tgt_mask, 
                         ref_shape, tgt_shape, ref_crop_coords, tgt_crop_coords, pad=5):
    """
    Scale correspondence points back to full-frame coordinates and filter by masks.
    
    Args:
        pts_ref, pts_tgt: correspondence points in crop coordinates
        pil_ref, pil_tgt: PIL images of the crops
        ref_mask, tgt_mask: boolean masks
        ref_shape, tgt_shape: (H, W) of full frames
        ref_crop_coords, tgt_crop_coords: (y0, y1, x0, x1) crop coordinates
        pad: padding used for cropping
    
    Returns:
        anchors_ref, anchors_tgt: filtered lists of (y, x) coordinates
    """
    if ref_crop_coords is None or tgt_crop_coords is None:
        return [], []
    
    y0_ref, y1_ref, x0_ref, x1_ref = ref_crop_coords
    y0_tgt, y1_tgt, x0_tgt, x1_tgt = tgt_crop_coords
    
    # Scale factors
    h_ref_crop, w_ref_crop = pil_ref.size[1], pil_ref.size[0]
    h_tgt_crop, w_tgt_crop = pil_tgt.size[1], pil_tgt.size[0]
    
    scale_x_ref = (x1_ref - x0_ref) / w_ref_crop
    scale_y_ref = (y1_ref - y0_ref) / h_ref_crop
    scale_x_tgt = (x1_tgt - x0_tgt) / w_tgt_crop
    scale_y_tgt = (y1_tgt - y0_tgt) / h_tgt_crop
    
    # Scale points back to full-frame coordinates
    pts_ref_full = [
        (y * scale_y_ref + y0_ref, x * scale_x_ref + x0_ref)
        for (y, x) in pts_ref
    ]
    pts_tgt_full = [
        (y * scale_y_tgt + y0_tgt, x * scale_x_tgt + x0_tgt)
        for (y, x) in pts_tgt
    ]
    
    # Filter by masks to ensure points are in affordance regions
    good_pairs = []
    for (y_ref, x_ref), (y_tgt, x_tgt) in zip(pts_ref_full, pts_tgt_full):
        i_ref, j_ref = int(round(y_ref)), int(round(x_ref))
        i_tgt, j_tgt = int(round(y_tgt)), int(round(x_tgt))
        
        if (0 <= i_ref < ref_mask.shape[0] and 0 <= j_ref < ref_mask.shape[1] and
            0 <= i_tgt < tgt_mask.shape[0] and 0 <= j_tgt < tgt_mask.shape[1] and
            ref_mask[i_ref, j_ref] and tgt_mask[i_tgt, j_tgt]):
            good_pairs.append(((y_ref, x_ref), (y_tgt, x_tgt)))
    
    # Unzip back into two equal-length lists
    if good_pairs:
        anchors_ref, anchors_tgt = zip(*good_pairs)
        return list(anchors_ref), list(anchors_tgt)
    else:
        return [], []

def save_tracks_csv(tracks, demo_out, max_points, num_valid_points):
    """Save tracking data to CSV with exactly max_points columns."""
    csv_path = os.path.join(demo_out, "tracks.csv")
    header = ["frame"] + sum([[f"obj_x{i+1}", f"obj_y{i+1}"] for i in range(max_points)], [])
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for t, pts in enumerate(tracks):
            row = [t]
            for i in range(max_points):
                if i < num_valid_points:
                    x, y = pts[i]
                else:
                    x, y = -1, -1
                row += [x, y]
            writer.writerow(row)
    
    logging.info(f"Saved tracks CSV: {csv_path}")

def save_tracks_gif(tracks, frames, demo_out, gif_name, num_valid_points):
    """Save tracking visualization as GIF."""
    vis = []
    for idx, pts in enumerate(tracks):
        img = frames[idx].copy()
        for i, (x, y) in enumerate(pts):
            if i < num_valid_points and x != -1 and y != -1:
                cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)  # green
        vis.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    gif_path = os.path.join(demo_out, gif_name)
    imageio.mimsave(gif_path, vis, fps=10)
    logging.info(f"Saved GIF: {gif_path}")

class OnlinePointTracker:
    def __init__(self, ckpt_path, device="cuda", window_len=16):
        """
        Lightweight wrapper around CoTracker3's online API.
        - ckpt_path: path to scaled_online.pth
        - device:    "cuda" or "cpu"
        - window_len: how many frames the sliding window holds (must match your warm-up buffer)
        """
        self.device     = device
        self.window_len = window_len

        # 1) load the online model
        self.cotracker = torch.hub.load(
            "facebookresearch/co-tracker",
            "cotracker3_online"
        ).to(device).eval()

        # 2) inject your weights
        raw = torch.load(ckpt_path, map_location=device)
        sd  = raw.get("model", raw.get("state_dict", raw))
        clean = {k.replace("model.", ""): v for k, v in sd.items()}
        self.cotracker.model.load_state_dict(clean)

        # 3) simple sliding buffer
        self.buffer = []

    def _get_buffer_slice(self):
        """Return exactly window_len frames, padding with the first frame if needed."""
        if len(self.buffer) < self.window_len:
            # pad with the very first frame
            pad_n = self.window_len - len(self.buffer)
            return [self.buffer[0]] * pad_n + self.buffer
        else:
            # just the last window_len frames
            return self.buffer[-self.window_len:]

    def warmup(self, first_frame, query_pts):
        """
        first_frame : HxWx3 BGR numpy array
        query_pts   : Kx2 float array of (x,y) pixel coords
        """
        if len(query_pts) == 0:
            raise RuntimeError("No query points provided for tracking")
            
        # reset buffer and fill with the same frame
        self.buffer = [first_frame.copy() for _ in range(self.window_len)]
        
        chunk = np.stack(self._get_buffer_slice(), 0)  # [T, H, W, 3]

        # to tensor [1, T, 3, H, W]
        video = (torch.from_numpy(chunk)
                      .permute(0,3,1,2)[None]
                      .float().to(self.device) / 255.0)

        # build queries = (t_index, x, y) for each point
        # t_index = last frame in window
        K = query_pts.shape[0]
        t_idx = torch.full((K,1), self.window_len-1, device=self.device, dtype=torch.float32)
        pts   = torch.tensor(query_pts, device=self.device, dtype=torch.float32)  # [K,2]
        queries = torch.cat([t_idx, pts], dim=1)[None]  # [1, K, 3]

        # first call seeds cotracker.queries, no return
        _ = self.cotracker(
            video_chunk=video,
            is_first_step=True,
            add_support_grid=False,
            queries=queries
        )

    def track(self, new_frame, one_frame=True):
        """
        new_frame : HxWx3 BGR numpy array
        one_frame : if True, returns only the newest positions [K×2]
        """
        # append & keep only the last window_len frames
        self.buffer.append(new_frame.copy())
        # now buffer[-window_len:] is exactly window_len frames
        
        chunk = np.stack(self._get_buffer_slice(), 0)

        video = (torch.from_numpy(chunk)
                      .permute(0,3,1,2)[None]
                      .float().to(self.device) / 255.0)

        # streaming call re-uses self.cotracker.queries internally
        tr, _ = self.cotracker(video_chunk=video)

        out = tr[0]  # [T, K, 2]
        if one_frame:
            # return just the newest positions
            return out[-1].cpu().numpy()  # (K,2)
        else:
            # return the whole tracked history
            return out.cpu().numpy()       # (T, K, 2)

def load_images_from_folder(folder):
    """Load all images from a folder, sorted by the integer prefix of the filename."""
    paths = glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg"))
    # Filter to only include files with numeric prefixes like "1.png", "2.png", etc.
    numeric_paths = []
    for p in paths:
        basename = os.path.splitext(os.path.basename(p))[0]
        if basename.isdigit():
            numeric_paths.append(p)
    
    # Sort by the numeric prefix
    numeric_paths = sorted(numeric_paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    imgs = [cv2.imread(p) for p in numeric_paths]
    return imgs, numeric_paths

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", required=True,
                        help="folder containing one subfolder per demo (each with images)")
    parser.add_argument("--output_root", required=True,
                        help="where to write per-demo outputs (overlay, tracks.csv, gif)")
    parser.add_argument("--aff_ckpt", required=True, help="path to affordance checkpoint")
    parser.add_argument("--affs", nargs='+', default=["hold"], help="affordance list")
    parser.add_argument("--mask_thresh", type=float, default=0.6, help="threshold for affordance mask (used only when robust=False)")
    parser.add_argument("--robust", action="store_true", default=True, help="use robust quantile-based thresholding (default: True)")
    parser.add_argument("--no_robust", dest="robust", action="store_false", help="use legacy absolute thresholding")
    parser.add_argument("--keep_frac", type=float, default=0.10, help="fraction of top activations to keep when robust=True (default: 0.10)")
    
    # Recommended settings:
    # - For 'cut' (knife blade): robust=True, keep_frac=0.07-0.12, dilate=1
    # - For 'hold' (chunky regions): robust=True (default) or robust=False for stricter thresholding
    parser.add_argument("--cot_ckpt", required=True, help="path to cotracker checkpoint")
    parser.add_argument("--initial_anchors", type=int, default=100, help="how many DINO pairs to ask for")
    parser.add_argument("--max_points", type=int, default=15, help="how many to keep after mask-filtering")
    parser.add_argument("--pad", type=int, default=20, help="grow ROI by this many pixels")
    parser.add_argument("--dilate", type=int, default=0, help="binary mask dilation iterations")
    parser.add_argument("--stride", type=int, default=8, help="DINO stride: smaller→denser matches (e.g. 4 or 2)")
    parser.add_argument("--load_size", type=int, default=112, help="DINO load_size passed to find_correspondences")
    parser.add_argument("--thresh", type=float, default=0.0, help="DINO threshold: lower→more matches (e.g. 0.0 for max matches)")
    parser.add_argument("--out_gif", default="tracked_online.gif", help="output gif filename")
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_root, exist_ok=True)
    logging.info(f"Output directory: {args.output_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Loading affordance model...")
    aff_model = build_affordance_model(args.aff_ckpt, device)
    logging.info("Affordance model loaded")
    
    # Log the affordance processing mode
    if args.robust:
        logging.info(f"Using ROBUST mode: quantile threshold (keep top {args.keep_frac*100:.1f}%) + gentle blur")
    else:
        logging.info(f"Using LEGACY mode: absolute threshold ({args.mask_thresh}) + strong blur")

    # 1) Discover and split demo subfolders
    all_demos = sorted([
        d for d in os.listdir(args.input_root)
        if os.path.isdir(os.path.join(args.input_root, d))
    ])
    
    if not all_demos:
        logging.error("No demo folders found in input_root!")
        exit(1)
    
    ref_demo = all_demos[0]
    target_demos = all_demos[1:]
    
    logging.info(f"Reference demo: {ref_demo}")
    logging.info(f"Target demos: {target_demos}")

    # 2) Load reference frames & build its anchors once
    ref_folder = os.path.join(args.input_root, ref_demo)
    ref_frames, _ = load_images_from_folder(ref_folder)
    if not ref_frames:
        logging.error(f"No images found in reference demo {ref_demo}!")
        exit(1)
    
    ref0 = ref_frames[0]
    logging.info(f"Reference frame size: {ref0.shape[1]}x{ref0.shape[0]}")

    # 2a) Affordance on ref0
    ref_mask, _ = compute_affordance_mask(
        ref0, aff_model, args.affs, args.mask_thresh, args.dilate,
        robust=args.robust, keep_frac=args.keep_frac
    )

    # 2b) ROI-crop + self-match DINO to get ref_anchors
    ref_anchors = get_affordance_anchors(
        ref0, ref_mask,
        K=args.initial_anchors, pad=args.pad,
        load_size=args.load_size, stride=args.stride,
        thresh=args.thresh
    )
    
    # Trim or pad to exactly max_points slots
    if len(ref_anchors) > args.max_points:
        ref_anchors = ref_anchors[:args.max_points]
    elif len(ref_anchors) < args.max_points:
        ref_anchors += [(-1, -1)] * (args.max_points - len(ref_anchors))
    
    # Save reference overlay
    ref_out = os.path.join(args.output_root, ref_demo)
    os.makedirs(ref_out, exist_ok=True)
    
    # Save the pretty affordance overlay (identical to inference_pretty.py)
    pretty_overlay, _ = render_affordance_pretty_overlay(
        frame_bgr=ref0,
        model=aff_model,
        affordances=args.affs,
        class_names=SEEN_AFF,
        threshold=0.6
    )
    pretty_overlay_path = os.path.join(ref_out, "aff_pretty_ref.png")
    cv2.imwrite(pretty_overlay_path, pretty_overlay)
    logging.info(f"Saved pretty reference overlay: {pretty_overlay_path}")
    
    # Also save the original mask overlay for comparison
    ref_mask_3c = np.dstack([ref_mask.astype(np.uint8)*255]*3)
    ref_overlay = cv2.addWeighted(ref0, 0.6, ref_mask_3c, 0.3, 0)
    ref_overlay_path = os.path.join(ref_out, "aff_mask_overlay.png")
    cv2.imwrite(ref_overlay_path, ref_overlay)
    logging.info(f"Saved reference mask overlay: {ref_overlay_path}")

    # 2c) TRACK the reference demo itself:
    ref_valid_count = sum(1 for a in ref_anchors if a != (-1, -1))
    if ref_valid_count > 0:
        ref_queries = np.array([(x, y) for (y, x) in ref_anchors if (y, x) != (-1, -1)], float)
        ref_tracker = OnlinePointTracker(args.cot_ckpt, device=device)
        ref_tracker.warmup(ref0, ref_queries)
        ref_tracks = [ref_queries]
        for img in ref_frames[1:]:
            ref_tracks.append(ref_tracker.track(img))
        ref_tracks = np.stack(ref_tracks, 0)

        # save ref CSV & GIF
        save_tracks_csv(ref_tracks, ref_out, args.max_points, ref_valid_count)
        save_tracks_gif(ref_tracks, ref_frames, ref_out, args.out_gif, ref_valid_count)
        logging.info(f"Saved reference tracking results for {ref_demo}")
    else:
        logging.warning(f"No valid anchors found in reference demo {ref_demo}")
        # write empty CSV
        csv_path = os.path.join(ref_out, "tracks.csv")
        header = ["frame"] + sum([[f"obj_x{i+1}", f"obj_y{i+1}"] for i in range(args.max_points)], [])
        
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for t in range(len(ref_frames)):
                row = [t] + [-1, -1] * args.max_points
                writer.writerow(row)
        
        logging.info(f"Saved empty tracks CSV for reference: {csv_path}")

    # 3) Now loop over each target demo
    for demo in target_demos:
        demo_in = os.path.join(args.input_root, demo)
        demo_out = os.path.join(args.output_root, demo)
        os.makedirs(demo_out, exist_ok=True)
        
        logging.info(f"Processing target demo: {demo}")
        
        # 3a) Load only the first frame of this target
        tgt_frames, _ = load_images_from_folder(demo_in)
        if not tgt_frames:
            logging.warning(f"No images found in {demo_in}, skipping...")
            continue
            
        tgt0 = tgt_frames[0]
        logging.info(f"Target frame size: {tgt0.shape[1]}x{tgt0.shape[0]}")

        # 3b) Affordance mask + ROI crop on tgt0
        tgt_mask, _ = compute_affordance_mask(
            tgt0, aff_model, args.affs, args.mask_thresh, args.dilate,
            robust=args.robust, keep_frac=args.keep_frac
        )
        
        # Save target overlay
        # Save the pretty affordance overlay (identical to inference_pretty.py)
        pretty_overlay, _ = render_affordance_pretty_overlay(
            frame_bgr=tgt0,
            model=aff_model,
            affordances=args.affs,
            class_names=SEEN_AFF,
            threshold=0.6
        )
        pretty_overlay_path = os.path.join(demo_out, "aff_pretty_tgt.png")
        cv2.imwrite(pretty_overlay_path, pretty_overlay)
        logging.info(f"Saved pretty target overlay: {pretty_overlay_path}")
        
        # Also save the original mask overlay for comparison
        tgt_mask_3c = np.dstack([tgt_mask.astype(np.uint8)*255]*3)
        tgt_overlay = cv2.addWeighted(tgt0, 0.6, tgt_mask_3c, 0.3, 0)
        tgt_overlay_path = os.path.join(demo_out, "aff_mask_overlay.png")
        cv2.imwrite(tgt_overlay_path, tgt_overlay)
        logging.info(f"Saved target mask overlay: {tgt_overlay_path}")

        # 3c) Crop both ROIs
        ref_roi, ref_crop_coords = crop_to_mask(ref0, ref_mask, pad=args.pad)
        tgt_roi, tgt_crop_coords = crop_to_mask(tgt0, tgt_mask, pad=args.pad)
        
        if ref_roi is None or tgt_roi is None:
            logging.warning(f"Could not crop ROIs for {demo}, skipping...")
            continue
            
        # Debug: log crop sizes and save visualizations
        logging.info(f"Ref crop coords = {ref_crop_coords}, size={ref_roi.shape}")
        logging.info(f"Tgt crop coords = {tgt_crop_coords}, size={tgt_roi.shape}")
        
        # Save debug visualizations of the crops
        if ref_crop_coords is not None:
            vis_ref = ref0.copy()
            y0, y1, x0, x1 = ref_crop_coords
            cv2.rectangle(vis_ref, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imwrite(os.path.join(demo_out, "debug_ref_bbox.png"), vis_ref)
            
        if tgt_crop_coords is not None:
            vis_tgt = tgt0.copy()
            y0, y1, x0, x1 = tgt_crop_coords
            cv2.rectangle(vis_tgt, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imwrite(os.path.join(demo_out, "debug_tgt_bbox.png"), vis_tgt)

        # 3d) Cross-DINO between ref_roi and tgt_roi
        logging.info(f"Finding cross-demo correspondences for {demo}...")
        pts_ref, pts_tgt, pil_ref, pil_tgt = find_correspondences(
            cv2.cvtColor(ref_roi, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(tgt_roi, cv2.COLOR_BGR2RGB),
            num_pairs=args.initial_anchors,  # bump this to 100 for more raw candidates
            load_size=args.load_size,
            layer=9, facet="key", bin=True,
            thresh=args.thresh,
            model_type="dino_vits8",
            stride=args.stride
        )
        logging.info(f"Found {len(pts_ref)} raw correspondences between reference and {demo}")

        # 3e) Scale both sets of points back into full-frame coords
        anchors_ref, anchors_tgt = scale_back_and_filter(
            pts_ref, pts_tgt, pil_ref, pil_tgt,
            ref_mask, tgt_mask,
            ref0.shape[:2], tgt0.shape[:2],
            ref_crop_coords, tgt_crop_coords,
            pad=args.pad
        )
        
        logging.info(f"After filtering: {len(anchors_tgt)} valid correspondences for {demo}")

        # 3f) Now anchors_tgt is a list of (y,x) in this target's first frame.
        #     Warm up + track exactly like before:
        if len(anchors_tgt) > 0:
            # Convert to (x,y) format for tracker
            queries = np.array([(x, y) for (y, x) in anchors_tgt], float)
            
            tracker = OnlinePointTracker(args.cot_ckpt, device=device)
            tracker.warmup(tgt0, queries)
            
            # Track through each subsequent frame
            tracks = [queries]  # include frame 0 positions
            for img in tgt_frames[1:]:
                tracks.append(tracker.track(img))
            tracks = np.stack(tracks, 0)  # shape (T, L, 2)
            
            # 3g) Save CSV + GIF into demo_out
            save_tracks_csv(tracks, demo_out, args.max_points, len(anchors_tgt))
            save_tracks_gif(tracks, tgt_frames, demo_out, args.out_gif, len(anchors_tgt))
            
        else:
            logging.warning(f"No valid correspondences found for {demo}")
            # Still write CSV with all -1 values
            csv_path = os.path.join(demo_out, "tracks.csv")
            header = ["frame"] + sum([[f"obj_x{i+1}", f"obj_y{i+1}"] for i in range(args.max_points)], [])
            
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for t in range(len(tgt_frames)):
                    row = [t] + [-1, -1] * args.max_points
                    writer.writerow(row)
            
            logging.info(f"Saved empty tracks CSV: {csv_path}")

    logging.info("Cross-demo tracking completed!") 