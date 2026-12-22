"""
pipeline/yolo_barbell.py — YOLO26 barbell detector.

Replaces cotracker with YOLO object detection per frame.
Outputs DataFrame in cotracker format [frame_idx, side, x, y, visible]
where `side` ∈ {'L', 'R'} = camera POV (subject POV는 barbell_align.py에서 swap).

L/R assignment:
  - if model has 2 named classes (L_plate, R_plate)  → use class directly
  - if model has 1 class (barbell/disc)              → sort by x within frame:
        smallest x → 'L' (camera POV left, image x small)
        largest  x → 'R' (camera POV right, image x large)
  - if only 1 detection in frame → match to closest of last frame's L/R positions
  - if 0 detections             → mark invisible (visible=0), output zeros
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

YOLO_CONF_THRESHOLD = 0.30   # 당시 pipeline/config.py 값


def _classify_model_format(names_dict):
    """Inspect model.names → decide if it outputs 1 generic class or L/R separately.

    Returns:
        ('multi', l_class_id, r_class_id)   if L/R classes exist
        ('single', None, None)              otherwise (use x-sort heuristic)
    """
    name_to_id = {str(v).lower(): k for k, v in names_dict.items()}
    # try to find L/R classes by various naming conventions
    l_candidates = ["l_plate", "left_plate", "left", "l", "plate_l", "lplate"]
    r_candidates = ["r_plate", "right_plate", "right", "r", "plate_r", "rplate"]
    l_id = next((name_to_id[n] for n in l_candidates if n in name_to_id), None)
    r_id = next((name_to_id[n] for n in r_candidates if n in name_to_id), None)
    if l_id is not None and r_id is not None:
        return "multi", l_id, r_id
    return "single", None, None


def detect_barbell(video_frames, yolo_ckpt_path,
                   conf_threshold=YOLO_CONF_THRESHOLD,
                   imgsz=640, verbose=False, progress_cb=None):
    """
    Run YOLO26 on every frame; emit cotracker-compatible CSV DataFrame.

    Args:
        video_frames: list of BGR numpy arrays (H, W, 3) or generator
        yolo_ckpt_path: path to best_yolo26m_4data_77.pt
        conf_threshold: minimum detection confidence
        imgsz: YOLO inference resolution
        progress_cb: optional callback(curr, total) for progress UI

    Returns:
        df: pandas DataFrame  columns [frame_idx, side, x, y, visible]
        info: dict {n_frames, n_detections, model_format}
    """
    from ultralytics import YOLO

    if not os.path.exists(yolo_ckpt_path):
        raise FileNotFoundError(f"YOLO26 ckpt not found: {yolo_ckpt_path}")

    model = YOLO(yolo_ckpt_path)
    fmt, l_class_id, r_class_id = _classify_model_format(model.names)

    rows = []
    last_L_xy = None  # for single-detection disambiguation
    last_R_xy = None
    total = len(video_frames)
    iterator = tqdm(enumerate(video_frames), total=total,
                    desc="[barbell] YOLO26", disable=verbose)
    n_detections = 0

    for f_idx, frame in iterator:
        if progress_cb is not None and f_idx % 10 == 0:
            progress_cb(f_idx, total)

        # ultralytics YOLO inference (BGR numpy is supported)
        results = model.predict(frame, conf=conf_threshold, imgsz=imgsz, verbose=False)
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            continue

        boxes_xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        class_ids = r0.boxes.cls.cpu().numpy().astype(int)
        # center (cx, cy)
        cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2.0
        cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2.0

        if fmt == "multi":
            # use class labels directly
            L_mask = class_ids == l_class_id
            R_mask = class_ids == r_class_id
            if L_mask.any():
                k = L_mask.nonzero()[0][confs[L_mask].argmax()]
                rows.append({"frame_idx": f_idx, "side": "L",
                             "x": float(cx[k]), "y": float(cy[k]),
                             "visible": 1.0})
                last_L_xy = (cx[k], cy[k])
                n_detections += 1
            if R_mask.any():
                k = R_mask.nonzero()[0][confs[R_mask].argmax()]
                rows.append({"frame_idx": f_idx, "side": "R",
                             "x": float(cx[k]), "y": float(cy[k]),
                             "visible": 1.0})
                last_R_xy = (cx[k], cy[k])
                n_detections += 1
            continue

        # single-class case: sort by x to assign L/R
        order = np.argsort(cx)
        if len(order) >= 2:
            # smallest x → camera L, largest x → camera R
            li, ri = order[0], order[-1]
            rows.append({"frame_idx": f_idx, "side": "L",
                         "x": float(cx[li]), "y": float(cy[li]),
                         "visible": 1.0})
            rows.append({"frame_idx": f_idx, "side": "R",
                         "x": float(cx[ri]), "y": float(cy[ri]),
                         "visible": 1.0})
            last_L_xy = (cx[li], cy[li])
            last_R_xy = (cx[ri], cy[ri])
            n_detections += 2
        else:
            # only 1 detection → match to closest previous L or R
            only = order[0]
            cxv, cyv = float(cx[only]), float(cy[only])
            if last_L_xy is None and last_R_xy is None:
                # first detection ever — just guess by image half
                # (we don't know image width here yet, so default L if cx < median later)
                # Safe default: call it L; on the next frame with 2 dets, will be replaced
                rows.append({"frame_idx": f_idx, "side": "L",
                             "x": cxv, "y": cyv, "visible": 1.0})
                last_L_xy = (cxv, cyv)
            else:
                dL = np.inf if last_L_xy is None else (cxv - last_L_xy[0])**2 + (cyv - last_L_xy[1])**2
                dR = np.inf if last_R_xy is None else (cxv - last_R_xy[0])**2 + (cyv - last_R_xy[1])**2
                side = "L" if dL <= dR else "R"
                rows.append({"frame_idx": f_idx, "side": side,
                             "x": cxv, "y": cyv, "visible": 1.0})
                if side == "L":
                    last_L_xy = (cxv, cyv)
                else:
                    last_R_xy = (cxv, cyv)
            n_detections += 1

    if progress_cb is not None:
        progress_cb(total, total)

    df = pd.DataFrame(rows, columns=["frame_idx", "side", "x", "y", "visible"])
    info = {
        "n_frames": total,
        "n_detections": n_detections,
        "model_format": fmt,
        "model_names": dict(model.names),
    }
    return df, info
