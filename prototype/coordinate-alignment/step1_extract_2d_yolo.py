"""
step1_extract_2d_yolo.py — YOLOv8-Pose 기반 2D keypoint 추출 (mmpose 대체)

원본 step1_extract_2d.py(RTMDet + ViTPose)와 동일한 출력 포맷:
  - keypoints_2d_<video_name>.npy : shape (T, 17, 3), COCO-17, 픽셀, [x, y, conf]
  - keypoints_2d_<video_name>.csv : 동일 데이터의 CSV

따라서 step5는 변경 없이 이 출력을 그대로 사용 가능.

설치:
  pip install ultralytics

처음 실행하면 yolov8m-pose.pt 가중치(~25MB)가 자동 다운로드됨.

사용:
  python step1_extract_2d_yolo.py                              # config.INPUT_VIDEO 사용
  python step1_extract_2d_yolo.py --video path/to/video.mp4
  python step1_extract_2d_yolo.py --video ... --model yolov8x-pose.pt  # 더 정확한 모델
"""
import os
import sys
import csv
import argparse

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    INPUT_VIDEO, KEYPOINTS_2D_PATH, OUTPUT_DIR, COCO_KEYPOINTS,
)

# YOLOv8-Pose 모델 선택 가이드:
#   yolov8n-pose.pt : nano    가장 빠름  COCO mAP 50.4
#   yolov8s-pose.pt : small             COCO mAP 60.0
#   yolov8m-pose.pt : medium  추천      COCO mAP 65.0   ← 기본
#   yolov8l-pose.pt : large             COCO mAP 67.6
#   yolov8x-pose.pt : xlarge  가장 정확  COCO mAP 71.6
DEFAULT_YOLO_MODEL = "yolov8m-pose.pt"


def _save_keypoints_csv(keypoints_2d, csv_path):
    """원본 step1과 동일한 형식의 CSV 저장."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    header = ["frame_idx"]
    for name in COCO_KEYPOINTS:
        header.extend([f"{name}_x", f"{name}_y", f"{name}_conf"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for t in range(keypoints_2d.shape[0]):
            row = [t]
            for j in range(17):
                x, y, conf = keypoints_2d[t, j]
                row.extend([f"{x:.2f}", f"{y:.2f}", f"{conf:.4f}"])
            writer.writerow(row)
    print(f"[Step1] CSV saved: {csv_path}")


def _select_largest_person(keypoints_xy, scores, boxes):
    """
    프레임에서 가장 큰 사람(bbox 면적 기준)을 고름.
    역도 영상은 한 명만 나오지만, 심판/관중이 뒤에 있는 경우에 대비.

    Args:
        keypoints_xy: (N, 17, 2) — N명의 keypoint
        scores:      (N, 17)    — N명의 keypoint confidence
        boxes:       (N, 4)     — N명의 bbox [x1, y1, x2, y2]
    Returns:
        (17, 3) — [x, y, conf] for the selected person, or zeros if N==0
    """
    if len(boxes) == 0:
        return np.zeros((17, 3), dtype=np.float32)

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = int(np.argmax(areas))

    kp = np.concatenate([keypoints_xy[idx], scores[idx][:, None]], axis=1)
    return kp.astype(np.float32)


def extract_2d_keypoints(video_path=None, output_path=None,
                         csv_output_path=None, device=None,
                         model_name=DEFAULT_YOLO_MODEL):
    """
    YOLOv8-Pose로 영상의 COCO-17 2D keypoint 추출.

    Args:
        video_path: 입력 영상 (default: config.INPUT_VIDEO)
        output_path: 출력 .npy 경로 (default: config.KEYPOINTS_2D_PATH)
        csv_output_path: 출력 .csv 경로 (default: output_path의 .npy → .csv)
        device: 'cuda' 또는 'cpu' (default: 자동 감지, YOLO가 알아서)
        model_name: YOLOv8-Pose 모델명 (default: yolov8m-pose.pt)
    Returns:
        keypoints_2d: ndarray (T, 17, 3) COCO-17 [x, y, conf]
    """
    from ultralytics import YOLO

    video_path = video_path or INPUT_VIDEO
    output_path = output_path or KEYPOINTS_2D_PATH
    csv_output_path = csv_output_path or output_path.replace(".npy", ".csv")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # 영상 로드
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[Step1] video: {W}x{H}, {fps}fps, {total_meta} frames")

    # YOLOv8-Pose 모델 로드
    print(f"[Step1] loading {model_name} (auto-download on first run)...")
    model = YOLO(model_name)
    if device is not None:
        model.to(device)
        print(f"[Step1] device: {device}")
    else:
        # YOLO는 device 미지정 시 자동 감지(GPU 있으면 GPU, 없으면 CPU)
        print(f"[Step1] device: auto")

    # 프레임별 추론
    keypoints_all = []
    prev_kp = None

    pbar = tqdm(total=total_meta, desc="[Step1] YOLOv8-Pose")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLOv8 추론 (verbose=False로 로그 억제)
        results = model.predict(frame, verbose=False, conf=0.25)
        r = results[0]

        if r.keypoints is not None and len(r.keypoints) > 0:
            kp_xy = r.keypoints.xy.cpu().numpy()        # (N, 17, 2)
            kp_conf = r.keypoints.conf                  # (N, 17) or None
            if kp_conf is None:
                # 일부 모델은 conf 없음 — 모두 1로 채움
                kp_conf = np.ones(kp_xy.shape[:2], dtype=np.float32)
            else:
                kp_conf = kp_conf.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((len(kp_xy), 4))
            kp = _select_largest_person(kp_xy, kp_conf, boxes)
            prev_kp = kp.copy()
        else:
            # 검출 실패 — 직전 프레임 keypoint를 hold(conf만 0으로)
            if prev_kp is not None:
                kp = prev_kp.copy()
                kp[:, 2] = 0.0
            else:
                kp = np.zeros((17, 3), dtype=np.float32)

        keypoints_all.append(kp)
        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    keypoints_2d = np.stack(keypoints_all, axis=0).astype(np.float32)
    print(f"[Step1] done: shape = {keypoints_2d.shape}")

    confs = keypoints_2d[:, :, 2]
    print(f"[Step1] confidence: mean={confs.mean():.4f}, "
          f"min={confs.min():.4f}, max={confs.max():.4f}")

    # 저장 — 원본 step1과 완전히 동일한 포맷
    np.save(output_path, keypoints_2d)
    print(f"[Step1] saved: {output_path}")

    _save_keypoints_csv(keypoints_2d, csv_output_path)

    return keypoints_2d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv8-Pose 기반 2D keypoint 추출 (mmpose 대체)")
    parser.add_argument("--video", type=str, default=None,
                        help="입력 영상 경로 (기본: config.INPUT_VIDEO)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="출력 폴더 (기본: config.OUTPUT_DIR)")
    parser.add_argument("--csv-output-dir", type=str, default=None,
                        help="CSV 출력 폴더 (기본: output-dir과 동일)")
    parser.add_argument("--device", type=str, default=None,
                        help="'cuda' 또는 'cpu' (기본: 자동)")
    parser.add_argument("--model", type=str, default=DEFAULT_YOLO_MODEL,
                        help=f"YOLOv8-Pose 모델 (기본: {DEFAULT_YOLO_MODEL})")
    args = parser.parse_args()

    if args.video:
        video_name = os.path.splitext(os.path.basename(args.video))[0]
        out_dir = args.output_dir or OUTPUT_DIR
        output_path = os.path.join(out_dir, f"keypoints_2d_{video_name}.npy")
        csv_output_path = None
        if args.csv_output_dir:
            csv_output_path = os.path.join(args.csv_output_dir,
                                           f"keypoints_2d_{video_name}.csv")
        extract_2d_keypoints(video_path=args.video, output_path=output_path,
                             csv_output_path=csv_output_path,
                             device=args.device, model_name=args.model)
    else:
        extract_2d_keypoints(device=args.device, model_name=args.model)
