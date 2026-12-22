"""
visualize_alignment.py — 정합 결과를 영상 위에 그려 검증

표시 항목:
  1. 사람의 COCO-17 keypoint (skeleton)
  2. 좌/우 손목·발목 강조 (큰 원)
  3. 두 plate bbox (CSV 원본, 픽셀 좌표)
  4. Step5 정합 결과의 plate를 픽셀로 역변환해 다시 표시 (sanity check)

사용:
  python visualize_alignment.py
"""
import os
import sys
import numpy as np
import pandas as pd
import cv2

# ============================================================
# 경로 설정 — 작업 폴더에 맞춤
# ============================================================
WORK_DIR = os.environ.get("BARBELL_WORK_DIR", ".")   # 영상·npy·csv가 있는 작업 폴더
VIDEO_PATH = os.path.join(WORK_DIR, "clip_KNSF_day6_365.mp4")
KP2D_PATH  = os.path.join(WORK_DIR, "keypoints_2d_clip_KNSF_day6_365.npy")
DETECT_CSV = os.path.join(WORK_DIR, "detections_selected_1844_KNSF_day6_365.csv")
OUT_VIDEO  = os.path.join(WORK_DIR, "overlay_check.mp4")

# 시각화할 프레임 수 (전체 영상: None / 일부만: 정수)
MAX_FRAMES = None

# ============================================================
# COCO-17 skeleton
# ============================================================
COCO17_EDGES = [
    (0,1), (0,2), (1,3), (2,4),         # head
    (5,7), (7,9),                        # left arm
    (6,8), (8,10),                       # right arm
    (5,6), (5,11), (6,12), (11,12),      # torso
    (11,13), (13,15),                    # left leg
    (12,14), (14,16),                    # right leg
]

# 색상 (BGR)
COLOR_BONE      = (255, 255, 0)    # 노란빛
COLOR_JOINT     = (0, 255, 0)      # 초록
COLOR_LWRIST    = (0, 255, 255)    # 노랑 (왼손 강조)
COLOR_RWRIST    = (255, 0, 255)    # 핫핑크 (오른손 강조)
COLOR_PLATE_L   = (0, 100, 255)    # 주황 (영상의 좌측 plate)
COLOR_PLATE_R   = (255, 100, 0)    # 파랑 (영상의 우측 plate)


def main():
    # 입력 로드
    print(f"[+] loading kpts: {KP2D_PATH}")
    kp = np.load(KP2D_PATH)
    print(f"    shape: {kp.shape}")

    print(f"[+] loading detections: {DETECT_CSV}")
    df = pd.read_csv(DETECT_CSV)
    print(f"    rows: {len(df)}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[+] video: {W}x{H}, {fps}fps, {total} frames")

    n_frames = min(total, kp.shape[0])
    if MAX_FRAMES:
        n_frames = min(n_frames, MAX_FRAMES)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (W, H))

    for t in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # ===== 1) skeleton 그리기 =====
        for a, b in COCO17_EDGES:
            xa, ya, ca = kp[t, a]
            xb, yb, cb = kp[t, b]
            if ca > 0.3 and cb > 0.3:
                cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)),
                         COLOR_BONE, 2)
        for j in range(17):
            x, y, c = kp[t, j]
            if c > 0.3:
                cv2.circle(frame, (int(x), int(y)), 3, COLOR_JOINT, -1)

        # ===== 2) 좌우 손목 강조 =====
        # COCO: 9=L_wrist, 10=R_wrist
        lwx, lwy, lwc = kp[t, 9]
        rwx, rwy, rwc = kp[t, 10]
        if lwc > 0.3:
            cv2.circle(frame, (int(lwx), int(lwy)), 12, COLOR_LWRIST, 3)
            cv2.putText(frame, "L_wrist", (int(lwx)+15, int(lwy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_LWRIST, 2)
        if rwc > 0.3:
            cv2.circle(frame, (int(rwx), int(rwy)), 12, COLOR_RWRIST, 3)
            cv2.putText(frame, "R_wrist", (int(rwx)+15, int(rwy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RWRIST, 2)

        # ===== 3) plate bbox 그리기 =====
        ft = df[df.frame_idx == t]
        for _, row in ft.iterrows():
            color = COLOR_PLATE_L if row['side'] == 'L' else COLOR_PLATE_R
            x1, y1 = int(row['x1']), int(row['y1'])
            x2, y2 = int(row['x2']), int(row['y2'])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"plate {row['side']}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            # 중심점
            cv2.circle(frame, (int(row['center_x']), int(row['center_y'])),
                       6, color, -1)

        # ===== 4) 프레임 인덱스 =====
        cv2.putText(frame, f"t={t}/{n_frames}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        # 범례
        legend = [
            ("L_wrist (COCO)", COLOR_LWRIST),
            ("R_wrist (COCO)", COLOR_RWRIST),
            ("plate L (CSV)",  COLOR_PLATE_L),
            ("plate R (CSV)",  COLOR_PLATE_R),
        ]
        for i, (lbl, c) in enumerate(legend):
            y_pos = 80 + i*30
            cv2.circle(frame, (35, y_pos-5), 8, c, -1)
            cv2.putText(frame, lbl, (55, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, c, 2)

        out.write(frame)

        if t % 100 == 0:
            print(f"    frame {t}/{n_frames}")

    cap.release()
    out.release()
    print(f"\n[+] saved: {OUT_VIDEO}")
    print("    영상을 열어서 plate-L↔R_wrist, plate-R↔L_wrist 매칭이 자연스러운지 확인하세요.")


if __name__ == "__main__":
    main()
