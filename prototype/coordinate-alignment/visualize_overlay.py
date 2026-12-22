"""
visualize_overlay.py — 정합 결과를 영상에 오버레이

skeleton_with_barbell_*.npy (H36M 정규화 3D, V=19)를
transform_*.npz의 (s, R, t)로 픽셀 공간에 역변환해서
원본 영상 위에 그려준다.

표시:
  - 사람 H36M-17 스켈레톤 (파랑)
  - L 손목, R 손목 강조 (노랑/핑크)
  - 바벨 plate L, R (주황/하늘) — 정합 결과 위치
  - 원본 detection bbox (점선) — CSV의 원본 픽셀 위치 비교용

두 위치가 일치하면 정합이 잘 된 것.
"""
import os
import numpy as np
import pandas as pd
import cv2

# ============================================================
# 경로
# ============================================================
WORK_DIR = os.environ.get("BARBELL_WORK_DIR", ".")   # 영상·npy·csv가 있는 작업 폴더
VIDEO_NAME = "clip_KNSF_day6_365"

VIDEO_PATH = os.path.join(WORK_DIR, f"{VIDEO_NAME}.mp4")
SK19_PATH  = os.path.join(WORK_DIR, f"skeleton_with_barbell_{VIDEO_NAME}.npy")
TRANSFORM_PATH = os.path.join(WORK_DIR, f"transform_{VIDEO_NAME}.npz")
DETECT_CSV = os.path.join(WORK_DIR, "detections_selected_1844_KNSF_day6_365.csv")
OUT_VIDEO  = os.path.join(WORK_DIR, "viz_overlay_h36m19.mp4")

MAX_FRAMES = None  # None = 전체, 정수 = 해당 수만큼

# ============================================================
# H36M-17 엣지 + 바벨 엣지
# ============================================================
H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]
PLATE_L, PLATE_R = 17, 18
LWRIST, RWRIST = 13, 16
BARBELL_EDGES = [
    (PLATE_L, LWRIST),
    (PLATE_R, RWRIST),
    (PLATE_L, PLATE_R),
]

# 색 (BGR)
COLOR_BODY    = (255, 200, 100)
COLOR_BAR     = (0, 0, 255)
COLOR_LWRIST  = (0, 255, 255)
COLOR_RWRIST  = (255, 0, 255)
COLOR_PLATE_L = (0, 100, 255)
COLOR_PLATE_R = (255, 255, 0)
COLOR_DETECT  = (200, 200, 200)


def main():
    # 입력 로드
    print(f"[+] loading: {SK19_PATH}")
    sk19 = np.load(SK19_PATH)               # (1, 3, T, 19, 1)
    sk19 = sk19[0, :, :, :, 0]              # (3, T, 19)
    sk19 = sk19.transpose(1, 2, 0)          # (T, 19, 3)
    print(f"    shape: {sk19.shape}")

    print(f"[+] loading: {TRANSFORM_PATH}")
    tf = np.load(TRANSFORM_PATH)
    S = tf['S_smooth']      # (T,)
    R = tf['R_smooth']      # (T, 2, 2)
    T_ = tf['T_smooth']     # (T, 2)
    print(f"    S/R/T shapes: {S.shape}, {R.shape}, {T_.shape}")

    print(f"[+] loading: {DETECT_CSV}")
    df = pd.read_csv(DETECT_CSV)

    # 영상 열기
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[+] video: {W}x{H}, {fps}fps, {total} frames")

    n_frames = min(total, sk19.shape[0])
    if MAX_FRAMES:
        n_frames = min(n_frames, MAX_FRAMES)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (W, H))

    for t in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # ===== 정규화 XY → 픽셀 XY =====
        # 변환: pixel = s * R @ norm_xy + T
        s_t = float(S[t])
        R_t = R[t]
        T_t = T_[t]

        norm_xy = sk19[t, :, :2]                # (19, 2)
        # pixel = s * (R @ norm.T).T + T
        pix = s_t * (R_t @ norm_xy.T).T + T_t   # (19, 2)
        pix = pix.astype(int)

        # ===== detection 원본 bbox (점선 비교용) =====
        ft = df[df.frame_idx == t]
        for _, row in ft.iterrows():
            x1, y1 = int(row['x1']), int(row['y1'])
            x2, y2 = int(row['x2']), int(row['y2'])
            # 점선 효과를 위해 짧은 선분 여러 개
            for x in range(x1, x2, 12):
                cv2.line(frame, (x, y1), (min(x+6, x2), y1),
                         COLOR_DETECT, 1)
                cv2.line(frame, (x, y2), (min(x+6, x2), y2),
                         COLOR_DETECT, 1)
            for y in range(y1, y2, 12):
                cv2.line(frame, (x1, y), (x1, min(y+6, y2)),
                         COLOR_DETECT, 1)
                cv2.line(frame, (x2, y), (x2, min(y+6, y2)),
                         COLOR_DETECT, 1)

        # ===== 사람 본 그리기 =====
        for a, b in H36M_EDGES:
            cv2.line(frame, tuple(pix[a]), tuple(pix[b]),
                     COLOR_BODY, 2)
        for v in range(17):
            cv2.circle(frame, tuple(pix[v]), 4, COLOR_BODY, -1)

        # ===== 손목 강조 =====
        cv2.circle(frame, tuple(pix[LWRIST]), 12, COLOR_LWRIST, 3)
        cv2.circle(frame, tuple(pix[RWRIST]), 12, COLOR_RWRIST, 3)

        # ===== 바벨 봉 =====
        for a, b in BARBELL_EDGES:
            cv2.line(frame, tuple(pix[a]), tuple(pix[b]),
                     COLOR_BAR, 3)

        # ===== plate 큰 원 =====
        cv2.circle(frame, tuple(pix[PLATE_L]), 15, COLOR_PLATE_L, -1)
        cv2.circle(frame, tuple(pix[PLATE_L]), 17, (0, 0, 0), 2)
        cv2.circle(frame, tuple(pix[PLATE_R]), 15, COLOR_PLATE_R, -1)
        cv2.circle(frame, tuple(pix[PLATE_R]), 17, (0, 0, 0), 2)

        # 라벨
        cv2.putText(frame, "L plate (body L)", tuple(pix[PLATE_L] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PLATE_L, 2)
        cv2.putText(frame, "R plate (body R)", tuple(pix[PLATE_R] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PLATE_R, 2)

        # ===== 프레임 인덱스 + 범례 =====
        cv2.putText(frame, f"t = {t}/{n_frames}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        legend = [
            ("H36M body (정합)", COLOR_BODY),
            ("L_wrist",           COLOR_LWRIST),
            ("R_wrist",           COLOR_RWRIST),
            ("L plate (정합)",    COLOR_PLATE_L),
            ("R plate (정합)",    COLOR_PLATE_R),
            ("dashed = detect",   COLOR_DETECT),
        ]
        for i, (lbl, c) in enumerate(legend):
            y_pos = 80 + i*28
            cv2.circle(frame, (35, y_pos-5), 7, c, -1)
            cv2.putText(frame, lbl, (55, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)

        out.write(frame)

        if t % 100 == 0:
            print(f"    frame {t}/{n_frames}")

    cap.release()
    out.release()
    print(f"\n[+] saved: {OUT_VIDEO}")
    print("    영상에서 확인할 것:")
    print("    1) H36M 본(파란선)이 실제 사람과 잘 겹치는가")
    print("    2) plate 큰 원(주황/하늘)이 회색 점선 bbox 안에 들어가는가")
    print("       → 들어가면 정합 성공")


if __name__ == "__main__":
    main()
