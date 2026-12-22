"""
step5_align_barbell.py — 바벨 디텍션을 H36M 스켈레톤 좌표계로 정합

입력:
  - keypoints_2d_*.npy: COCO-17 픽셀 키포인트 (T, 17, 3) — step1 출력
  - skeleton_stgcn_*.npy: H36M 3D 정규화 스켈레톤 (1, 3, T, 17, 1) — step4 출력
  - detections_*.csv: 바벨 plate 디텍션 (frame_idx, side, center_x, center_y, ...)

출력:
  - barbell_in_skeleton_*.npy: 두 plate의 정합 결과 (T, 2, 3) = (T, [L/R], [X/Y/Z])
  - barbell_in_skeleton_*_valid.npy: (T, 2) — 각 plate의 valid 마스크
  - skeleton_with_barbell_*.npy: 통합 텐서 (1, 3, T, 19, 1) — V=17 + L plate + R plate
  - adjacency_19_*.npy: ST-GCN 인접행렬 (19, 19)
  - transform_*.npz: 변환 파라미터 (디버깅/재현용)
  - alignment_diagnostics_*.json: 정합 품질 지표
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    OUTPUT_DIR,
    H36M_SKELETON,
)
from step2_lift_to_3d import coco_to_h36m


# ============================================================
# H36M 인덱스
# ============================================================

H36M_PELVIS = 0
H36M_LWRIST = 13
H36M_RWRIST = 16
H36M_LHIP   = 4
H36M_RHIP   = 1


# ============================================================
# Procrustes (Umeyama 1991)
# ============================================================

def umeyama_2d(src, dst, weights=None):
    """
    가중 닮음변환 추정.
    minimize Σ w_i || s·R·src_i + t - dst_i ||²

    Args:
        src: (N, 2) — 정규화 스켈레톤 XY
        dst: (N, 2) — 픽셀 XY
        weights: (N,) — 키포인트 신뢰도
    Returns:
        s: scalar, R: (2, 2), t: (2,)
    """
    if weights is None:
        weights = np.ones(len(src))
    w = weights / max(weights.sum(), 1e-12)

    src_mean = (w[:, None] * src).sum(axis=0)
    dst_mean = (w[:, None] * dst).sum(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    H = (w[:, None] * src_c).T @ dst_c
    U, S, Vt = np.linalg.svd(H)

    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T

    var_src = (w * (src_c ** 2).sum(axis=1)).sum()
    s = (S * np.diag(D)).sum() / max(var_src, 1e-12)
    t = dst_mean - s * R @ src_mean
    return s, R, t


# ============================================================
# 변환 추정 단계
# ============================================================

def estimate_transforms(skeleton_h36m, pixel_kpts_h36m,
                        conf_threshold=0.3, min_valid_kpts=6,
                        smoothing_window=31, smoothing_order=3):
    """
    매 프레임 Procrustes로 (s_t, R_t, t_t) 추정 + 시간축 평활화.

    Args:
        skeleton_h36m: (T, 17, 3) — 정규화 스켈레톤 (XY만 사용)
        pixel_kpts_h36m: (T, 17, 3) — 픽셀 키포인트 (XY + confidence)
        conf_threshold: 신뢰도 임계값
        min_valid_kpts: 변환 추정 최소 키포인트 수
    Returns:
        transforms_smooth: dict
        transforms_global: dict (시퀀스 평균 변환)
    """
    T = skeleton_h36m.shape[0]

    S_t = np.zeros(T, dtype=np.float32)
    R_t = np.zeros((T, 2, 2), dtype=np.float32)
    T_t = np.zeros((T, 2), dtype=np.float32)
    ok_mask = np.zeros(T, dtype=bool)

    print(f"[Step5] Procrustes per-frame estimation (T={T})...")
    for f in tqdm(range(T), desc="[Step5] Procrustes"):
        src = skeleton_h36m[f, :, :2].astype(np.float64)        # XY
        dst = pixel_kpts_h36m[f, :, :2].astype(np.float64)
        conf = pixel_kpts_h36m[f, :, 2]

        valid = conf > conf_threshold
        if valid.sum() < min_valid_kpts:
            continue

        weights = np.where(valid, conf, 0.01)

        try:
            s, R, t = umeyama_2d(src, dst, weights)
            if s > 0 and np.isfinite(s) and np.isfinite(R).all() and np.isfinite(t).all():
                S_t[f], R_t[f], T_t[f] = s, R, t
                ok_mask[f] = True
        except np.linalg.LinAlgError:
            continue

    success_rate = ok_mask.mean()
    print(f"[Step5] Procrustes success: {ok_mask.sum()}/{T} ({success_rate*100:.1f}%)")

    # 실패 프레임 보간
    valid_idx = np.where(ok_mask)[0]
    if len(valid_idx) < 2:
        raise RuntimeError("[Step5] Procrustes 실패 프레임이 너무 많습니다.")

    all_idx = np.arange(T)
    S_t = np.interp(all_idx, valid_idx, S_t[valid_idx])
    Tx = np.interp(all_idx, valid_idx, T_t[valid_idx, 0])
    Ty = np.interp(all_idx, valid_idx, T_t[valid_idx, 1])
    angles = np.arctan2(R_t[:, 1, 0], R_t[:, 0, 0])
    angles = np.interp(all_idx, valid_idx, angles[valid_idx])

    # 시간축 평활화
    win = min(smoothing_window, T // 2 * 2 + 1)
    if win < smoothing_order + 2:
        win = smoothing_order + 3
        if win % 2 == 0:
            win += 1
    win = min(win, T if T % 2 == 1 else T - 1)

    if T >= win:
        S_smooth = savgol_filter(S_t, win, smoothing_order)
        Tx_smooth = savgol_filter(Tx, win, smoothing_order)
        Ty_smooth = savgol_filter(Ty, win, smoothing_order)
        ang_smooth = savgol_filter(angles, win, smoothing_order)
    else:
        S_smooth = S_t
        Tx_smooth = Tx
        Ty_smooth = Ty
        ang_smooth = angles

    R_smooth = np.zeros((T, 2, 2), dtype=np.float32)
    R_smooth[:, 0, 0] = np.cos(ang_smooth)
    R_smooth[:, 0, 1] = -np.sin(ang_smooth)
    R_smooth[:, 1, 0] = np.sin(ang_smooth)
    R_smooth[:, 1, 1] = np.cos(ang_smooth)
    T_smooth = np.column_stack([Tx_smooth, Ty_smooth]).astype(np.float32)

    # 시퀀스 평균 변환 (방법 B)
    S_global = float(np.median(S_t[valid_idx]))
    Tx_global = float(np.median(T_t[valid_idx, 0]))
    Ty_global = float(np.median(T_t[valid_idx, 1]))
    ang_global = float(np.median(np.arctan2(R_t[valid_idx, 1, 0], R_t[valid_idx, 0, 0])))
    R_global = np.array(
        [[np.cos(ang_global), -np.sin(ang_global)],
         [np.sin(ang_global),  np.cos(ang_global)]], dtype=np.float32
    )
    T_global = np.array([Tx_global, Ty_global], dtype=np.float32)

    transforms_smooth = {
        "S": S_smooth.astype(np.float32),
        "R": R_smooth,
        "T": T_smooth,
        "ok_mask": ok_mask,
    }
    transforms_global = {
        "S": np.float32(S_global),
        "R": R_global,
        "T": T_global,
    }
    return transforms_smooth, transforms_global


# ============================================================
# 바벨 변환 (plate 두 점 따로)
# ============================================================

def pix_to_sk_xy(pix_xy, s, R, t):
    """픽셀 (cx, cy) → 정규화 (X, Y)"""
    return np.linalg.inv(R) @ ((pix_xy - t) / s)


def lift_barbell(detections_csv, transforms, skeleton_h36m, T, mode="A"):
    """
    바벨 plate L, R 두 점을 H36M 좌표계로 변환.

    좌우 매핑 (사람 신체 기준으로 통일):
      barbell index 0 = 사람의 L_wrist 옆 plate
        = CSV의 side='R' (카메라가 사람을 마주보고 있어 영상 우측 = 사람의 왼쪽)
      barbell index 1 = 사람의 R_wrist 옆 plate
        = CSV의 side='L' (영상 좌측 = 사람의 오른쪽)

    Args:
        detections_csv: pandas DataFrame
        transforms: 'A' 모드 = transforms_smooth, 'B' 모드 = transforms_global
        skeleton_h36m: (T, 17, 3) — Z 보강용
        T: 시퀀스 길이
        mode: 'A' (per-frame) or 'B' (global)
    Returns:
        barbell: (T, 2, 3) — [신체-L/신체-R, X/Y/Z]
        valid:   (T, 2)    — 각 plate 유효 여부
    """
    df_p = detections_csv.pivot_table(
        index="frame_idx", columns="side", values=["center_x", "center_y"]
    )

    def get_xy(f, side):
        try:
            cx = df_p[("center_x", side)].get(f, np.nan)
            cy = df_p[("center_y", side)].get(f, np.nan)
            if np.isnan(cx) or np.isnan(cy):
                return None
            return np.array([cx, cy], dtype=np.float32)
        except KeyError:
            return None

    barbell = np.zeros((T, 2, 3), dtype=np.float32)   # [신체-L/신체-R, XYZ]
    valid = np.zeros((T, 2), dtype=np.int8)

    # Z 보강 — 각 plate에 같은쪽 손목의 z 사용
    lwrist_z = skeleton_h36m[:T, H36M_LWRIST, 2]
    rwrist_z = skeleton_h36m[:T, H36M_RWRIST, 2]
    wrist_z_per_plate = {0: lwrist_z, 1: rwrist_z}   # 0=신체-L, 1=신체-R

    # plate_idx → CSV side 매핑 (좌우 스왑)
    # 카메라가 사람 정면을 비추기 때문에 영상의 좌우가 사람의 좌우와 반대.
    csv_side_for_idx = ["R", "L"]   # idx 0(신체-L) ← CSV 'R',  idx 1(신체-R) ← CSV 'L'

    last_known = {0: None, 1: None}

    for f in range(T):
        if mode == "A":
            s, R, t = transforms["S"][f], transforms["R"][f], transforms["T"][f]
        else:
            s, R, t = transforms["S"], transforms["R"], transforms["T"]

        for plate_idx in range(2):
            csv_side = csv_side_for_idx[plate_idx]
            pix = get_xy(f, csv_side)
            if pix is None:
                if last_known[plate_idx] is not None:
                    barbell[f, plate_idx] = last_known[plate_idx]
                valid[f, plate_idx] = 0
                continue

            xy = pix_to_sk_xy(pix.astype(np.float64), float(s), R, t).astype(np.float32)
            barbell[f, plate_idx, 0] = xy[0]
            barbell[f, plate_idx, 1] = xy[1]
            barbell[f, plate_idx, 2] = wrist_z_per_plate[plate_idx][f]
            valid[f, plate_idx] = 1
            last_known[plate_idx] = barbell[f, plate_idx].copy()

    return barbell, valid


# ============================================================
# 인접행렬 (V=19)
# ============================================================

H36M_EDGES_BASE = list(H36M_SKELETON)   # config에서 가져온 H36M 표준 엣지

# plate 노드 인덱스 (사람 신체 기준)
PLATE_L_IDX = 17   # L plate = 사람의 L_wrist 옆 plate (영상에서는 우측)
PLATE_R_IDX = 18   # R plate = 사람의 R_wrist 옆 plate (영상에서는 좌측)

BARBELL_EDGES = [
    (PLATE_L_IDX, H36M_LWRIST),    # L plate ↔ Lwrist
    (PLATE_R_IDX, H36M_RWRIST),    # R plate ↔ Rwrist
    (PLATE_L_IDX, PLATE_R_IDX),    # L plate ↔ R plate (바벨 봉)
]


def build_adjacency_19(self_loops=True):
    """H36M-17 + 두 plate 노드 인접행렬 (19, 19)."""
    A = np.zeros((19, 19), dtype=np.float32)
    for (i, j) in H36M_EDGES_BASE:
        A[i, j] = 1
        A[j, i] = 1
    for (i, j) in BARBELL_EDGES:
        A[i, j] = 1
        A[j, i] = 1
    if self_loops:
        np.fill_diagonal(A, 1.0)
    return A


# ============================================================
# 통합 텐서
# ============================================================

def build_skeleton_with_barbell(skeleton_stgcn, barbell, valid):
    """
    skeleton_stgcn: (1, 3, T, 17, 1) — H36M 정규화 스켈레톤
    barbell:        (T, 2, 3)        — [신체-L plate / 신체-R plate, XYZ]
    valid:          (T, 2)
    Returns:
        sk_19:      (1, 3, T, 19, 1)
                    V=17: 사람 H36M-17
                    V=17 (인덱스 17): L plate (사람 L_wrist 옆)
                    V=18: R plate (사람 R_wrist 옆)
    """
    N, C, T, V, M = skeleton_stgcn.shape
    assert V == 17 and C == 3, f"unexpected skeleton shape {skeleton_stgcn.shape}"

    sk_19 = np.zeros((N, C, T, 19, M), dtype=np.float32)
    sk_19[:, :, :, :17, :] = skeleton_stgcn
    # plate L (V=17) — 사람 L_wrist 옆
    sk_19[0, 0, :, 17, 0] = barbell[:, 0, 0]   # X
    sk_19[0, 1, :, 17, 0] = barbell[:, 0, 1]   # Y
    sk_19[0, 2, :, 17, 0] = barbell[:, 0, 2]   # Z
    # plate R (V=18) — 사람 R_wrist 옆
    sk_19[0, 0, :, 18, 0] = barbell[:, 1, 0]
    sk_19[0, 1, :, 18, 0] = barbell[:, 1, 1]
    sk_19[0, 2, :, 18, 0] = barbell[:, 1, 2]

    return sk_19


# ============================================================
# 진단
# ============================================================

def compute_diagnostics(skeleton_h36m, barbell, valid, transforms_smooth, transforms_global):
    """정합 품질 지표 산출."""
    T = skeleton_h36m.shape[0]

    hip_w = np.linalg.norm(
        skeleton_h36m[:, H36M_LHIP, :2] - skeleton_h36m[:, H36M_RHIP, :2], axis=1
    ).mean()

    # 각 plate ↔ 동측 손목 거리
    Lwr = skeleton_h36m[:, H36M_LWRIST, :2]
    Rwr = skeleton_h36m[:, H36M_RWRIST, :2]
    plate_L = barbell[:, 0, :2]
    plate_R = barbell[:, 1, :2]

    valid_L = valid[:, 0] > 0
    valid_R = valid[:, 1] > 0

    if valid_L.any():
        d_L = np.linalg.norm(plate_L[valid_L] - Lwr[valid_L], axis=1) / hip_w
    else:
        d_L = np.array([np.nan])
    if valid_R.any():
        d_R = np.linalg.norm(plate_R[valid_R] - Rwr[valid_R], axis=1) / hip_w
    else:
        d_R = np.array([np.nan])

    # plate 사이 거리 (시간상 일정해야 함 — 바벨 강체)
    both_valid = valid_L & valid_R
    if both_valid.any():
        plate_dist = np.linalg.norm(plate_L[both_valid] - plate_R[both_valid], axis=1) / hip_w
        plate_dist_cv = float(plate_dist.std() / plate_dist.mean()) if plate_dist.mean() > 0 else float('nan')
    else:
        plate_dist = np.array([np.nan])
        plate_dist_cv = float('nan')

    diag = {
        "sequence_length": int(T),
        "hip_width_skel": float(hip_w),
        "procrustes_success_rate": float(transforms_smooth["ok_mask"].mean()),
        "plate_L_detection_rate": float(valid_L.mean()),
        "plate_R_detection_rate": float(valid_R.mean()),
        "plate_L_to_Lwrist_dist_mean_hipw": float(np.nanmean(d_L)),
        "plate_L_to_Lwrist_dist_p95_hipw":  float(np.nanpercentile(d_L, 95)),
        "plate_R_to_Rwrist_dist_mean_hipw": float(np.nanmean(d_R)),
        "plate_R_to_Rwrist_dist_p95_hipw":  float(np.nanpercentile(d_R, 95)),
        "plate_distance_cv":   plate_dist_cv,
        "plate_distance_mean": float(np.nanmean(plate_dist)),
        "global_scale":        float(transforms_global["S"]),
        "global_translation":  transforms_global["T"].tolist(),
    }
    return diag


# ============================================================
# 메인 진입점
# ============================================================

def _normalize_detection_columns(df):
    """
    바벨 디텍션 CSV의 컬럼명을 표준화한다.

    지원하는 입력 컬럼:
      - center_x / center_y           (기존 detector 형식)
      - x / y                         (CoTracker 등 트래커 형식)
      - cx / cy                       (다른 약식 형식)
      - x1 / y1 / x2 / y2 만 있을 때  (bbox만 → 중심 계산)

    필수 컬럼: frame_idx, side
    출력: center_x, center_y 가 있는 DataFrame

    visible 컬럼이 있으면 visible == 0 인 행은 NaN 처리 (검출 실패 취급).
    """
    # 필수 컬럼 확인
    required = {"frame_idx", "side"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"detection CSV에 필수 컬럼 누락: {missing}. "
                         f"현재 컬럼: {df.columns.tolist()}")

    # 중심 좌표 컬럼 매핑
    if "center_x" in df.columns and "center_y" in df.columns:
        pass   # 표준 형식, 변환 불필요
    elif "x" in df.columns and "y" in df.columns:
        df = df.rename(columns={"x": "center_x", "y": "center_y"})
        print("[Step5] detection 컬럼명 자동 변환: x/y → center_x/center_y")
    elif "cx" in df.columns and "cy" in df.columns:
        df = df.rename(columns={"cx": "center_x", "cy": "center_y"})
        print("[Step5] detection 컬럼명 자동 변환: cx/cy → center_x/center_y")
    elif all(c in df.columns for c in ("x1", "y1", "x2", "y2")):
        df = df.copy()
        df["center_x"] = (df["x1"] + df["x2"]) / 2.0
        df["center_y"] = (df["y1"] + df["y2"]) / 2.0
        print("[Step5] detection 컬럼 자동 계산: bbox(x1,y1,x2,y2) → center_x/center_y")
    else:
        raise ValueError(
            "detection CSV에서 중심 좌표를 찾을 수 없습니다. "
            "다음 중 하나가 필요: (center_x, center_y) | (x, y) | (cx, cy) | (x1,y1,x2,y2). "
            f"현재 컬럼: {df.columns.tolist()}"
        )

    # visible 마스크 처리 (있을 때만)
    if "visible" in df.columns:
        n_invisible = int((df["visible"] == 0).sum())
        if n_invisible > 0:
            df = df.copy()
            df.loc[df["visible"] == 0, ["center_x", "center_y"]] = np.nan
            print(f"[Step5] visible=0 인 {n_invisible}개 행을 NaN 처리")

    return df


def align_barbell(
    keypoints_2d_path,
    skeleton_stgcn_path,
    detections_csv_path,
    output_dir=None,
    video_name=None,
    method="A",
):
    """
    Args:
        keypoints_2d_path: step1 출력 (T, 17, 3) COCO-17 픽셀
        skeleton_stgcn_path: step4 출력 (1, 3, T, 17, 1) H36M
        detections_csv_path: 바벨 디텍션 CSV
        output_dir: 출력 폴더
        video_name: 파일명 prefix
        method: 'A' (매프레임) 또는 'B' (시퀀스 평균)
    Returns:
        dict (output paths)
    """
    output_dir = output_dir or OUTPUT_DIR
    video_name = video_name or "seq"
    os.makedirs(output_dir, exist_ok=True)

    # 출력 경로 — 두 파일만
    sk_19_path = os.path.join(output_dir, f"skeleton_with_barbell_{video_name}.npy")
    diag_path  = os.path.join(output_dir, f"alignment_diagnostics_{video_name}.json")

    # 입력 로드
    print(f"[Step5] loading 2D pixel keypoints: {keypoints_2d_path}")
    pixel_kpts_coco = np.load(keypoints_2d_path)
    print(f"[Step5] pixel kpts shape: {pixel_kpts_coco.shape}")

    print(f"[Step5] loading skeleton: {skeleton_stgcn_path}")
    skeleton_stgcn = np.load(skeleton_stgcn_path)
    print(f"[Step5] skeleton shape: {skeleton_stgcn.shape}")

    print(f"[Step5] loading detections: {detections_csv_path}")
    df = pd.read_csv(detections_csv_path)
    df = _normalize_detection_columns(df)
    print(f"[Step5] detections rows: {len(df)}")

    # 시퀀스 길이 정합
    T = min(pixel_kpts_coco.shape[0], skeleton_stgcn.shape[2])
    pixel_kpts_coco = pixel_kpts_coco[:T]
    # (1, 3, T, 17, 1) → 첫 사람(N=0), 첫 인스턴스(M=0) 잘라내서 (3, T, 17) → (T, 17, 3)
    skeleton_h36m = skeleton_stgcn[0, :, :, :, 0].transpose(1, 2, 0)[:T]   # (T, 17, 3)

    # COCO → H36M (V7과 동일 매핑)
    print("[Step5] COCO → H36M mapping for pixel keypoints...")
    pixel_kpts_h36m = coco_to_h36m(pixel_kpts_coco)            # (T, 17, 3)

    # Procrustes 변환 추정
    transforms_smooth, transforms_global = estimate_transforms(
        skeleton_h36m, pixel_kpts_h36m
    )

    # 바벨 변환
    transforms_used = transforms_smooth if method == "A" else transforms_global
    print(f"[Step5] lifting barbell (method {method})...")
    barbell, valid = lift_barbell(df, transforms_used, skeleton_h36m, T, mode=method)

    # 통합 텐서
    sk_19 = build_skeleton_with_barbell(skeleton_stgcn[:, :, :T], barbell, valid)

    # 인접행렬 (저장은 안 함 — 영상마다 동일하므로 학습 코드에서 생성)
    A_19 = build_adjacency_19()

    # 진단
    diag = compute_diagnostics(skeleton_h36m, barbell, valid,
                                transforms_smooth, transforms_global)
    diag["method"] = method

    # 시각화에서 픽셀 역변환에 쓸 변환 파라미터를 진단 JSON 안에 포함
    diag["transform_smooth"] = {
        "S": transforms_smooth["S"].tolist(),
        "R": transforms_smooth["R"].tolist(),
        "T": transforms_smooth["T"].tolist(),
        "ok_mask": transforms_smooth["ok_mask"].tolist(),
    }
    diag["transform_global"] = {
        "S": float(transforms_global["S"]),
        "R": transforms_global["R"].tolist(),
        "T": transforms_global["T"].tolist(),
    }
    diag["adjacency_19"] = A_19.tolist()  # 학습/시각화에서 쓸 수 있도록

    # 저장 — 두 파일만
    np.save(sk_19_path, sk_19)
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)

    print(f"\n[Step5] === 결과 ===")
    print(f"[Step5] skeleton + barbell:  {sk_19_path}  shape={sk_19.shape}")
    print(f"[Step5] diagnostics + transform: {diag_path}")
    print(f"\n[Step5] === diagnostics 요약 ===")
    diag_summary = {k: v for k, v in diag.items()
                    if k not in ("transform_smooth", "transform_global", "adjacency_19")}
    print(json.dumps(diag_summary, indent=2, ensure_ascii=False))

    return {
        "sk_19_path": sk_19_path,
        "diag_path": diag_path,
    }


# ============================================================
# 직접 실행
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--keypoints-2d", type=str, required=True,
                        help="step1 출력 .npy (T, 17, 3)")
    parser.add_argument("--skeleton-stgcn", type=str, required=True,
                        help="step4 출력 .npy (1, 3, T, 17, 1)")
    parser.add_argument("--detections-csv", type=str, required=True,
                        help="바벨 디텍션 CSV")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--video-name", type=str, default=None,
                        help="출력 파일명 prefix")
    parser.add_argument("--method", choices=["A", "B"], default="A")
    args = parser.parse_args()

    align_barbell(
        keypoints_2d_path=args.keypoints_2d,
        skeleton_stgcn_path=args.skeleton_stgcn,
        detections_csv_path=args.detections_csv,
        output_dir=args.output_dir,
        video_name=args.video_name,
        method=args.method,
    )