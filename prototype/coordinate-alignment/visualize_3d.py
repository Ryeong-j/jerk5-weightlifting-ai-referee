"""
visualize_3d.py — H36M-19 (사람 + 바벨) 정합 결과 3D 시각화

skeleton_with_barbell_*.npy를 읽어서:
  1) 단일 프레임 3D 산점도 + 스켈레톤 (matplotlib 인터랙티브 — 마우스로 회전)
  2) 시퀀스 3D 애니메이션 (회전 가능한 GIF/mp4 또는 실시간 재생)

사용:
  python visualize_3d.py                    # 단일 프레임 (기본 t=300)
  python visualize_3d.py --frame 100        # 특정 프레임
  python visualize_3d.py --animate          # 애니메이션 (실시간 재생)
  python visualize_3d.py --animate --save   # 애니메이션 mp4 저장
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# ============================================================
# 경로 설정
# ============================================================
WORK_DIR = os.environ.get("BARBELL_WORK_DIR", ".")   # 영상·npy·csv가 있는 작업 폴더
VIDEO_NAME = "clip_KNSF_day6_365"
SK19_PATH = os.path.join(WORK_DIR, f"skeleton_with_barbell_{VIDEO_NAME}.npy")
OUT_MP4 = os.path.join(WORK_DIR, "viz_3d.mp4")

# ============================================================
# H36M-17 스켈레톤 + 바벨 엣지
# ============================================================
H36M_EDGES = [
    (0, 1), (1, 2), (2, 3),         # right leg
    (0, 4), (4, 5), (5, 6),         # left leg
    (0, 7), (7, 8), (8, 9), (9, 10),# spine + head
    (8, 11), (11, 12), (12, 13),    # left arm
    (8, 14), (14, 15), (15, 16),    # right arm
]
# 바벨 엣지
PLATE_L, PLATE_R = 17, 18
LWRIST, RWRIST = 13, 16
BARBELL_EDGES = [
    (PLATE_L, LWRIST),
    (PLATE_R, RWRIST),
    (PLATE_L, PLATE_R),
]

# 색
COLOR_BODY    = 'tab:blue'
COLOR_BARBELL = 'tab:red'
COLOR_LWRIST  = 'gold'
COLOR_RWRIST  = 'magenta'
COLOR_PLATE_L = 'orange'
COLOR_PLATE_R = 'cyan'


def load_sk19():
    sk = np.load(SK19_PATH)   # (1, 3, T, 19, 1)
    sk = sk[0, :, :, :, 0]    # (3, T, 19) — N, M squeeze
    sk = sk.transpose(1, 2, 0) # (T, 19, 3)
    return sk


def setup_axes(ax, sk):
    """축 범위를 데이터 전체에 맞춰 고정 — 애니메이션 시 흔들림 방지."""
    pad = 0.1
    xs = sk[..., 0]
    ys = sk[..., 1]
    zs = sk[..., 2]
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_zlim(zs.min() - pad, zs.max() + pad)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_box_aspect([1, 1, 1])


def draw_frame(ax, sk, t):
    """프레임 t의 스켈레톤 + 바벨을 ax에 그린다."""
    ax.cla()
    setup_axes(ax, sk)

    pts = sk[t]   # (19, 3)

    # 사람 본
    for a, b in H36M_EDGES:
        xa, ya, za = pts[a]
        xb, yb, zb = pts[b]
        ax.plot([xa, xb], [ya, yb], [za, zb],
                color=COLOR_BODY, linewidth=2)

    # 사람 관절
    ax.scatter(pts[:17, 0], pts[:17, 1], pts[:17, 2],
               color=COLOR_BODY, s=30)

    # 손목 강조
    ax.scatter(*pts[LWRIST], color=COLOR_LWRIST, s=120,
               edgecolors='black', label='L_wrist')
    ax.scatter(*pts[RWRIST], color=COLOR_RWRIST, s=120,
               edgecolors='black', label='R_wrist')

    # 바벨 엣지
    for a, b in BARBELL_EDGES:
        xa, ya, za = pts[a]
        xb, yb, zb = pts[b]
        ax.plot([xa, xb], [ya, yb], [za, zb],
                color=COLOR_BARBELL, linewidth=3)

    # 바벨 plate
    ax.scatter(*pts[PLATE_L], color=COLOR_PLATE_L, s=200,
               marker='o', edgecolors='black', label='L plate')
    ax.scatter(*pts[PLATE_R], color=COLOR_PLATE_R, s=200,
               marker='o', edgecolors='black', label='R plate')

    ax.set_title(f't = {t}', fontsize=14)
    ax.legend(loc='upper left', fontsize=9)
    # 일반적인 ST-GCN 좌표계는 y가 위로 +. matplotlib 기본은 z가 위라
    # 보기 좋게 시점 조정.
    ax.view_init(elev=-70, azim=-90)


def show_static(sk, frame):
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    draw_frame(ax, sk, frame)
    print(f"[+] 단일 프레임 표시: t={frame}")
    print("    마우스 드래그로 회전 가능. 창을 닫으면 종료.")
    plt.tight_layout()
    plt.show()


def show_animate(sk, save=False, fps=30):
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    T = sk.shape[0]

    def update(t):
        draw_frame(ax, sk, t)
        return []

    anim = FuncAnimation(fig, update, frames=range(0, T, 2),
                         interval=1000/fps, blit=False)

    if save:
        print(f"[+] 애니메이션 저장 중: {OUT_MP4}")
        try:
            writer = FFMpegWriter(fps=fps, bitrate=2000)
            anim.save(OUT_MP4, writer=writer)
            print(f"[+] 저장 완료: {OUT_MP4}")
        except Exception as e:
            print(f"[!] mp4 저장 실패 (ffmpeg 필요): {e}")
            print("    GIF로 대신 저장합니다...")
            gif_path = OUT_MP4.replace('.mp4', '.gif')
            anim.save(gif_path, writer='pillow', fps=fps//2)
            print(f"[+] GIF 저장 완료: {gif_path}")
    else:
        print("[+] 실시간 재생. 창을 닫으면 종료.")
        plt.tight_layout()
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, default=300,
                        help="단일 프레임 시각화 시 프레임 번호 (default: 300)")
    parser.add_argument("--animate", action="store_true",
                        help="시퀀스 애니메이션 재생")
    parser.add_argument("--save", action="store_true",
                        help="애니메이션을 mp4/gif로 저장")
    args = parser.parse_args()

    sk = load_sk19()
    print(f"[+] loaded: {SK19_PATH}")
    print(f"    shape: {sk.shape} (T, V=19, C=3)")
    print(f"    X range: [{sk[..., 0].min():.3f}, {sk[..., 0].max():.3f}]")
    print(f"    Y range: [{sk[..., 1].min():.3f}, {sk[..., 1].max():.3f}]")
    print(f"    Z range: [{sk[..., 2].min():.3f}, {sk[..., 2].max():.3f}]")

    if args.animate:
        show_animate(sk, save=args.save)
    else:
        show_static(sk, args.frame)


if __name__ == "__main__":
    main()
