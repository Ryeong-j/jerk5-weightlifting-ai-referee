import numpy as np
import cv2
import pandas as pd
import os

# 1. 파일 경로 설정
VIDEO_PATH   = "input/KNSF_day1_001.mp4"
BARBELL_CSV  = "정합.csv"
NPY_3D_PATH  = "input/keypoints_3d_KNSF_day1_001.npy"
OUTPUT_VIDEO = "videos/정합_최종.mp4"

# 2. 데이터 로드 (allow_pickle=True로 에러 방지)
df_barbell = pd.read_csv(BARBELL_CSV)
keypoints_3d = np.load(NPY_3D_PATH, allow_pickle=True)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# [코덱 설정] 윈도우에서 가장 안전한 XVID
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (W, H))

# --- 설정값 및 기준점 초기화 ---
WRIST_IDX = 9           # npy 내 손목 인덱스
# 첫 프레임의 바벨 Y좌표를 지면(Ground) 기준으로 잡음
INITIAL_Y = df_barbell.iloc[0]['plate1_cy'] if not pd.isna(df_barbell.iloc[0]['plate1_cy']) else H * 0.85
OFFSET = 20             # 역기가 최소 20픽셀은 올라가야 LIFTING으로 간주

print("정합성 및 지면 상태 테스트 시작...")

for f_idx in range(min(len(df_barbell), len(keypoints_3d))):
    ret, frame = cap.read()
    if not ret: break

    row = df_barbell.iloc[f_idx]
    skel = keypoints_3d[f_idx]
    
    # 1. 스켈레톤 손목 픽셀 변환 (정합의 핵심)
    # npy 좌표가 0~1 사이 비율이므로 영상 해상도를 곱함
    lw_x, lw_y = int(skel[WRIST_IDX][0] * W), int(skel[WRIST_IDX][1] * H)
    
    # 2. 바벨 좌표 추출
    p1_x, p1_y = row['plate1_cx'], row['plate1_cy']

    # --- 시각화 및 상태 판정 ---
    # 지면 기준선 표시 (첫 프레임 위치)
    cv2.line(frame, (0, int(INITIAL_Y)), (W, int(INITIAL_Y)), (100, 100, 100), 1)

    if not pd.isna(p1_x):
        p1_x, p1_y = int(p1_x), int(p1_y)
        
        # [역기 기준 수정] 고정 Threshold가 아니라 초기 위치보다 올라갔는지(Y값이 작아졌는지) 확인
        is_lifting = p1_y < (INITIAL_Y - OFFSET)
        barbell_status = "LIFTING" if is_lifting else "GROUNDED"
        status_color = (0, 255, 0) if is_lifting else (0, 0, 255)

        # [정합 거리 계산] 두 좌표계가 얼마나 잘 붙어있는지 확인
        dist = np.linalg.norm(np.array([lw_x, lw_y]) - np.array([p1_x, p1_y]))

        # 화면 출력
        cv2.circle(frame, (p1_x, p1_y), 20, status_color, 3) # 바벨 (상태에 따라 색 변경)
        cv2.circle(frame, (lw_x, lw_y), 7, (255, 0, 0), -1) # 손목 (파란 점)
        cv2.line(frame, (lw_x, lw_y), (p1_x, p1_y), (255, 255, 255), 1) # 연결선

        # 텍스트 정보
        cv2.putText(frame, f"STATUS: {barbell_status}", (50, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
        cv2.putText(frame, f"DIST: {int(dist)}px", (50, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    out.write(frame)

cap.release()
out.release()
print(f"✅ 테스트 완료! 결과 확인: {OUTPUT_VIDEO}")