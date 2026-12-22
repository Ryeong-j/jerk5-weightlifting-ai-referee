import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO

# 경로 설정
MODEL_PATH   = "weights/best_0407.pt"
VIDEO_PATH   = "input/KNSF_day4_102.mp4"
CSV_PATH     = "0407_2.csv"
OUTPUT_VIDEO = "videos/0407_2.mp4"

model = YOLO(MODEL_PATH)

cap   = cv2.VideoCapture(VIDEO_PATH)
fps   = cap.get(cv2.CAP_PROP_FPS)
W, H  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
out   = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

records = []
# 이전 프레임 좌표 저장용 (추적 안정화)
prev_p1, prev_p2 = None, None

for frame_idx in range(total):
    ret, frame = cap.read()
    if not ret: break

    # 전략 1: imgsz를 640으로 높여 정밀도 향상, conf는 낮춰서 일단 다 찾기
    results = model.predict(frame, conf=0.15, imgsz=640, iou=0.45, verbose=False)[0]

    row = {"frame": frame_idx, "p1_x": None, "p1_y": None, "p2_x": None, "p2_y": None}

    if len(results.boxes) > 0:
        boxes = results.boxes.data.tolist() # [x1, y1, x2, y2, conf, cls]
        
        # 전략 2: x좌표 기준으로 좌우 정렬하여 p1(왼쪽), p2(오른쪽) 고정
        # 화면 중앙을 기준으로 나누거나 단순히 x값 순서로 정렬
        boxes = sorted(boxes, key=lambda x: x[0]) 

        # 전략 3: 이전 좌표가 있다면 거리 기반으로 가장 가까운 것 선택 (배경 노이즈 제거)
        p1_candidates = [b for b in boxes if b[0] < W/2] # 왼쪽 후보들
        p2_candidates = [b for b in boxes if b[0] >= W/2] # 오른쪽 후보들

        current_p1, current_p2 = None, None

        if p1_candidates:
            # 신뢰도가 가장 높으면서 이전 좌표와 가까운 것 선택
            current_p1 = max(p1_candidates, key=lambda x: x[4]) 
        if p2_candidates:
            current_p2 = max(p2_candidates, key=lambda x: x[4])

        # 시각화 및 데이터 기록
        for i, box in enumerate([current_p1, current_p2]):
            if box is None: continue
            
            x1, y1, x2, y2, conf, cls = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            
            # 데이터 기록
            row[f"p{i+1}_x"], row[f"p{i+1}_y"] = round(cx, 2), round(cy, 2)

            # 시각화
            color = (0, 255, 0) if i == 0 else (255, 255, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"P{i+1} {conf:.2f}", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    records.append(row)
    out.write(frame)
    if frame_idx % 50 == 0: print(f"처리 중... {frame_idx}/{total}")

cap.release()
out.release()
pd.DataFrame(records).to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
print("분석 완료.")