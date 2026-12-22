# barbell_plate_detector.py
# 필요 설치: pip install ultralytics opencv-python pandas

import cv2
import pandas as pd
from ultralytics import YOLOWorld
from pathlib import Path

# ── 경로 설정 ─────────────────────────────────────────────
VIDEO_PATH   = "input/KNSF_day1_001.mp4"
OUTPUT_VIDEO = "videos/시도1.mp4"
CSV_PATH     = "coordinates/시도1.csv"

# ── 모델 설정 ──────────────────────────────────────────────
# 성능과 정확도의 균형을 위해 yolov8s-world.pt 사용
model = YOLOWorld("yolov8s-world.pt") 

# 제로샷 프롬프트 설정 (여러 키워드를 넣어 인식률을 높임)
model.set_classes(["barbell bar", "weight plate", "gym barbell"])

CONF_THRESH = 0.05

# ── 영상 열기 ──────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"오류: 영상을 열 수 없습니다. 경로를 확인하세요: {VIDEO_PATH}")
    exit()

fps    = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
Path(OUTPUT_VIDEO).parent.mkdir(parents=True, exist_ok=True)
out    = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

Path(CSV_PATH).parent.mkdir(parents=True, exist_ok=True)

records = []

# ── 프레임 처리 ────────────────────────────────────────────
print(f"분석 시작: {total} 프레임")

for frame_idx in range(total):
    ret, frame = cap.read()
    if not ret:
        break

    # 추론 실행
    results = model.predict(frame, conf=CONF_THRESH, verbose=False)[0]
    boxes   = results.boxes

    detections = []
    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            conf = boxes.conf[i].item()
            cls_id = int(boxes.cls[i].item())
            label = results.names[cls_id]
            
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            detections.append({
                "cx": cx, "cy": cy, "conf": conf, 
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "label": label
            })

    # x좌표 기준으로 정렬하여 왼쪽(plate1), 오른쪽(plate2) 고정
    detections = sorted(detections, key=lambda x: x['cx'])[:2]

    # CSV 레코드 구성
    row = {"frame": frame_idx}
    for j in range(2):
        if j < len(detections):
            d = detections[j]
            row[f"plate{j+1}_cx"] = round(d['cx'], 2)
            row[f"plate{j+1}_cy"] = round(d['cy'], 2)
            row[f"plate{j+1}_conf"] = round(d['conf'], 3)
            
            # 시각화
            x1, y1, x2, y2 = d['bbox']
            color = (0, 255, 0) if j == 0 else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (int(d['cx']), int(d['cy'])), 5, color, -1)
            cv2.putText(frame, f"P{j+1}: {d['conf']:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            row[f"plate{j+1}_cx"] = None
            row[f"plate{j+1}_cy"] = None
            row[f"plate{j+1}_conf"] = None

    records.append(row)
    
    cv2.putText(frame, f"Processing: {frame_idx}/{total}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    out.write(frame)

    # 이 부분이 수정되었습니다: .1;f -> .1f
    if frame_idx % 100 == 0:
        print(f"진행율: {frame_idx}/{total} ({frame_idx/total*100:.1f}%)")

cap.release()
out.release()

# ── CSV 저장 ───────────────────────────────────────────────
df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

print(f"\n작업 완료!")
print(f"결과 영상: {OUTPUT_VIDEO}")
print(f"좌표 데이터: {CSV_PATH}")