import cv2
import pandas as pd
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH   = "weights/best.pt"
VIDEO_PATH   = "input/KNSF_day1_001.mp4"
CSV_PATH     = "정합.csv"
OUTPUT_VIDEO = "videos/정합.mp4"

model = YOLO(MODEL_PATH)

cap   = cv2.VideoCapture(VIDEO_PATH)
fps   = cap.get(cv2.CAP_PROP_FPS)
W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
out   = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

records = []

for frame_idx in range(total):
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.25, verbose=False)[0]

    row = {"frame": frame_idx,
           "plate1_cx": None, "plate1_cy": None,
           "plate2_cx": None, "plate2_cy": None}

    if results.boxes is not None and len(results.boxes) > 0:
        best = results.boxes[results.boxes.conf.argmax()]
        x1, y1, x2, y2 = best.xyxy[0].tolist()
        mid_y = (y1 + y2) / 2

        row["plate1_cx"] = round(x1, 2)
        row["plate1_cy"] = round(mid_y, 2)
        row["plate2_cx"] = round(x2, 2)
        row["plate2_cy"] = round(mid_y, 2)

        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.circle(frame, (int(x1), int(mid_y)), 8, (0, 200, 255), -1)
        cv2.circle(frame, (int(x2), int(mid_y)), 8, (255, 100, 0), -1)
        cv2.putText(frame, f"P1({int(x1)},{int(mid_y)})", (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.putText(frame, f"P2({int(x2)},{int(mid_y)})", (int(x2)-130, int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 2)

    records.append(row)
    out.write(frame)

    if frame_idx % 30 == 0:
        print(f"  처리 중... {frame_idx}/{total}")

cap.release()
out.release()

df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
print(f"/n완료! 총 {len(df)} 프레임")
print(df.head(10))