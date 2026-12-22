import cv2
import numpy as np
import pandas as pd


VIDEO_PATH   = "input/KNSF_day1_001.mp4"
OUTPUT_VIDEO = "videos/수평.mp4"
CSV_PATH     = "coordinates/수평.csv"

cap   = cv2.VideoCapture(VIDEO_PATH)
fps   = cap.get(cv2.CAP_PROP_FPS)
W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
out   = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

# 바벨이 있을 y 범위 (전체 높이의 55%~85% 사이만 탐색)
Y_MIN = int(H * 0.70)
Y_MAX = int(H * 0.95)

records = []

for frame_idx in range(total):
    ret, frame = cap.read()
    if not ret:
        break

    roi    = frame[Y_MIN:Y_MAX, :]
    gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (5, 5), 0)
    edges  = cv2.Canny(blur, 50, 150)

    # 수평선만 검출 (각도 ±10도 이내)
    lines = cv2.HoughLinesP(edges,
                            rho=1,
                            theta=np.pi/180,
                            threshold=80,
                            minLineLength=W * 0.15,   # 화면 너비 30% 이상인 선만
                            maxLineGap=30)

    row = {"frame": frame_idx,
           "plate1_cx": None, "plate1_cy": None,
           "plate2_cx": None, "plate2_cy": None}

    if lines is not None:
        # 가장 긴 수평선 선택
        best = None
        best_len = 0
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle > 10:   # 수평이 아니면 스킵
                continue
            length = abs(x2 - x1)
            if length > best_len:
                best_len = length
                best = l[0]

        if best is not None:
            x1, y1, x2, y2 = best
            # ROI 좌표 → 전체 프레임 좌표로 변환
            abs_y1 = y1 + Y_MIN
            abs_y2 = y2 + Y_MIN

            # 왼쪽 끝 = plate1, 오른쪽 끝 = plate2
            lx, ly = (x1, abs_y1) if x1 < x2 else (x2, abs_y2)
            rx, ry = (x2, abs_y2) if x1 < x2 else (x1, abs_y1)

            row["plate1_cx"] = round(float(lx), 2)
            row["plate1_cy"] = round(float(ly), 2)
            row["plate2_cx"] = round(float(rx), 2)
            row["plate2_cy"] = round(float(ry), 2)

            # 시각화
            cv2.line(frame, (lx, ly), (rx, ry), (0, 255, 0), 2)
            cv2.circle(frame, (lx, ly), 8, (0, 200, 255), -1)
            cv2.circle(frame, (rx, ry), 8, (255, 100, 0),  -1)
            cv2.putText(frame, f"P1({lx},{ly})", (lx, ly - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            cv2.putText(frame, f"P2({rx},{ry})", (rx - 120, ry - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0),  2)

    # ROI 범위 표시
    cv2.rectangle(frame, (0, Y_MIN), (W, Y_MAX), (200, 200, 200), 1)

    records.append(row)
    out.write(frame)

    if frame_idx % 30 == 0:
        print(f"  처리 중... {frame_idx}/{total}")

cap.release()
out.release()

df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
print(f"\n완료! 총 {len(df)} 프레임")
print(df.head(10))