# merge_and_train.py
import os
import shutil
from pathlib import Path
from ultralytics import YOLO

# ── 경로 설정 ────────────────────────────────────────────
DS1 = Path("datasets/Barbell-Tracking.v4i.yolov11")
DS2 = Path("datasets/barbell detection.v9-barbell_cropped.yolov11")
MERGED = Path("datasets/barbell_merged")

# ── 데이터셋 합치기 ──────────────────────────────────────
for split in ["train", "valid", "test"]:
    for sub in ["images", "labels"]:
        dst = MERGED / split / sub
        dst.mkdir(parents=True, exist_ok=True)

        for ds in [DS1, DS2]:
            src = ds / split / sub
            if not src.exists():
                continue
            for f in src.iterdir():
                # 파일명 충돌 방지: 데이터셋 이름 prefix 추가
                new_name = ds.name[:8] + "_" + f.name
                shutil.copy2(f, dst / new_name)

# ── data.yaml 생성 ───────────────────────────────────────
yaml_content = f"""train: {MERGED}/train/images
val: {MERGED}/valid/images
test: {MERGED}/test/images

nc: 1
names: ['barbell']
"""
with open(MERGED / "data.yaml", "w") as f:
    f.write(yaml_content)

print(f"데이터셋 합치기 완료!")
print(f"  train: {len(list((MERGED/'train'/'images').iterdir()))}장")
print(f"  valid: {len(list((MERGED/'valid'/'images').iterdir()))}장")

# ── 파인튜닝 ─────────────────────────────────────────────
model = YOLO("yolov8s.pt")
model.train(
    data=str(MERGED / "data.yaml"),
    epochs=50,
    imgsz=640,
    batch=16,
    project="runs",
    name="barbell_finetune",
)

print("/n학습 완료!")
print("모델 저장 위치: runs/barbell_finetune/weights/best.pt")