# prototype — 정성령 초기 작업

최종 코드로 이어지기 전에 정성령이 직접 만든 코드입니다. 기록용이라 이 폴더만으로는 실행되지 않습니다.

팀원 코드(스켈레톤 v7 추출, 바벨 4단계 파이프라인, 19-node 정합 함수, STGCN++ 모델 정의)와 영상·가중치·내부 저장소 경로는 넣지 않았습니다.

| 폴더 | 내용 | 이어진 최종 코드 |
|---|---|---|
| [`streamlit-app/`](streamlit-app) | 첫 Streamlit 앱과 `run_pipeline` (2026.05) | [`app/`](../app) |
| [`coordinate-alignment/`](coordinate-alignment) | Umeyama 좌표계 정합 초기판 (2026.05) | [`merge_19node/`](../merge_19node) |
| [`barbell-detection/`](barbell-detection) | YOLO 바벨 검출 검토 (2026.04 ~ 05) | [`barbell/`](../barbell) |

---

## streamlit-app — 첫 통합 앱

개인 저장소에 있던 2026-05-26 버전입니다.

### 파일

- `app.py`: 촬영 가이드, 업로드, 종목·성별·연령대·체급 입력, 판정 카드, 오버레이 재생·다운로드, fold별 확률 표, 단계별 소요 시간 표
- `pipeline/pipeline.py`: `run_pipeline`이 디코딩 → 2D 자세 → 3D 리프팅 → 시계열 보정 → 바벨 → 19-node 정합 → 판정 → 오버레이를 차례로 실행하고, `StageEvent`로 진행 상황을 알립니다.
- `pipeline/barbell.py`: 팀 바벨 4단계 파이프라인을 코드 수정 없이 서브프로세스로 실행합니다. 실패하면 로그 마지막 40줄을 보여 줍니다.
- `pipeline/classifier.py`: STGCN++ 5개 fold를 하나씩 불러 softmax 확률을 평균합니다(soft-voting).
- `pipeline/overlay.py`: 원본 영상 위에 COCO-17 관절, 좌우 원판, 판정 문구를 그립니다.
- `pipeline/config.py`: 경로, 종목별 입력 길이(T=333/666), 19-node 그래프 상수

### 참고

- 넣지 않은 파일: `barbell_align.py`(팀 정합 코드 사본, 최종본은 `merge_19node/barbell_alignment.py`), `stgcn_model.py`(팀 모델 정의 사본, 최종본은 `action_recognition/model.py`)
- 최종 `app/pipeline/orchestrate.py`는 이 `run_pipeline`의 계약(`result` dict + `StageEvent`)을 그대로 쓰고, 스켈레톤 백엔드만 NLF로 바꿨습니다.

---

## coordinate-alignment — 좌표계 정합 초기판

2D 픽셀인 바벨 좌표를 H36M 정규화 3D 스켈레톤 좌표계로 옮겨 19-node 텐서 `(1, 3, T, 19, 1)`을 만듭니다.

1. 매 프레임 스켈레톤 XY와 2D 관절 픽셀 좌표 17쌍으로 닮음변환(배율·회전·이동)을 Umeyama 방법으로 구합니다. 관절 신뢰도를 가중치로 씁니다.
2. 프레임별 변환을 Savitzky-Golay 필터로 시간축 평활화합니다.
3. 바벨 픽셀 좌표에 역변환을 적용하고, 깊이는 같은 쪽 손목 z를 씁니다.
4. 바벨은 강체라 두 원판 사이 거리가 일정해야 합니다. 이 거리의 변동계수를 품질 지표로 남깁니다.

### 파일

- `step5_align_barbell.py`: 정합 본체입니다. Umeyama 추정, 평활화, 19-node 텐서, 인접행렬, 품질 지표 JSON을 만듭니다.
- `step1_extract_2d_yolo.py`: mmpose 없이 CPU·Colab에서도 돌도록 2D 관절 추출을 YOLOv8-Pose로 바꾼 버전입니다(출력 형식 동일).
- `visualize_alignment.py`: 정합 전 입력 확인용으로 손목과 원판 bbox를 영상에 표시합니다.
- `visualize_overlay.py`: 정합 결과를 픽셀로 되돌려 원본 bbox와 겹쳐 확인합니다.
- `visualize_3d.py`: 19-node 결과를 3D로 시각화합니다.
- `colab_batch_alignment.ipynb`: Colab에서 GCS를 마운트해 클립 단위로 일괄 정합합니다. 끊기면 처리 안 된 클립부터 이어서 처리합니다(버킷·경로는 자리표시자).
- `coordinate_alignment_notes.md`: 관절 정의(COCO-17, H36M-17), 좌표계(픽셀, 정규화), Umeyama 수식 정리

### 참고

- Colab 실행 기록에 남은 204개 클립은 모두 프레임별 정합 성공률이 100%였고, 원판 간 거리 변동계수 중앙값은 0.033이었습니다.
- 함께 쓰던 `config.py`, `run_pipeline.py`, `step2_lift_to_3d.py`(COCO→H36M 변환)는 팀 v7 스켈레톤 코드라 넣지 않았습니다.
- 최종 `merge_19node/`는 이 단계를 어깨 너비(m/px) 배율 방식으로 바꾼 버전입니다(한\*범 구현).

---

## barbell-detection — 바벨 검출 초기 검토

### 파일

괄호 안은 처음 작업할 때의 파일 이름입니다.

- `yolo_world_detect.py` (`barbell.py`): YOLO-World 제로샷으로 원판을 검출합니다.
- `hough_line_detect.py` (`barbell1.py`): Canny와 Hough 변환으로 수평 바벨 봉을 검출합니다.
- `merge_and_train.py` (`finetune.py`): Roboflow 공개 바벨 데이터셋 2종(CC BY 4.0)을 합쳐 YOLOv8s를 미세조정합니다.
- `detect_finetuned.py` (`barbell_with_finetune.py`): 미세조정 모델로 바벨 양끝 좌표를 뽑습니다.
- `detect_left_right.py` (`0407.py`): 화면 중앙을 기준으로 좌우 원판 후보를 나누고, 신뢰도가 가장 높은 검출을 고릅니다.
- `wrist_barbell_check.py` (`agg.py`): 손목과 원판 사이 거리, 첫 프레임 대비 높이로 들어 올림 여부를 확인합니다.
- `yolo_barbell.py`: 앱의 첫 바벨 단계입니다. YOLO26으로 프레임마다 원판을 찾아 좌우를 배정했고, 이후 팀 4단계 파이프라인 호출(`streamlit-app/pipeline/barbell.py`)로 바꿨습니다.

파일 경로는 상대 경로로 바꿨고, 영상·데이터셋·가중치는 넣지 않았습니다.
