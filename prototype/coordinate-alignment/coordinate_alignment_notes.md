# 좌표계 정합 파이프라인 정리

> 2D pose → 3D lifting → 바벨 정합으로 이어지는 파이프라인에서 **관절 정의(COCO vs H36M)**, **좌표계(픽셀 vs 정규화)**, **차원(2D vs 3D)**, **Umeyama 정합 알고리즘**이 어떻게 맞물리는지 정리한 문서.

---

## 1. 핵심 개념 두 축

**관절 정의(convention)와 좌표계(coordinate system)는 완전히 독립된 두 축**이다. 이 둘을 분리해서 사고하는 게 출발점.

| 축 | 의미 | 종류 |
|---|---|---|
| **관절 정의** | "어디를 짚을지" | COCO-17, H36M-17, … |
| **좌표계** | "그 점을 어떤 단위로 표현할지" | 픽셀, 정규화, … |

따라서 가능한 조합은 (관절 정의) × (좌표계) × (차원 2D/3D)로 펼쳐진다.

---

## 2. 관절 정의 두 가지

### 2.1 COCO-17

- **출처**: Common Objects in Context — 일상 사진 33만 장에 사람이 직접 클릭해 라벨링한 데이터셋
- **특징**: 눈에 보이는 표면 점 중심 → **얼굴 디테일 풍부, 척추/골반 중심 없음**
- **17개 관절**: nose, eye×2, ear×2, shoulder×2, elbow×2, wrist×2, hip×2, knee×2, ankle×2

### 2.2 H36M-17

- **출처**: Human3.6M — 모션캡처 스튜디오 영상 + 3D ground truth
- **특징**: 마커 기반 → **몸통 root 풍부, 얼굴 단순**
- **17개 관절**: pelvis, right_hip, right_knee, right_ankle, left_hip, left_knee, left_ankle, spine, thorax, neck_nose, head, left_shoulder, left_elbow, left_wrist, right_shoulder, right_elbow, right_wrist

### 2.3 왜 두 가지가 공존하는가

> COCO는 "사진에서 사람이 클릭할 수 있는 곳"을, H36M은 "모션캡처 마커가 붙은 인체 구조의 root"를 라벨링했다. 목적이 달라 라벨이 다르게 진화한 것.

**결과**:

- 2D pose estimation 모델은 거의 모두 **COCO로 학습** (HRNet, ViTPose, RTMPose, OpenPose, YOLOv8-Pose 등)
- 3D lifting 모델은 거의 모두 **H36M으로 학습** (VideoPose3D, MotionBERT, MotionAGFormer, MHFormer 등)

→ 파이프라인 중간에 **COCO → H36M 변환**이 필연적으로 필요해진다.

---

## 3. 좌표계 두 가지

### 3.1 픽셀 좌표계

- 단위: 픽셀
- 원점: 영상 좌상단
- y축: 아래로 +
- 값 범위: 영상 해상도에 의존 (예: 1920×1080)
- 장점: raw, 시각화 직관적, 절대 위치 보존
- 단점: 영상 해상도·카메라 위치에 따라 값이 달라짐 → ML 학습엔 부적합

### 3.2 정규화 좌표계

- 단위: 무차원
- 원점: pelvis(H36M) 또는 영상 중앙
- y축: 위로 + (보통)
- 값 범위: [-1, 1] 부근 또는 ±0.3 정도
- 장점: 영상 해상도·카메라 위치·줌에 불변 → ML 학습에 적합
- 단점: 영상 위 절대 위치 정보 손실

### 3.3 핵심 인사이트

> **두 좌표계는 어느 한쪽이 우월한 게 아니라 역할이 다르다. 픽셀은 시작점·디버깅용, 정규화는 학습·다운스트림용.**

데이터 파이프라인 일반 원칙: 입력은 raw하게(픽셀), 출력은 다운스트림에 맞게(정규화).

---

## 4. 이 파이프라인의 전체 흐름

```
영상 (1920×1080 픽셀)
   │
   │ Step1: RTMDet-nano + ViTPose-B
   ▼
keypoints_2d_*.npy
   shape (T, 17, 3) = (프레임, 관절, [x, y, conf])
   COCO-17, 2D, 픽셀
   │
   │ Step2: MotionAGFormer-S
   │   ① coco_to_h36m()            ← 관절 정의 변환
   │   ② normalize_screen_coords() ← 좌표계 변환 (픽셀→정규화)
   │   ③ Sliding window 추론       ← 2D → 3D
   │   ④ Root-relative (pelvis=0)
   ▼
keypoints_3d_*.npy
   shape (T, 17, 3)
   H36M-17, 3D, 정규화 (pelvis 원점)
   │
   │ Step2.5: SynSP (시계열 smoothing, 좌표계/관절 변화 없음)
   ▼
keypoints_3d_refined_*.npy
   │
   │ Step4: ST-GCN 포맷으로 reshape
   ▼
skeleton_stgcn_*.npy
   shape (1, 3, T, 17, 1) = (N, C, T, V, M)
   H36M-17, 3D, 정규화
   │
   │ Step5: 바벨 정합 (Umeyama Procrustes)
   ▼
skeleton_with_barbell_*.npy
   shape (1, 3, T, 19, 1)
   H36M-17 + L plate(17) + R plate(18)
   3D, 정규화 (모두 같은 좌표계로 통일)
```

---

## 5. 단계별 데이터 상태

| 단계 | 파일 | shape | 좌표계 | 관절 | 차원 |
|---|---|---|---|---|---|
| Step1 출력 | `keypoints_2d_*.npy` | (T, 17, 3) | **픽셀** | COCO-17 | 2D |
| Step2 내부 ① | (메모리) | (T, 17, 3) | 픽셀 | H36M-17 | 2D |
| Step2 내부 ② | (메모리) | (T, 17, 3) | 정규화 | H36M-17 | 2D |
| Step2 출력 | `keypoints_3d_*.npy` | (T, 17, 3) | 정규화 | H36M-17 | **3D** |
| Step2.5 | `..._refined.npy` | (T, 17, 3) | 정규화 | H36M-17 | 3D |
| Step4 | `skeleton_stgcn_*.npy` | (1, 3, T, 17, 1) | 정규화 | H36M-17 | 3D |
| Step5 외부 입력 | `detections_*.csv` | 행=2T | **픽셀** | plate L/R | 2D |
| Step5 출력 | `skeleton_with_barbell_*.npy` | (1, 3, T, **19**, 1) | 정규화 | H36M-17+plate×2 | 3D |

> **주의**: Step1 출력의 3번째 축은 `[x, y, conf]`이지만, Step2 이후로는 `[x, y, z]`로 의미가 바뀐다. 신뢰도 정보는 그 시점부터 사라진다.

---

## 6. COCO → H36M 매핑 (Step2 내부)

`step2_lift_to_3d.py:coco_to_h36m()` 함수. MHFormer 논문에서 유래한 표준 변환.

### 6.1 직접 매핑 (13개)

| H36M 인덱스 | H36M 이름 | ← COCO 인덱스 | COCO 이름 |
|---|---|---|---|
| 9 | neck_nose | 0 | nose |
| 11 | left_shoulder | 5 | left_shoulder |
| 14 | right_shoulder | 6 | right_shoulder |
| 12 | left_elbow | 7 | left_elbow |
| 15 | right_elbow | 8 | right_elbow |
| 13 | left_wrist | 9 | left_wrist |
| 16 | right_wrist | 10 | right_wrist |
| 4 | left_hip | 11 | left_hip |
| 1 | right_hip | 12 | right_hip |
| 5 | left_knee | 13 | left_knee |
| 2 | right_knee | 14 | right_knee |
| 6 | left_ankle | 15 | left_ankle |
| 3 | right_ankle | 16 | right_ankle |

### 6.2 합성 관절 (4개)

| H36M 인덱스 | H36M 이름 | 합성 식 | 정확도 |
|---|---|---|---|
| 0 | pelvis | (L_hip + R_hip) / 2 | ★★★★★ |
| 8 | thorax | (L_sh + R_sh) / 2 + 보정 | ★★★★ |
| 7 | spine | 4개 평균 + 보정 | ★★★ |
| 10 | head | COCO 얼굴 keypoint 합성 + 보정 | ★★★ |

`+= 보정값`은 H36M ground truth와 비교해 평균 오차를 줄이도록 정해진 휴리스틱 magic number들.

---

## 7. 픽셀 ↔ 정규화 변환 (Step2 내부)

`normalize_screen_coordinates()` 함수. **MotionAGFormer/MHFormer 계열의 종횡비 보존 정규화**.

```python
x_norm = x_px / W * 2 - 1
y_norm = y_px / W * 2 - H / W   # ← W로 나눔 (H 아님!)
```

y도 W로 나누는 게 핵심: 픽셀상의 종횡비를 그대로 정규화 공간에 유지. 모델마다 정규화 방식이 달라(VideoPose3D, SimpleBaseline 등은 다른 식 사용), 픽셀로 raw하게 저장해두는 게 모델 교체 시 유리.

---

## 8. 픽셀로 시작해서 정규화로 끝나는 이유

### 8.1 픽셀로 시작하는 이유

| 이유 | 강도 |
|---|---|
| 모델 출력이 본질적으로 픽셀 (heatmap argmax) | **그럴 수밖에 없음** |
| 영상 해상도 정보 보존 | 합리적 |
| 모델마다 정규화 방식이 달라 호환성 | 합리적 |
| Confidence와 단위 일관성 | 합리적 |
| Detection bbox와 같은 좌표계 | 합리적 |
| 시각화·디버깅 직관적 | 합리적 |
| **Step5 Procrustes의 dst로 필수** | **그럴 수밖에 없음** |

### 8.2 정규화로 끝나는 이유

ST-GCN 등 action recognition 모델은 **"동작 자체"만 보고 싶지, 다음 변수들은 노이즈**:

- 영상 해상도 (1920×1080 vs 1280×720)
- 카메라 거리/줌 (사람이 800px vs 200px)
- 화면 안 위치 (왼쪽 vs 오른쪽)
- 절대 단위 (픽셀은 ML에 부적합)

정규화는 이 노이즈를 제거하고 **"자세의 시퀀스"만 남기는** 작업. 같은 동작이 항상 같은 숫자가 되어야 모델이 일반화 가능한 패턴을 학습할 수 있다.

---

## 9. Umeyama Procrustes 정합 (Step5)

### 9.1 풀고자 하는 문제

같은 영상의 같은 사람을 두 좌표계에서 본 데이터가 있다.

- src: **H36M 정규화 2D** (Step4 출력의 XY) — 17개 관절
- dst: **H36M 픽셀 2D** (Step1 출력을 COCO→H36M 변환) — 17개 관절

이 둘 사이의 닮음변환 (scale + rotation + translation)을 구하면, 그 변환을 **바벨 픽셀 좌표**에 적용해서 바벨을 정규화 좌표계로 가져올 수 있다.

### 9.2 수학

최소화 문제:

$$
\min_{s, R, t} \sum_{i=1}^{N} w_i \left\| s \cdot R \cdot \text{src}_i + t - \text{dst}_i \right\|^2
$$

- $s$ : scalar scale
- $R$ : 2×2 rotation matrix
- $t$ : 2D translation vector
- $w_i$ : i번째 관절의 confidence (가중치)
- N = 17 (사람 관절 수)

### 9.3 Umeyama 1991의 닫힌 형식 해

1. **가중 평균**으로 중심화:
   $$
   \bar{x} = \sum w_i \text{src}_i, \quad \bar{y} = \sum w_i \text{dst}_i
   $$
   $$
   \text{src}'_i = \text{src}_i - \bar{x}, \quad \text{dst}'_i = \text{dst}_i - \bar{y}
   $$

2. **공분산 행렬** 계산:
   $$
   H = \sum_i w_i \cdot \text{src}'^T_i \cdot \text{dst}'_i
   $$

3. **SVD**로 분해: $H = U \Sigma V^T$

4. **회전 행렬**:
   $$
   R = V \cdot \text{diag}(1, \det(V U^T)) \cdot U^T
   $$
   (reflection 방지를 위한 부호 보정)

5. **스케일**:
   $$
   s = \frac{\sum_i \sigma_i \cdot d_i}{\sum_i w_i \|\text{src}'_i\|^2}
   $$

6. **평행이동**:
   $$
   t = \bar{y} - s \cdot R \cdot \bar{x}
   $$

### 9.4 코드와 식 대응

```python
# step5_align_barbell.py:umeyama_2d()
src_mean = (w[:, None] * src).sum(axis=0)      # x̄
dst_mean = (w[:, None] * dst).sum(axis=0)      # ȳ
src_c = src - src_mean                          # 중심화
dst_c = dst - dst_mean

H = (w[:, None] * src_c).T @ dst_c              # 공분산
U, S, Vt = np.linalg.svd(H)                     # SVD

d = np.sign(np.linalg.det(Vt.T @ U.T))          # det 부호
D = np.diag([1.0, d])
R = Vt.T @ D @ U.T                              # 회전

var_src = (w * (src_c ** 2).sum(axis=1)).sum()
s = (S * np.diag(D)).sum() / max(var_src, 1e-12)  # 스케일
t = dst_mean - s * R @ src_mean                 # 평행이동
```

### 9.5 시간축 평활화 (Savitzky-Golay)

매 프레임 독립으로 추정한 $(s_t, R_t, t_t)$는 noise 있음. 시간상 부드러워야 자연스러우므로:

```python
# 회전은 각도로 풀어서 보간 (행렬 직접 평균 불가)
angles = np.arctan2(R[:, 1, 0], R[:, 0, 0])

# Savitzky-Golay 필터로 시간축 smoothing
S_smooth = savgol_filter(S, window, order)
T_smooth = savgol_filter(T, window, order)
ang_smooth = savgol_filter(angles, window, order)

# 평활화된 각도를 회전 행렬로 재조립
R_smooth = [[cos, -sin], [sin, cos]]
```

### 9.6 픽셀 → 정규화 (역변환)

```python
# 정규화 → 픽셀:  px = s · R · norm + t
# 픽셀 → 정규화:  norm = R⁻¹ · (px - t) / s
def pix_to_sk_xy(pix_xy, s, R, t):
    return np.linalg.inv(R) @ ((pix_xy - t) / s)
```

이 역변환을 바벨 plate 픽셀 좌표 (L center, R center)에 적용 → 정규화 좌표 획득. z는 같은쪽 손목의 z 값으로 보강.

---

## 10. 정합 품질 진단 지표

Step5 출력 `alignment_diagnostics_*.json`에서 확인.

| 지표 | 좋은 값 | 의미 |
|---|---|---|
| `procrustes_success_rate` | ≥ 0.9 | 매 프레임 Procrustes 수렴 성공률 |
| `plate_distance_cv` | ≤ 0.1 | 두 plate 사이 거리의 시간상 변동계수 — 바벨은 강체이므로 거리가 일정해야 함 (강력한 sanity check) |
| `plate_L_to_Lwrist_dist_mean_hipw` | 0.1~0.5 | L plate ↔ L wrist 평균 거리 (hip width로 정규화). 너무 멀면 정합 실패 |
| `plate_R_to_Rwrist_dist_mean_hipw` | 0.1~0.5 | 동일, 우측 |
| `global_scale` | (상수) | 시퀀스 평균 스케일 (디버깅용) |

특히 `plate_distance_cv`는 바벨이 물리적으로 강체라는 사실에 의존한 검증이라 매우 신뢰도 높음.

---

## 11. 모델 변경 가능성

원본 파이프라인의 모델 조합:

| 단계 | 모델 | 출력 |
|---|---|---|
| Step1 detection | RTMDet-nano | 사람 bbox |
| Step1 pose | ViTPose-B | COCO-17 픽셀 keypoint |
| Step2 lifting | MotionAGFormer-S | H36M-17 정규화 3D |
| Step2.5 refine | SynSP | 3D 시계열 smoothing |

Step1만 다른 모델로 교체 가능:

| 대체 | COCO-17 출력 | 설치 난이도 | 정확도 | 속도 |
|---|---|---|---|---|
| **mmpose ViTPose-B (원본)** | ✓ | 매우 어려움 | 최고 | 느림 |
| **YOLOv8-Pose** | ✓ | `pip install` 한 줄 | 매우 좋음 | 빠름 |
| MediaPipe Pose | 변환 필요 (33→17) | 쉬움 | 보통 | 매우 빠름 |

출력 포맷만 `(T, 17, 3)` shape의 COCO-17 픽셀 좌표면 Step5는 변경 없이 동작.

---

## 12. 한 줄 요약

> **이 파이프라인은 COCO-17 픽셀 2D에서 출발해 H36M-17 정규화 3D로 진화하고, Umeyama Procrustes로 바벨 2D 픽셀을 같은 정규화 좌표계로 끌고 들어와 통일된 19-노드 텐서를 만든다.**

각 단계가 다른 좌표계·관절 정의를 갖는 이유는:

1. **2D 검출 모델은 COCO 학습이 표준** → COCO로 시작할 수밖에 없음
2. **3D 리프팅 모델은 H36M 학습이 표준** → 중간에 H36M으로 전환
3. **다운스트림 ST-GCN은 정규화 입력 기대** → 마지막은 정규화
4. **Procrustes는 양쪽 좌표계의 같은 점쌍 17개를 보고** 둘 사이 affine을 풀어내는 다리 역할
