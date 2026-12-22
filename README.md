# Jerk5 — 3D 스켈레톤·바벨 궤적을 융합한 GCN 역도 AI 보조 심판

> 🏆 상명대학교 캡스톤디자인 경진대회 **대상** · 📅 2026.03 – 2026.06 (2026-1학기, 최종 발표 2026-06-02/04) · 🏫 상명대학교 빅데이터융합전공 캡스톤디자인 (HABN0011) · 👥 Team Jerk5 (5인)
>
> 발표 제목: *3D Pose–Barbell Trajectory Fusion with Spatial-Temporal GCN for Automated Weightlifting Referee and Failure Cause Diagnosis*

![License](https://img.shields.io/badge/License-MIT-blue.svg) ![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50-FF4B4B?logo=streamlit&logoColor=white)

## 프로젝트 소개

역도 인상(snatch)·용상(clean & jerk)은 심판 3명이 짧은 순간을 육안으로 보고 성공·실패를 판정합니다. 팔을 끝까지 펴 고정하는 lockout, 고정 중 팔꿈치를 다시 펴 미는 press-out처럼 미세한 동작에서는 숙련된 심판끼리도 판정이 엇갈립니다. 영상에서 관절만 추정하는 기존 방식은 바벨의 움직임을 보지 못하고, 성공·실패만 낼 뿐 어떤 규정을 어겼는지 설명하지 못합니다.

Jerk5는 경기 영상에서 **3D 스켈레톤 17점과 바벨 원판 중심 2점을 하나의 19-node 그래프로 합쳐** STGCN++로 성공·실패를 판정합니다. 판정 뒤에는 VLM(Gemini)이 **IWF 규정에 근거해 실패 원인이나 자세 코칭**을 덧붙입니다. 영상 업로드부터 판정·근거 제시까지를 하나의 Streamlit 웹 서비스로 묶었습니다. 사람 심판을 대신하는 자율 판정이 아니라 판정 근거를 보여주는 **보조 판정** 도구를 목표로 합니다.

<table>
  <tr>
    <td width="50%" align="center" valign="top"><img src="docs/images/demo1.png" height="220"/><br/><b>업로드 · 구간 지정 · 경기 정보 입력</b></td>
    <td width="50%" align="center" valign="top"><img src="docs/images/demo2.png" height="220"/><br/><b>판정 결과 · 오버레이 · 바벨 궤적</b></td>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="docs/images/demo4.png" height="220"/><br/><b>AI 브리핑 (Gemini)</b></td>
    <td align="center" valign="top"><img src="docs/images/demo5.png" height="220"/><br/><b>3D 메시 (SMPL-X 정면·측면)</b></td>
  </tr>
</table>

> 데모 화면의 입력 영상 프레임은 IWF 공식 방송(YouTube)에서 발췌했으며 저작권은 IWF에 있습니다. 비영리 연구·교육 목적의 시연입니다. 학습 데이터는 이와 별개로 대한역도연맹(KWF) 공개 경기 영상에서 추출했습니다(아래 [팀 & 크레딧](#팀--크레딧) 참고).

## 주요 기능

- **영상 업로드·구간 지정**: mp4·mov·mkv·webm 영상을 올리고, 프레임 띠 위 핸들을 끌어 분석 구간을 자릅니다.
- **경기 정보 입력**: 종목, 시도 무게, 성별, 연령대(청소년/일반), 체급, 메모를 입력합니다.
- **성공·실패 자동 판정**: STGCN++ 5-fold 모델의 확률을 soft-voting으로 합쳐 판정과 모델 확신도를 보여줍니다.
- **시각화**: 원본 위에 3D 스켈레톤·바벨을 겹친 오버레이 영상과, 바벨 높이·수직 속도 시계열 그래프를 제공합니다.
- **AI 브리핑**: 실패면 IWF 규정 조항을 근거로 실패 구간·원인을, 성공이면 강점·개선점·훈련 드릴을 Gemini가 자연어로 정리합니다. 판정 자체는 바꾸지 않습니다.
- **3D 메시 뷰어**: NLF가 함께 내는 SMPL-X 정점을 gsplat(3D Gaussian Splatting)으로 정면·측면 홀로그램 영상으로 렌더합니다.

## 시스템 구조

```mermaid
flowchart LR
    A["영상 업로드<br/>구간 trim"] --> B["NLF single-forward<br/>H36M-17 2D·3D 스켈레톤"]
    A --> C["YOLO26m + CoTracker3<br/>바벨 원판 중심 L/R 궤적"]
    B --> D["좌표 정합 · 19-node 병합<br/>바벨 px → root-relative m<br/>(1, 3, T, 19, 1)"]
    C --> D
    D --> E["STGCN++ 19-node · C=5<br/>xyz + 팔꿈치 각도·각속도<br/>5-fold soft-voting"]
    E --> F["성공 / 실패 + 확신도"]
    F --> G["오버레이 영상<br/>바벨 높이·속도 그래프"]
    F --> H["Gemini 브리핑<br/>실패: IWF 규정 기반 원인<br/>성공: 코칭·훈련 드릴"]
    B --> I["SMPL-X → gsplat<br/>정면·측면 3D 메시"]
```

| 단계 | 핵심 내용 | 코드 |
|---|---|---|
| 스켈레톤 추출 | NLF 한 번의 추론으로 2D·3D를 함께 추정합니다. 2D→3D lifting 단계가 없어 깊이(z) 압축이 줄고, 같은 선수 성공/실패 비교에서 손목 z 범위가 이전 v7 파이프라인(RTMDet + ViTPose → MotionAGFormer)보다 약 2~3배 크게 보존됩니다. | `skeleton/` |
| 바벨 추적 | YOLO + motion darkening으로 매 프레임 좌우 원판을 검출하고, anchor 후처리로 빈 구간을 메운 뒤, 신뢰도 높은 프레임을 seed로 골라 CoTracker3 Offline으로 앞뒤 양방향 추적합니다(4단계). | `barbell/` |
| 19-node 정합 | 어깨 너비(m/px)의 클립 단위 중앙값을 scale로 써서 바벨 픽셀 좌표를 손목 기준 root-relative 미터 좌표로 옮기고, 깊이는 손목 z를 씁니다(그립 가정). 카메라 시점 L/R은 선수 시점으로 뒤집습니다. | `merge_19node/` |
| 판정 모델 | HiCLR in-domain SSL로 사전학습한 STGCN++를 19-node·C=5 입력으로 fine-tune합니다. 팔꿈치 각도는 lockout 판정 구간(140–170°)에서 선형 증폭합니다(`elbow_amplify_ramp`). | `action_recognition/` |
| 서비스 | 위 단계를 영상 1개 단위로 조율하고 결과를 한 화면에 보여줍니다. | `app/`, `service/` |

## 기술 스택

| 영역 | 기술 |
|---|---|
| 3D 자세 추정 | NLF (`nlf_l_multi` v0.3.2, torchscript) — H36M-17 2D/3D + SMPL-X 정점 |
| 바벨 검출·추적 | Ultralytics YOLO26m (Roboflow 공개 원판 데이터셋 5종으로 fine-tune), CoTracker3 Offline |
| 동작 분류 | STGCN++ (mmaction2 1.2.0, PYSKL 구성), HiCLR SSL 사전학습, 5-fold soft-voting |
| AI 브리핑 | Gemini API (`google-genai`, 기본 모델 `gemini-3.5-flash`), 영상 직접 입력 + JSON 구조 출력 |
| 3D 메시 | SMPL-X, gsplat 1.5.3 (3D Gaussian Splatting) |
| 웹·배포 | Streamlit 1.50, Cloudflare Tunnel(`cloudflared`) + Pages Functions + KV |
| 실험 관리 | Weights & Biases (560 runs) |
| 환경 | Python 3.9, conda 환경 2개 — 학습 `torch 2.1.2+cu118`, 서비스 `torch 2.6.0+cu124` |

## 결과

- 🏆 **상명대학교 캡스톤디자인 경진대회 대상**
- **데이터**: 대한역도연맹 제106회 전국체육대회 공개 경기 영상에서 시도 단위로 직접 자른 **1,844개 클립** (인상 940 / 용상 904). 라벨은 심판 3명 중 흰 불 2개 이상이면 성공입니다. 원본 영상은 저작권 때문에 배포하지 않고 좌표 데이터만 공개합니다.

최종 모델(`STGCN++ SSL FT + 19-node + elbow_amplify_ramp, C=5`)의 5-fold stratified CV test 성능입니다. 실패를 놓치지 않는 것이 판정의 핵심이라 **recall(fail)** 을 우선 지표로 삼았습니다.

| 종목 | 기준 | accuracy | macro-F1 | AUC | recall (fail) |
|---|---|---|---|---|---|
| 인상 (T=333) | 5-fold mean ± std | 0.964 ± 0.017 | 0.961 ± 0.019 | 0.971 ± 0.024 | 0.914 ± 0.048 |
| | best fold | 0.984 | 0.983 | 0.988 | 0.973 |
| 용상 (T=666) | 5-fold mean ± std | 0.925 ± 0.036 | 0.918 ± 0.039 | 0.949 ± 0.021 | 0.853 ± 0.048 |
| | best fold | 0.956 | 0.952 | 0.971 | 0.899 |

실험에서 확인한 것 (상세: [`docs/EXPERIMENTS_REPORT.md`](docs/EXPERIMENTS_REPORT.md))

- **backbone 비교 5종**: 데이터가 작아 복잡한 모델일수록 과적합이 심했습니다(용상 fold0 train–valid loss 차이 BlockGCN +0.42 vs STGCN++ +0.26). SSL 사전학습 뒤에는 backbone 간 성능이 비슷해져, 가볍고 채널 확장이 쉬운 STGCN++를 골랐습니다.
- **바벨 노드 추가(17→19)**: 같은 조건(C=3)에서 best fold recall(fail)이 인상 0.960→0.987, 용상 0.884→0.913으로 올랐습니다.
- **팔꿈치 각도 채널**: 17-node 실험에서 인상 accuracy 0.958→0.967(+0.9pt)로 올라, 최종 모델은 C=5 입력으로 통일했습니다.
- **운영**: 서비스에서 GCN 판정 단계는 warm 상태 1.1초. 전체 실험은 W&B 560 runs, 누적 약 89 GPU 시간.

## 나의 역할 (정성령)

팀 원본 README에 적힌 담당 범위를, 본인 작업 기록(개인 저장소 `Ryeong-j/jerk5_streamlit`, 작업 파일·문서)으로 확인한 내용만 적었습니다.

- **통합 추론 파이프라인 오케스트레이션**
  - 팀원별로 따로 개발된 스켈레톤 추출, 바벨 추적, 19-node 정합, STGCN++ 5-fold 판정을 영상 1개 단위로 한 번에 실행하는 `run_pipeline`을 만들었습니다.
  - 단계별 진행 상황은 `StageEvent` 콜백으로 UI에 전달하고, 결과는 `result` dict 하나로 돌려주도록 설계했습니다.
  - 이 구조는 나중에 스켈레톤 백엔드를 NLF로 바꾼 최종 [`app/pipeline/orchestrate.py`](app/pipeline/orchestrate.py)에서도 그대로 쓰입니다.
- **Streamlit 웹 서비스 (백엔드·프론트엔드)**
  - 영상 업로드, 종목·성별·연령대·체급 입력, 판정 카드(성공/실패 + 확률), 오버레이 영상 재생·다운로드까지 이어지는 첫 앱을 구현했습니다.
  - 분석 작업마다 산출물을 `storage/job_<timestamp>_<id>/`에 모아 두는 구조도 만들었습니다.
- **외부 공개용 고정 URL 배포**
  - 실행할 때마다 바뀌는 Cloudflare quick tunnel 주소를 Cloudflare KV에 기록하고, Cloudflare Pages Function이 그 주소로 프록시하는 고정 URL 구조를 만들었습니다([`app/cloudflare-proxy/`](app/cloudflare-proxy), [`app/start-tunnel.ps1`](app/start-tunnel.ps1)).
- **스켈레톤–바벨 좌표계 정합**
  - 2D 픽셀 좌표인 바벨과 3D 정규화 좌표인 스켈레톤을 같은 좌표계로 맞추는 작업을 맡았습니다.
  - 관절 정의(COCO-17 / H36M-17)와 좌표계(픽셀 / 정규화)의 변환 흐름을 정리했습니다.
  - 초기 버전으로 Umeyama 닮음변환과 Savitzky-Golay 평활화를 쓰는 정합 모듈을 구현해 19-node 텐서를 만들었습니다.
  - 이 저장소의 `merge_19node/`는 이후 어깨 너비 기반 scale 방식으로 바뀐 최종본입니다(한*범 구현).
- **YOLO 기반 바벨 검출 초기 구현·검토**
  - 프로젝트 초기에 Roboflow 공개 바벨 데이터셋 2종을 합쳐 YOLO를 fine-tune하는 등 검출 방식을 검토했습니다.
  - 최종 4단계 바벨 파이프라인(`barbell/`)은 한*별 팀원이 구현했습니다.

## 폴더 구조

```
.
├── skeleton/            영상 → NLF single-forward로 H36M-17 3D 스켈레톤 추출
├── barbell/             영상 → YOLO + CoTracker3 4단계로 바벨 원판 중심 L/R 궤적 추출
├── merge_19node/        스켈레톤 17 + 바벨 2 → 19-node 병합 (바벨 px → root-relative m)
├── action_recognition/  STGCN++ — HiCLR SSL 사전학습 + 5-fold fine-tune·평가
├── service/mesh_gs_poc/ SMPL-X 정점 → gsplat 정면·측면 홀로그램 렌더
├── app/                 Streamlit 통합 데모 (pipeline/ 오케스트레이션, cloudflare-proxy/ 고정 URL)
├── docs/                실험 리포트 · 데이터 카드 · 참고문헌 · 데모 이미지
├── environment-jerk5.yml          학습용 conda 환경
└── environment-jerk5-service.yml  서비스용 conda 환경
```

폴더별 상세 사용법은 각 폴더의 README(`skeleton/README.md`, `barbell/README.md`, `app/README.md` 등)에 있습니다.

## 실행 방법

### 환경

학습과 서비스는 CUDA·torch 버전이 달라 conda 환경을 둘로 나눕니다(Windows + NVIDIA GPU 기준).

```powershell
conda env create -f environment-jerk5.yml          # 학습: skeleton · barbell · merge_19node · action_recognition
conda env create -f environment-jerk5-service.yml  # 서비스: app · service
```

### 모델 · 데이터

모델 가중치와 데이터는 저장소에 넣지 않고 Google Drive로 배포합니다.

- **STGCN++ 체크포인트** (SSL backbone + fold0–4 × 2종목): [Google Drive](https://drive.google.com/drive/folders/1A3zTQHN2dGnm4DbRhvIx_mIdeCzJ2q3r?usp=sharing) — 구성은 폴더 안 `MANIFEST.txt` 참고
- **좌표 데이터셋** (NLF 스켈레톤·19-node·바벨 CSV·메타, 영상 미포함): [Google Drive](https://drive.google.com/drive/folders/1FO6Y-UCeUr7Kx4eJJA37jzEssROxc2Ht?usp=sharing) — 상세는 [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- **바벨 YOLO 가중치** `5data_best.pt`: [`barbell/README.md`](barbell/README.md)의 링크
- **NLF** `nlf_l_multi_0.3.2.torchscript`: [isarandi/nlf](https://github.com/isarandi/nlf)에서 받습니다(가중치 비상업 라이선스).

좌표 데이터셋에 스켈레톤·바벨 좌표가 들어 있어, STGCN++ 학습·판정 재현에는 NLF/YOLO 가중치가 필요 없습니다. 새 영상을 처음부터 처리할 때만 필요합니다.

### 데모 앱 실행

```powershell
cd app
conda activate jerk5-service
copy .env.example .env                                 # GEMINI_API_KEY 등 값은 직접 채움
copy pipeline\prompts.example.py pipeline\prompts.py   # LLM 프롬프트(원본은 비공개)
streamlit run app.py --server.port 8502                # http://localhost:8502
```

- 첫 접속 때 NLF 워밍업에 1~3분이 걸리고, 이후에는 모델이 메모리에 올라간 상태로 분석합니다.
- `GEMINI_API_KEY`가 없으면 AI 브리핑만 빠지고 판정은 그대로 동작합니다.

| 환경변수 | 용도 |
|---|---|
| `GEMINI_API_KEY`, `GEMINI_MODEL_NAME` | Gemini 브리핑 키 · 모델 이름(선택) |
| `JERK5_NLF_CKPT`, `JERK5_BARBELL_CKPT` | NLF · YOLO 가중치 경로 (미설정 시 `checkpoints/`, `barbell/` 기본 경로) |
| `JERK5_GCN_CKPT_SNATCH`, `JERK5_GCN_CKPT_CJ` | 종목별 STGCN++ 5-fold 체크포인트 폴더 |
| `JERK5_WARMUP_CLIPS` | NLF 워밍업용 클립 glob (선택) |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `TUNNEL_KV_NAMESPACE_ID`, `PAGES_PROJECT_NAME` | `start-tunnel.ps1` 고정 URL 배포용 (선택) |

### 학습 재현

```bash
cd action_recognition
export JERK5_DATA_ROOT=<좌표 데이터셋 경로>   # 선택: JERK5_RUNS_DIR, WANDB_API_KEY
bash auto_nlf_ssl_ft.sh     # HiCLR SSL 사전학습 → fine-tune
bash auto_nlf_ft_ramp.sh    # 최종 설정(elbow_amplify_ramp) fine-tune
```

영상에서 직접 추출하려면 `skeleton/` → `barbell/` → `merge_19node/` 순서로 19-node 데이터를 만든 뒤 학습합니다.

## 팀 & 크레딧

**Team Jerk5** — 상명대학교 빅데이터융합전공

| 이름 | 담당 (원본 README 기준) |
|---|---|
| 한*범 (팀장) | NLF 기반 3D 스켈레톤 추출 파이프라인, 19-node 정합·좌표 보정(px→m scale), HiCLR SSL + STGCN++ 5-fold 학습, backbone·feature ablation, SMPL-X 3D 메시 뷰어 |
| 김*식 | 경기 영상 메타데이터·PostgreSQL DB, GCS 저장 구조, 실패 클립 조회·Gemini API 연동, IWF 규정 기반 프롬프트·실패 원인 JSON |
| **정성령** | YOLO 바벨 검출 초기 구현·검토, 스켈레톤·바벨 좌표계 정합, 통합 추론 파이프라인 오케스트레이션, Streamlit 웹 서비스·Cloudflare 고정 URL 배포 |
| 정*민 | 영상 데이터 수집, YOLO 바벨 검출 프로토타입, 실패 원인 규칙 기반 접근 검토, LLM 실패 원인 JSON→자연어 변환 |
| 한*별 | 원판 데이터셋 구축·전처리, YOLO 버전·크기별 학습 비교, Grounding DINO + YOLO + CoTracker3 원판 중심 추론 파이프라인 |

- **원본 저장소**: [TeamJerk5/Jerk5](https://github.com/TeamJerk5/Jerk5). 이 저장소는 원본을 포트폴리오용으로 정리한 것이며.
- **라이선스**: 코드는 [MIT](LICENSE) (Copyright (c) 2026 Team Jerk5). NLF(가중치 비상업), SMPL-X, YOLO(AGPL-3.0), CoTracker3 등 외부 모델은 각자의 라이선스를 따릅니다.
- **데이터**: 대한역도연맹(KWF) 공개 경기 영상에서 추출한 좌표 파생물이며, 비영리 연구·교육 목적에 한해 사용합니다. 클립은 익명 ID로 관리합니다([`docs/DATA_CARD.md`](docs/DATA_CARD.md)).
- **참고문헌**: [`docs/REFERENCES.md`](docs/REFERENCES.md)
