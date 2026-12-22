<h1 align="center">Jerk5 — 역도 AI 보조 심판</h1>

<p align="center">3D 스켈레톤과 바벨 궤적으로 역도 성공·실패를 판정하는 웹 서비스</p>

<p align="center">
  <img src="docs/images/overview.svg" alt="Jerk5 전체 구조" width="880">
</p>

| 수상 | 기간 | 인원 | 구분 |
|:---:|:---:|:---:|:---:|
| 🏆 상명대 캡스톤디자인 경진대회 대상 | 2026.03 ~ 2026.06 | 5명 | 빅데이터융합전공 캡스톤디자인 |

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [시스템 구조](#2-시스템-구조)
3. [핵심 기능 상세](#3-핵심-기능-상세)
4. [담당 역할](#4-담당-역할)
5. [기술 스택](#5-기술-스택)
6. [인프라](#6-인프라)
7. [프로젝트 구조](#7-프로젝트-구조)
8. [실행 방법](#8-실행-방법)
9. [성과](#9-성과)

---

## 1. 프로젝트 개요

- [목차로 돌아가기](#목차)

역도 인상·용상은 심판 3명이 짧은 순간을 육안으로 보고 성공·실패를 판정합니다. 팔을 끝까지 펴 고정하는 lockout, 고정 중 팔꿈치를 다시 펴 미는 press-out 같은 미세한 동작에서는 판정이 자주 엇갈립니다.

| 문제 | 설명 |
|---|---|
| 판정 불일치 | 미세한 동작에서는 숙련된 심판끼리도 판정이 엇갈립니다. |
| 이의 제기의 어려움 | 판정이 번복될 때 선수가 이의를 제기할 수단이 제한적입니다. |
| 관절만 보는 분석 | 관절만 추정하는 기존 방식은 바벨의 움직임을 보지 못합니다. |
| 설명 없는 결과 | 성공·실패만 낼 뿐 어떤 규정을 어겼는지 설명하지 못합니다. |

Jerk5는 경기 영상에서 3D 스켈레톤 17점과 바벨 원판 중심 2점을 **19-node 그래프** 하나로 합쳐 STGCN++로 판정합니다. 판정 뒤에는 Gemini가 IWF 규정을 근거로 실패 원인이나 자세 코칭을 덧붙입니다. 사람 심판을 대신하지 않고, 판정 근거를 보여 주는 보조 도구를 목표로 합니다.

학습 데이터는 대한역도연맹 제106회 전국체육대회 공개 경기 영상에서 시도 단위로 직접 자른 **1,844개 클립**(인상 940, 용상 904)입니다. 심판 3명 중 흰 불이 2개 이상이면 성공으로 라벨링했습니다.

### 팀 구성

| 이름 | 담당 |
|---|---|
| 정성령 (본인) | 통합 추론 파이프라인 오케스트레이션, Streamlit 웹 서비스<br>Cloudflare 고정 URL 배포, 좌표계 정합(초기판), YOLO 바벨 검출 검토 |
| 한*범 (팀장) | NLF 3D 스켈레톤 추출, 19-node 정합·좌표 보정, SMPL-X 3D 메시 뷰어<br>HiCLR SSL + STGCN++ 5-fold 학습, backbone·feature 비교 실험 |
| 김*식 | 경기 영상 메타데이터·PostgreSQL DB, GCS 저장 구조<br>실패 클립 조회·Gemini API 연동, IWF 규정 기반 프롬프트 |
| 정*민 | 영상 데이터 수집, YOLO 바벨 검출 프로토타입<br>실패 원인 규칙 기반 접근 검토, 실패 원인 JSON의 자연어 변환 |
| 한*별 | 원판 데이터셋 구축·전처리, YOLO 버전·크기별 학습 비교<br>Grounding DINO + YOLO + CoTracker3 원판 중심 추론 파이프라인 |

원본 저장소는 [TeamJerk5/Jerk5](https://github.com/TeamJerk5/Jerk5)입니다. 이 저장소는 원본을 포트폴리오용으로 정리하고, 정성령의 초기 작업 코드를 [`prototype/`](prototype)에 더한 것입니다.

---

## 2. 시스템 구조

- [목차로 돌아가기](#목차)

웹 앱이 영상을 받으면 통합 파이프라인 `run_pipeline`이 아래 단계를 차례로 실행하고, 결과를 `result` 하나로 돌려줍니다. 단계마다 진행 상황을 화면에 알리고, 산출물은 분석 작업별 폴더 `storage/<job_id>/`에 모읍니다.

| 단계 | 처리 | 사용 기술 |
|---|---|---|
| 1. 영상 불러오기 | 프레임을 한 번만 디코딩해 다음 단계가 함께 씁니다. | OpenCV |
| 2. 3D 스켈레톤 | 한 번의 추론으로 2D·3D 관절을 함께 추정합니다. | NLF |
| 3. 바벨 추적 | YOLO로 원판을 찾고 CoTracker3로 앞뒤 프레임을 추적합니다. | YOLO26m, CoTracker3 |
| 4. 19-node 정합 | 바벨 픽셀 좌표를 손목 기준 미터 좌표로 옮깁니다. | NumPy |
| 5. 판정 | STGCN++ 5개 fold의 확률을 soft-voting으로 합칩니다. | STGCN++ |
| 6. 분석 영상 | 스켈레톤과 바벨을 그린 오버레이 영상을 만듭니다. | OpenCV |
| 심화 분석 | 요청하면 3D 메시와 Gemini 브리핑을 만듭니다. | gsplat, Gemini API |

- **스켈레톤** ([`skeleton/`](skeleton)): 이전 v7 파이프라인(RTMDet + ViTPose → MotionAGFormer)은 2D→3D 변환에서 손목 깊이(z)가 압축됐습니다. NLF는 같은 선수의 성공·실패 비교에서 손목 z 범위를 약 2–3배 크게 보존합니다.
- **바벨** ([`barbell/`](barbell)): 공개 원판 데이터셋 5종으로 미세조정한 YOLO26m만으로는 빠른 움직임, 모션 블러, 가려짐에서 원판을 자주 놓쳐 CoTracker3 point tracking을 더했습니다.
- **정합** ([`merge_19node/`](merge_19node)): 어깨 너비로 구한 m/px 배율로 바벨을 옮기고, 깊이는 손목 z를 씁니다(바벨을 손과 같은 깊이로 가정). 카메라 시점의 좌우는 선수 시점으로 뒤집습니다.
- **판정** ([`action_recognition/`](action_recognition)): 19-node xyz 좌표 3채널에, 팔꿈치 각도를 lockout 판정 구간(140–170°)에서 선형 증폭한 채널(`elbow_amplify_ramp`)을 더해 5채널로 입력합니다.

---

## 3. 핵심 기능 상세

- [목차로 돌아가기](#목차)

데모 화면의 입력 영상은 IWF 공식 방송(YouTube) 프레임이며 저작권은 IWF에 있습니다. 비영리 연구·교육 목적의 시연입니다.

### 1. 메인 화면과 촬영 가이드

첫 화면에서 지원 종목, 권장 영상, 예상 분석 시간을 보여 줍니다. 정면 고정 카메라, 1080p 60fps 권장 같은 촬영 가이드라인도 함께 안내합니다.

<p align="center"><img src="docs/images/demo0.png" alt="메인 화면과 촬영 가이드" width="760"></p>

### 2. 업로드와 구간 자르기

mp4·mov·mkv·webm 영상을 올리고, 프레임 띠 위 손잡이를 끌어 분석 구간을 자릅니다. 종목, 시도 무게, 성별, 연령대, 체급, 메모를 함께 입력합니다.

<p align="center"><img src="docs/images/demo1.png" alt="업로드·구간 자르기·경기 정보 입력" width="760"></p>

### 3. 판정과 시각화

5개 fold 모델의 확률을 soft-voting으로 합쳐 성공·실패와 모델 확신도를 보여 줍니다. 스켈레톤·바벨을 겹친 오버레이 영상과 바벨 높이·수직 속도 그래프를 함께 제공합니다.

<p align="center"><img src="docs/images/demo2.png" alt="판정 결과·오버레이 영상·바벨 궤적" width="760"></p>

### 4. AI 브리핑

실패로 판정되면 Gemini가 IWF 규정 조항을 근거로 실패 구간과 원인을 정리합니다. 성공이면 잘된 점, 개선점, 훈련 드릴을 제안합니다. 원본 영상을 그대로 입력하고 JSON 구조로 답을 받으며, 판정 자체는 바꾸지 않습니다.

<p align="center"><img src="docs/images/demo4.png" alt="Gemini AI 브리핑" width="760"></p>

### 5. 3D 메시 홀로그램

NLF가 함께 내는 SMPL-X 정점 10,475개를 gsplat(3D Gaussian Splatting)으로 렌더해 정면·측면 홀로그램 영상으로 보여 줍니다. 보기용 시각화이며 판정에는 쓰지 않습니다.

<p align="center"><img src="docs/images/demo5.png" alt="SMPL-X 3D 메시 정면·측면" width="600"></p>

---

## 4. 담당 역할

- [목차로 돌아가기](#목차)

팀 원본 README에 적힌 담당 범위 중 코드와 작업 기록으로 확인되는 내용만 적었습니다. 초기 코드는 [`prototype/`](prototype)에 모았습니다.

### 1. 통합 추론 파이프라인 오케스트레이션

스켈레톤 추출, 바벨 추적, 19-node 정합, STGCN++ 판정은 팀원별로 따로 개발됐습니다. 이를 영상 1개 단위로 한 번에 실행하는 `run_pipeline`을 만들었습니다.

- 단계마다 `StageEvent`(start·progress·done)로 진행 상황을 화면에 알리고, 결과는 `result` dict와 `result.json`으로 돌려줍니다.
- 팀 바벨 파이프라인은 코드를 고치지 않고 서브프로세스로 실행합니다. 실패하면 로그 마지막 40줄을 화면에 보여 줍니다.
- STGCN++ 5개 fold를 하나씩 올려 softmax 확률을 평균하고, fold마다 GPU 메모리를 비웁니다.
- 이 계약은 스켈레톤 백엔드를 NLF로 바꾼 최종 [`app/pipeline/orchestrate.py`](app/pipeline/orchestrate.py)에서도 그대로 쓰입니다.

초기판: [`prototype/streamlit-app/pipeline/`](prototype/streamlit-app/pipeline)

### 2. Streamlit 웹 서비스

- 첫 앱에서 촬영 가이드, 업로드, 경기 정보 입력, 판정 카드, 오버레이 재생·다운로드, fold별 확률과 단계별 소요 시간 표를 만들었습니다.
- 분석마다 입력 영상, 중간 산출물, `result.json`을 `storage/job_<timestamp>_<id>/`에 모으는 구조를 만들었습니다.
- 최종 앱 [`app/app.py`](app/app.py)는 이 화면 흐름과 저장 구조를 이어받아 확장한 것입니다.

초기판: [`prototype/streamlit-app/app.py`](prototype/streamlit-app/app.py)

### 3. Cloudflare 고정 URL 배포

로컬 GPU 서버의 Streamlit을 공인 IP나 포트 개방 없이 외부에 공개했습니다. quick tunnel 주소는 실행할 때마다 바뀌어서, 새 주소를 KV에 기록하고 고정 주소의 Pages Function이 그 주소로 프록시하게 했습니다.

<p align="center"><img src="docs/images/deployment.svg" alt="서비스 배포 구조" width="760"></p>

- [`start-tunnel.ps1`](app/start-tunnel.ps1) 한 번으로 Streamlit 기동, 터널 상태 확인, KV 갱신, 고정 주소 점검을 합니다. 이미 정상이면 재시작하지 않습니다.
- WebSocket 요청을 그대로 넘기면 trycloudflare 쪽에서 403이 났습니다. 필요한 헤더만 담아 요청을 다시 만들어 해결했습니다.
- 협상된 subprotocol을 돌려주지 않으면 연결은 되지만 화면이 비었습니다. 응답 헤더에 그대로 실어 세션이 열리게 했습니다.

코드: [`app/cloudflare-proxy/`](app/cloudflare-proxy)

### 4. 스켈레톤–바벨 좌표계 정합 (초기판)

바벨은 2D 픽셀 좌표, 스켈레톤은 정규화된 3D 좌표라 그대로는 한 그래프에 넣을 수 없습니다. 둘을 같은 좌표계로 맞추는 첫 버전을 만들었습니다.

- 매 프레임 스켈레톤과 2D 관절 17쌍으로 닮음변환을 Umeyama 방법으로 구하고, Savitzky-Golay 필터로 시간축을 평활화했습니다.
- 이 변환을 바벨 픽셀 좌표에 거꾸로 적용하고, 깊이는 같은 쪽 손목 z를 썼습니다.
- 바벨이 강체라는 점을 이용해 두 원판 사이 거리의 변동계수를 품질 지표로 남겼습니다. Colab 실행 기록에 남은 204개 클립은 모두 프레임별 정합 성공률이 100%였습니다.
- mmpose 없이 CPU·Colab에서도 돌도록 2D 관절 추출을 YOLOv8-Pose로 바꾼 버전과, GCS를 마운트해 클립을 일괄 처리하는 노트북을 만들었습니다.
- 최종 [`merge_19node/`](merge_19node)는 이 단계를 어깨 너비 기반 배율 방식으로 바꾼 버전입니다(한\*범 구현).

초기판: [`prototype/coordinate-alignment/`](prototype/coordinate-alignment)

### 5. YOLO 바벨 검출 초기 검토

- YOLO-World 제로샷 검출, Canny·Hough 직선 검출, Roboflow 공개 바벨 데이터셋 2종을 합친 YOLOv8s 미세조정을 비교했습니다.
- 앱의 첫 바벨 단계로 YOLO26 프레임별 검출과 좌우 원판 배정을 만들었습니다. 이후 한\*별이 만든 YOLO + CoTracker3 4단계 파이프라인을 서브프로세스로 붙여 교체했습니다.

초기판: [`prototype/barbell-detection/`](prototype/barbell-detection)

---

## 5. 기술 스택

- [목차로 돌아가기](#목차)

| 분류 | 기술 | 용도 |
|---|---|---|
| 3D 자세 추정 | NLF (`nlf_l_multi` v0.3.2) | 2D·3D 관절, SMPL-X 정점 |
| 바벨 검출·추적 | YOLO26m, CoTracker3 Offline | 원판 검출과 궤적 추적 |
| 동작 분류 | STGCN++ (mmaction2 1.2.0), HiCLR | 성공·실패 판정, SSL 사전학습 |
| AI 브리핑 | Gemini API (`gemini-3.5-flash`) | IWF 규정 기반 원인 분석·코칭 |
| 3D 메시 | SMPL-X, gsplat 1.5.3 | 정면·측면 홀로그램 렌더 |
| 웹 | Streamlit 1.50 | 업로드·판정·결과 화면 |
| 배포 | Cloudflare Tunnel, Pages Functions, KV | 고정 URL 외부 공개 |
| 실험 관리 | Weights & Biases | 실험 기록·비교 |
| 환경 | Python 3.9, conda 환경 2개 | 학습·서비스의 CUDA·torch 버전 분리 |

---

## 6. 인프라

- [목차로 돌아가기](#목차)

| 자원 | 설정 | 왜 이렇게 썼나 |
|---|---|---|
| GCS | 경기 영상·스켈레톤·바벨 CSV 저장 | 대용량 영상을 팀이 한곳에서 공유 |
| PostgreSQL | 경기 영상 메타데이터 DB | 실패 클립 조회 |
| Colab + gcsfuse | GCS 마운트, 클립별 일괄 정합 | 다운로드 없이 처리, 중단돼도 이어서 실행 |
| 서비스 GPU | RTX 4000 Ada 20GB, NLF 모델 상주 | 분석마다 모델을 새로 띄우지 않아 약 5배 빠름 |
| Cloudflare | Tunnel + Pages Functions + KV | 공인 IP·포트 개방 없이 HTTPS 고정 주소 |
| W&B | 560 runs, 누적 약 89 GPU 시간 | 12개 프로젝트로 실험 비교 |
| Google Drive | 체크포인트·좌표 데이터셋 배포 | GitHub 100MB 파일 제한을 넘는 파일 공유 |

- 정합 일괄 처리는 1,800여 개 클립에 15–20시간이 걸려 Colab 12시간 한도를 넘었습니다. 그래서 결과를 클립마다 GCS에 바로 올리고, 다시 실행하면 처리 안 된 클립부터 이어서 하도록 만들었습니다.
- 학습 실험은 Colab Pro+(A100 40GB), RunPod(A100 80GB, RTX 3090), 로컬(RTX 4000 Ada, RTX 4090)에 나눠 돌렸습니다. GCN 실험에 약 48시간, 스켈레톤 추출에 약 40시간이 들었습니다.
- 협업에는 Notion, GitHub, Google Drive, Discord를 썼습니다.

---

## 7. 프로젝트 구조

- [목차로 돌아가기](#목차)

```
.
├── skeleton/            영상 → NLF single-forward로 H36M-17 3D 스켈레톤 추출
├── barbell/             영상 → YOLO + CoTracker3 4단계로 바벨 원판 중심 좌우 궤적 추출
├── merge_19node/        스켈레톤 17 + 바벨 2 → 19-node 병합 (바벨 px → root-relative m)
├── action_recognition/  STGCN++ — HiCLR SSL 사전학습 + 5-fold 학습·평가
├── service/mesh_gs_poc/ SMPL-X 정점 → gsplat 정면·측면 홀로그램 렌더
├── app/                 Streamlit 서비스 (pipeline/ 오케스트레이션, cloudflare-proxy/ 고정 URL)
├── prototype/           정성령 초기 작업 (첫 Streamlit 앱, 좌표계 정합 초기판, 바벨 검출 검토)
├── docs/                실험 보고서 · 데이터 카드 · 참고문헌 · 데모 이미지 · 구조도
├── environment-jerk5.yml          학습용 conda 환경
└── environment-jerk5-service.yml  서비스용 conda 환경
```

폴더별 사용법은 각 폴더의 README(`skeleton/README.md`, `barbell/README.md`, `app/README.md` 등)에 있습니다.

---

## 8. 실행 방법

- [목차로 돌아가기](#목차)

### 환경

학습과 서비스는 CUDA·torch 버전이 달라 conda 환경을 둘로 나눕니다(Windows + NVIDIA GPU 기준). 학습 환경은 `torch 2.1.2+cu118`, 서비스 환경은 `torch 2.6.0+cu124`를 씁니다.

```powershell
conda env create -f environment-jerk5.yml          # 학습: skeleton · barbell · merge_19node · action_recognition
conda env create -f environment-jerk5-service.yml  # 서비스: app · service
```

### 모델 · 데이터

모델 가중치와 데이터는 저장소에 넣지 않고 Google Drive로 배포합니다.

- STGCN++ 체크포인트(SSL backbone + fold0–4 × 2종목): [Google Drive](https://drive.google.com/drive/folders/1A3zTQHN2dGnm4DbRhvIx_mIdeCzJ2q3r?usp=sharing), 구성은 폴더 안 `MANIFEST.txt` 참고
- 좌표 데이터셋(NLF 스켈레톤·19-node·바벨 CSV·메타, 영상 미포함): [Google Drive](https://drive.google.com/drive/folders/1FO6Y-UCeUr7Kx4eJJA37jzEssROxc2Ht?usp=sharing), 상세는 [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- 바벨 YOLO 가중치 `5data_best.pt`: [`barbell/README.md`](barbell/README.md)의 링크
- NLF `nlf_l_multi_0.3.2.torchscript`: [isarandi/nlf](https://github.com/isarandi/nlf) (가중치 비상업 라이선스)

좌표 데이터셋에 스켈레톤·바벨 좌표가 들어 있어, STGCN++ 학습·판정 재현에는 NLF·YOLO 가중치가 필요 없습니다. 새 영상을 처음부터 처리할 때만 필요합니다.

### 데모 앱

```powershell
cd app
conda activate jerk5-service
copy .env.example .env                                 # GEMINI_API_KEY 등 값은 직접 채움
copy pipeline\prompts.example.py pipeline\prompts.py   # LLM 프롬프트(원본은 비공개)
streamlit run app.py --server.port 8502                # http://localhost:8502
```

- 첫 접속 때 NLF 워밍업에 1–3분이 걸리고, 이후에는 모델이 메모리에 올라간 상태로 분석합니다.
- `GEMINI_API_KEY`가 없으면 AI 브리핑만 빠지고 판정은 그대로 동작합니다.

| 환경변수 | 용도 |
|---|---|
| `GEMINI_API_KEY`<br>`GEMINI_MODEL_NAME` | Gemini 브리핑 키, 모델 이름(선택) |
| `JERK5_NLF_CKPT`<br>`JERK5_BARBELL_CKPT` | NLF·YOLO 가중치 경로<br>(미설정 시 `checkpoints/`, `barbell/` 기본 경로) |
| `JERK5_GCN_CKPT_SNATCH`<br>`JERK5_GCN_CKPT_CJ` | 종목별 STGCN++ 5-fold 체크포인트 폴더 |
| `JERK5_WARMUP_CLIPS` | NLF 워밍업용 클립 glob (선택) |
| `CLOUDFLARE_API_TOKEN`<br>`CLOUDFLARE_ACCOUNT_ID`<br>`TUNNEL_KV_NAMESPACE_ID`<br>`PAGES_PROJECT_NAME` | `start-tunnel.ps1` 고정 URL 배포용 (선택) |

### 학습 재현

```bash
cd action_recognition
export JERK5_DATA_ROOT=<좌표 데이터셋 경로>   # 선택: JERK5_RUNS_DIR, WANDB_API_KEY
bash auto_nlf_ssl_ft.sh     # HiCLR SSL 사전학습 → fine-tune
bash auto_nlf_ft_ramp.sh    # 최종 설정(elbow_amplify_ramp) fine-tune
```

영상에서 직접 추출하려면 `skeleton/` → `barbell/` → `merge_19node/` 순서로 19-node 데이터를 만든 뒤 학습합니다.

---

## 9. 성과

- [목차로 돌아가기](#목차)

상명대학교 캡스톤디자인 경진대회에서 **대상**을 받았습니다.

최종 모델(STGCN++ SSL fine-tune, 19-node, C=5)의 5-fold stratified CV test 성능입니다. 실패를 놓치지 않는 것이 판정의 핵심이라 실패 재현율 recall(fail)을 우선 지표로 삼았습니다.

| 종목 | 기준 | accuracy | macro-F1 | AUC | recall(fail) |
|---|---|:---:|:---:|:---:|:---:|
| 인상 (T=333) | 평균 ± 표준편차 | 0.964 ± 0.017 | 0.961 ± 0.019 | 0.971 ± 0.024 | 0.914 ± 0.048 |
| | 최고 fold | 0.984 | 0.983 | 0.988 | 0.973 |
| 용상 (T=666) | 평균 ± 표준편차 | 0.925 ± 0.036 | 0.918 ± 0.039 | 0.949 ± 0.021 | 0.853 ± 0.048 |
| | 최고 fold | 0.956 | 0.952 | 0.971 | 0.899 |

실험에서 확인한 것 (상세: [`docs/EXPERIMENTS_REPORT.md`](docs/EXPERIMENTS_REPORT.md))

- **backbone 5종 비교**: 데이터가 작아 복잡한 모델일수록 과적합이 심했습니다(용상 fold0 train–valid loss 차이 BlockGCN +0.42, STGCN++ +0.26). SSL 사전학습 뒤에는 backbone 간 성능이 비슷해져, 가볍고 채널 확장이 쉬운 STGCN++를 골랐습니다.
- **바벨 노드 추가(17→19)**: 같은 조건(C=3)에서 최고 fold의 recall(fail)이 인상 0.960→0.987, 용상 0.884→0.913으로 올랐습니다.
- **팔꿈치 각도 채널**: 17-node 실험에서 인상 accuracy가 0.958→0.967로 올라, 최종 모델은 C=5 입력으로 통일했습니다.
- **운영**: 서비스에서 GCN 판정 단계는 warm 상태에서 1.1초 걸립니다.

### 출처와 라이선스

- 코드는 [MIT](LICENSE) (Copyright (c) 2026 Team Jerk5)입니다. NLF(가중치 비상업), SMPL-X, YOLO(AGPL-3.0), CoTracker3 등 외부 모델은 각자의 라이선스를 따릅니다.
- 데이터는 대한역도연맹(KWF) 공개 경기 영상에서 추출한 좌표 파생물이며, 비영리 연구·교육 목적으로만 씁니다. 클립은 익명 ID로 관리합니다([`docs/DATA_CARD.md`](docs/DATA_CARD.md)).
- 참고문헌: [`docs/REFERENCES.md`](docs/REFERENCES.md)
