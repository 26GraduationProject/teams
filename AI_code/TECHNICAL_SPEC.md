# 피드 이미지 클러스터링 시스템 — 기술 명세서

## 개요

인포즈 피드 서비스의 이미지 데이터를 의미 기반으로 군집화하는 ML 파이프라인입니다.
OpenAI CLIP 모델로 이미지 임베딩을 추출하고, K-means 알고리즘으로 유사 이미지를 클러스터로 분류합니다.
학습된 중심점(centroid)을 저장해두고, 새 이미지가 들어올 때마다 코사인 거리 기반으로 실시간 클러스터 할당을 수행합니다.

---

## 프로젝트 폴더 구조

```
grade_project/
├── pipeline/                       # [필수] 운영 산출물 생성 (오프라인)
│   ├── paths.py                    # 산출물 경로 + 모델 목록(MODELS: feedAiModelId → 폴더/임베딩/학습 방식)
│   ├── extract_embeddings.py       # DB 전체 이미지 → 여러 모델 임베딩 (다운로드 1회, 체크포인트)
│   ├── embedders.py                # 임베딩 모델 래퍼 (OpenAI CLIP / SigLIP 2 / DINOv2)
│   ├── main.py                     # 학습 진입점: 임베딩 → K-means → 중심점 저장 (환경변수로 모델/방식 지정)
│   ├── clustering_factory.py       # L2 정규화 → PCA → K-means (HDBSCAN/DBSCAN 분기 포함)
│   ├── visualize_2d.py             # t-SNE 2D 시각화 (main.py에서 호출)
│   ├── user_cluster_affinity.py    # 유저별 top 3 클러스터 → user_cluster_affinity.json
│   └── upload_clusters.py          # result_*.json → DB feedAiModel/feedCluster (신규 등록 또는 교체)
│
├── inference/                      # [필수] 운영 서버에 배포되는 추론 모듈
│   └── cluster_inference.py        # 저장된 중심점 기반 클러스터 할당
│
├── utils/                          # [필수] 공용 유틸
│   ├── ImageHandler.py             # 이미지 다운로드 + 로컬 캐시
│   ├── Mysql.py                    # 비동기 MySQL 래퍼
│   └── clip_config.py              # CLIP 모델 설정
│
├── experiments/                    # [실험] 운영과 무관한 코드
│   ├── analysis/
│   │   ├── search_k.py             # 최적 K값 탐색 (MiniBatchKMeans)
│   │   ├── realtime_benchmark.py   # 실시간 추론 레이턴시 측정 (main.py에서 선택 호출)
│   │   └── benchmark.py            # 배치 벤치마크
│   ├── extract_features.py         # 로컬 폴더 이미지 CLIP 임베딩 추출
│   ├── cluster_service.py          # URL → 클러스터 ID end-to-end 서비스 레이어 (프로토타입)
│   ├── face/                       # 얼굴 임베딩 (미사용)
│   │   ├── face_config.py
│   │   └── face_embedding.py
│   └── server/                     # 실험용 독립 FastAPI 서버 (자체 utils/모델 복사본 포함)
│       ├── api_server.py
│       ├── cluster_inference.py
│       ├── utils/
│       └── models/
│           └── {feedAiModelId}/    # feedAiModelId = 1부터 시작하는 int (예: 1)
│               ├── centroids.npy
│               └── centroids_info.json
│
├── output/
│   ├── embeddings/{임베딩 모델}/          # 피드 이미지 임베딩 (같은 임베딩을 쓰는 모델끼리 공유)
│   │   └── saved_features_all.npz       # filenames, features, urls (최신 425,933개)
│   ├── model/                           # 학습 결과 — 폴더 번호 = DB feedAiModelId
│   │   ├── 1.ViT-L-14_PCA/              # 운영 중 (PCA 50D, 기존 방식)
│   │   │   ├── k100/ k500/ k1000/       # centroids.npy, centroids_info.json, result_KMeans_k{K}.json,
│   │   │   │                            # parameters.txt, (k500) user_cluster_affinity.json
│   │   │   └── legacy_202606_k500/      # 6월 운영본 (교체 전) + 당시 유저 선호 파일
│   │   ├── 2.ViT-L-14_noPCA/            # PCA 제거, 실시간과 동일 할당
│   │   ├── 3.SigLIP2/
│   │   └── 4.DINOv2/
│   ├── analysis/search_k/               # K값 탐색 그래프
│   ├── legacy/                          # 초기 실험 산출물 (ViT-B 5,000장 임베딩)
│   ├── logs/                            # 추출·학습 로그, 실행 스크립트, 배포 스크립트
│   ├── db_backup/                       # DB 교체 전 백업 CSV
│   └── viewer_thumbs/                   # 비교 뷰어 썸네일 캐시 (지워도 자동 재생성)
│
└── TECHNICAL_SPEC.md
```

---

## 시스템 아키텍처

### 훈련 파이프라인

```
[ MySQL DB ]
     ↓  feed.feedId, feed.image (JSON 이미지 URL 배열)
     ↓  aiohttp 비동기 다운로드 + 로컬 캐시
[ PIL.Image (RGB) ]
     ↓  clip.load("ViT-L/14") → preprocess → model.encode_image()
[ (N, 768) float32 numpy 배열 ]          ← saved_features_all.npz 에 저장
     ↓  sklearn.preprocessing.normalize (L2)      ← PCA 없음 (실시간과 같은 공간)
[ KMeans(n_clusters=500, n_init=10) ]
     ↓  labels (N,)
[ 클러스터별 정규화 벡터 평균 → 다시 L2 정규화 → centroids (500, 768) ]
     ↓  numpy.save → centroids.npy
     ↓  json.dump → centroids_info.json (clip_model, feedAiModelId 포함)
[ ClusterInference.assign() 으로 전체 재할당 ]   ← 운영 서버와 같은 코드
     ↓  최종 clusterId = 실시간 추론 결과와 동일
[ result_*.json (feedId, index, imageUrl, clusterId, distance, feedAiModelId) ]
     ↓  pipeline/upload_clusters.py --new | --replace N  --execute
[ DB feedAiModel (모델 등록) + feedCluster (feedId, clusterId, feedAiModelId) ]
```

### 실시간 추론 파이프라인

```
[ 이미지 URL ]
     ↓  aiohttp → PIL.Image
     ↓  CLIP preprocess → tensor (1, 3, 224, 224)
     ↓  model.encode_image() with torch.no_grad()
[ (768,) float32 벡터 ]
     ↓  sklearn.metrics.pairwise.cosine_distances(vector, centroids)
     ↓  argmin → closest centroid index
[ clusterId ]
```

### 유저 선호 클러스터 추론

```
[ 유저 행동 데이터 ]
  viewResult / commentResult / recommendResult / scrapResult
     ↓  clusterId별 count × weight 합산
     ↓  내림차순 정렬
[ 상위 N개 clusterId 반환 ]
```

---

## 임베딩 모델: OpenAI CLIP ViT-L/14

### 모델 개요

CLIP(Contrastive Language-Image Pre-Training)은 OpenAI가 4억 개의 이미지-텍스트 쌍으로 학습한 멀티모달 모델입니다.
이미지와 텍스트를 **동일한 임베딩 공간**에 투영하므로, 이미지 간 의미론적 유사도 계산에 적합합니다.

### ViT-L/14 아키텍처

| 항목 | 값 |
|------|----|
| 백본 | Vision Transformer Large (ViT-L) |
| 패치 크기 | 14 × 14 픽셀 |
| 입력 해상도 | 224 × 224 |
| 출력 차원 | **768** |
| 파라미터 수 | ~307M |

**처리 흐름**:
1. 입력 이미지를 224×224로 리사이즈 + 정규화 (`preprocess`)
2. 이미지를 14×14 패치로 분할 → 256개 패치 토큰
3. Transformer encoder (L=24, heads=16, d_model=1024) 통과
4. `[CLS]` 토큰의 출력을 projection layer에 통과 → 768차원 벡터

### 선택 이유

- `ViT-B/32`, `ViT-B/16` 대비 768차원으로 더 풍부한 의미 표현 가능
- 이미지의 스타일, 색감, 피사체, 구도 등 다차원 특성을 하나의 벡터로 압축
- `torch.no_grad()` 하에서 GPU 추론 ~4ms로 프로덕션 사용 가능

---

## 핵심 라이브러리

| 라이브러리 | 버전 | 용도 |
|-----------|------|------|
| `clip` (openai/CLIP) | — | ViT-L/14 모델 로드 및 이미지 임베딩 추출 |
| `torch` (PyTorch) | — | CLIP 모델 실행, CUDA 디바이스 관리, `no_grad` 추론 |
| `numpy` | — | 임베딩 배열 연산, `.npy`/`.npz` 저장·로드 |
| `scikit-learn` | — | KMeans, PCA, normalize, cosine_distances, MiniBatchKMeans, t-SNE |
| `hdbscan` | — | HDBSCAN 군집화 실험 |
| `Pillow` (PIL) | — | 이미지 파일 열기, RGB 변환 |
| `aiohttp` | — | 비동기 HTTP 이미지 다운로드 |
| `asyncio` | stdlib | 비동기 이벤트 루프 |
| `pymysql` | — | MySQL 비동기 쿼리 래퍼 |
| `fastapi` | — | REST API 서버 프레임워크, Pydantic 기반 타입 검증 |
| `pydantic` | — | 요청/응답 바디 모델 (`BaseModel`) |
| `uvicorn` | — | FastAPI ASGI 서버 |
| `python-dotenv` | — | `.env` 환경변수 로드 |

---

## 핵심 기술 스택 요약

| 분류 | 기술 | 비고 |
|------|------|------|
| 이미지 임베딩 | OpenAI CLIP (ViT-L/14) | 768차원, ~4ms/장 (GPU) |
| 군집화 | scikit-learn KMeans | K=500, n_init=10, random_state=42 |
| 군집화 (실험) | HDBSCAN / DBSCAN | 기각 — 아래 연구 과정 참고 |
| 차원 축소 (훈련) | scikit-learn PCA | 768D → 50D, 훈련 시에만 |
| 차원 축소 (시각화) | scikit-learn t-SNE | metric='cosine' |
| K 탐색 | MiniBatchKMeans | batch_size=4096, n_init=3 |
| 거리 척도 | cosine_distances | sklearn.metrics.pairwise |
| 비동기 I/O | asyncio + aiohttp | 이미지 다운로드 |
| DB | pymysql | 비동기 래퍼 |
| 딥러닝 런타임 | PyTorch + CUDA | torch.no_grad() 추론 |
| REST API | FastAPI + uvicorn | Pydantic 타입 검증 |

---

## 연구 과정

### 1단계: 알고리즘 탐색 — DBSCAN, HDBSCAN 실험 및 기각

초기에는 K값을 사전에 정하지 않아도 되는 밀도 기반 클러스터링을 검토했습니다.

**DBSCAN 기각 이유**

DBSCAN은 `eps`(이웃 반경) 파라미터에 결과가 극단적으로 민감합니다.
768차원 임베딩을 PCA로 50차원으로 축소하더라도, 코사인 거리 기반 고차원 공간에서 적절한 eps를 찾는 것이 사실상 불가능했습니다.

- eps가 너무 크면 → 전체 데이터가 1~2개 클러스터로 병합
- eps가 너무 작으면 → 대부분이 노이즈(-1)로 분류되어 의미 있는 군집 미생성

수십 차례 eps 탐색에도 안정적인 클러스터 구조를 얻지 못해 기각했습니다.

**HDBSCAN 기각 이유**

HDBSCAN은 eps 없이 계층적으로 밀도 구조를 탐색하므로 DBSCAN보다 강건합니다.
그러나 피드 이미지 데이터의 특성상 다음 문제가 발생했습니다.

- CLIP 고차원 임베딩은 공간 내에서 **연속적이고 균일하게 분포**되는 경향이 있어, 명확한 밀도 경계가 형성되지 않음
- 결과 클러스터 수가 실행마다 크게 달라져 예측 가능한 서비스 설계가 어려움
- 전체 384,761개 데이터 규모에서 노이즈 포인트가 과도하게 발생

서비스에서 사용하려면 클러스터 수가 고정되어야 하고 노이즈 포인트가 없어야 하기 때문에 기각했습니다.

**결론: K-means 채택**

K-means는 클러스터 수를 직접 지정하고, 모든 포인트가 반드시 하나의 클러스터에 할당되며, 중심점(centroid)을 파일로 저장해 추론 시 재사용할 수 있습니다.
서비스 요구사항(고정 클러스터 수, 노이즈 없음, 배포 간편성)에 가장 부합하여 채택했습니다.

---

### 2단계: K값 탐색

**수치 지표의 한계**

`search_k.py`로 K=50~1000 범위를 탐색한 결과, 실루엣 계수는 K=10 수준에서 가장 높은 수치를 보였습니다.
그러나 K=10으로 분류하면 클러스터당 약 4만 장이 할당되어 **의미 기반 세부 분류라는 목적을 상실**합니다.

이는 CLIP 768차원 고차원 임베딩의 특성(연속적·균일 분포)에 기인합니다.
K값을 늘려 군집을 세분화할수록 인접 군집 간 경계가 흐릿해져 실루엣 계수가 필연적으로 하락합니다.

| 지표 | 방향 | K=500 실측값 |
|------|------|------------|
| SSE (Inertia) | 낮을수록 좋음 | 43,186.2 |
| 실루엣 계수 | 1에 가까울수록 좋음 | -0.0013 |
| Davies-Bouldin | 0에 가까울수록 좋음 | 4.0496 |

> 실루엣 계수가 음수에 가까운 것은 고차원 임베딩의 구조적 특성이며, K=500이 "나쁜" 모델임을 의미하지 않습니다.

**정성적 평가(Qualitative Evaluation)로 전환**

수치 지표를 맹목적으로 따르는 대신, **동일 클러스터 내 이미지들의 시각·의미적 일관성을 직접 검증**하는 방식으로 전환했습니다.
130,000개 샘플 기준으로 K=300 / 500 / 700을 비교한 결과:

| K값 | 데이터 | 평가 |
|-----|--------|------|
| 300 | 130,000 | 군집이 지나치게 포괄적, 이질적 이미지 혼재 |
| **500** | **130,000** | **세분화와 의미론적 일관성의 최적 균형 → 채택** |
| 700 | 130,000 | 지나치게 세분화, 유사 클러스터 중복 증가 |

**최종 모델**: K=500으로 전체 384,761개 데이터 재훈련 (`KMeans_data=all_k=500`)

---

## 모듈별 상세 설명

### 1. [pipeline/main.py](pipeline/main.py) — 전체 파이프라인 진입점

**주요 파라미터**:

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `SAMPLE_SIZE` | `None` | DB 조회 레코드 수 (None = 전체) |
| `USE_SAVED_EMBEDDING` | `False` | 기존 임베딩 재사용 여부 |
| `METHOD` | `3` | 1=HDBSCAN, 2=DBSCAN, 3=K-means |
| `K_VALUES` | `[500]` | 비교할 K값 목록 |
| `USE_REALTIME_BENCHMARK` | `True` | 실시간 추론 벤치마크 실행 여부 |

**출력 JSON 결과 필드**: `feedId`, `index`, `clusterId`, `feedAiModelId` (int, 현재 `1`)

---

### 2. [pipeline/clustering_factory.py](pipeline/clustering_factory.py) — 군집화 팩토리

**전처리 파이프라인**:
```python
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

normalized = normalize(features, norm='l2')        # 코사인 유사도 효과 (모든 알고리즘)
reduced = PCA(n_components=50).fit_transform(normalized)  # HDBSCAN/DBSCAN만 적용
# K-means는 normalized(768D)에서 바로 학습
```

---

### 3. [inference/cluster_inference.py](inference/cluster_inference.py) — 실시간 추론 모듈

**핵심 로직**:
```python
from sklearn.metrics.pairwise import cosine_distances

# cosine_distances = 1 - cosine_similarity
# 값 범위: 0 (동일) ~ 2 (반대)
dists = cosine_distances(vector.reshape(1, -1), centroids)  # (1, K)
closest_idx = dists.argmin()
cluster_id = cluster_ids[closest_idx]
```

**로드 파일**:
- `centroids.npy`: shape `(500, 768)`, float32
- `centroids_info.json`: 클러스터 수, 차원, ID 목록

---

### 4. [experiments/analysis/search_k.py](experiments/analysis/search_k.py) — 최적 K값 탐색

**알고리즘**: `MiniBatchKMeans` (batch_size=4096, n_init=3)
— 전체 데이터를 한 번에 메모리에 올리지 않고 배치 단위로 학습하여 속도 최적화

**측정 지표**: Inertia / Silhouette Score (5,000개 샘플) / Davies-Bouldin Index

**기본 K값 범위**: `[50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 1000]`

**출력**: `output/search_k/search_k.png`

---

### 5. [experiments/analysis/realtime_benchmark.py](experiments/analysis/realtime_benchmark.py) — 실시간 추론 성능 측정

**실측 결과** (K=500, CUDA, ViT-L/14, 2026-06-05, `KMeans_data=all_k=500`):

| 단계 | 평균 (ms) | 표준편차 (ms) |
|------|-----------|--------------|
| CLIP 모델 초기화 | 2366.12 | — |
| 중심점 로드 | 0.83 | — |
| 이미지 다운로드 | 1915.07 | — |
| 전처리 | 7.52 | ±0.08 |
| 임베딩 추출 | 4.14 | ±0.16 |
| 클러스터 할당 | 1.03 | ±0.06 |
| **이미지 1장 전체** | **12.69** | **±0.30** |

> 처리량: **~78.8 이미지/초** (GPU 추론 기준, 이미지 다운로드 시간 미포함)

---

### 6. [pipeline/user_cluster_affinity.py](pipeline/user_cluster_affinity.py) — 유저별 클러스터 선호도 분석

DB 상호작용 데이터와 클러스터링 결과를 결합하여 유저별 top 3 클러스터를 추출합니다.

**상호작용 소스** (vote 제외):

| 행동 | 테이블 | 조건 |
|------|--------|------|
| view | `userFeedLog` | — |
| like | `feedRecommend` | — |
| comment | `feedComment` | `isDelete='false'` |
| scrap | `scrapBookList` + `scrapBook` JOIN | `type='feed'` |

**출력 포맷**:
```json
{
  "1234": {
    "clusters": [
      {"clusterId": 42, "view": 15, "like": 8, "comment": 3, "scrap": 5},
      {"clusterId": 108, "view": 10, "like": 5, "comment": 1, "scrap": 2},
      {"clusterId": 33,  "view": 7,  "like": 3, "comment": 0, "scrap": 1}
    ],
    "total": {"view": 32, "like": 16, "comment": 4, "scrap": 8}
  }
}
```

> `total`은 추출된 top 3 클러스터에서의 행동 카운트 합산입니다.

**활성 유저 필터**: `total` 합산 ≥ 10인 유저만 별도 추출 → `user_cluster_affinity_active.json`

---

### 7. [experiments/server/api_server.py](experiments/server/api_server.py) — 실험용 독립 FastAPI 서버

```bash
cd experiments/server && conda run -n grade_project python api_server.py
```

| 메서드 | 경로 | 설명 |
|--------|------|------|
| POST | `/assign` | `{"image_url": "...", "feedAiModelId": 1}` → `{"clusterId": 42, "feedAiModelId": 1}` |
| GET | `/health` | `{"loadedModels": [1], "ready": true}` |

---

## 프로덕션 배포 (studio-inpose_ai-server)

**배포 파일**:
```
studio-inpose_ai-server/
├── cluster_inference.py
├── aiData/
│   ├── model/
│   │   └── {feedAiModelId}/      # feedAiModelId = 1부터 시작하는 int
│   │       ├── centroids.npy     # (K, 768) — 교체 시 npy + json 둘 다 교체 후 서버 재시작
│   │       └── centroids_info.json
│   └── user_cluster_affinity.json  # 유저별 top 3 클러스터 데이터
└── routes/
    ├── feed.py    # GET  /feed/clusterId
    └── user.py    # POST /user/feed/clusterId, POST /user/recruit/clusterId
```

**globals.py 초기화**:
```python
import clip, torch, json
from cluster_inference import ClusterInference

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-L/14", device=device)   # 서버 시작 시 1회

clusterInferences: dict = {
    1: ClusterInference("aiData/model/1"),
    # 새 모델 추가 시 여기에 등록
}

with open("aiData/user_cluster_affinity.json", encoding="utf-8") as _f:
    userClusterAffinity: dict = json.load(_f)
```

---

### GET /feed/clusterId

이미지 URL과 feedAiModelId를 받아 클러스터 ID를 반환합니다.

```
GET /feed/clusterId?url={이미지URL}&feedAiModelId={int}
→ {"clusterId": 42, "feedAiModelId": 1}
```

**처리 흐름**:
```
match feedAiModelId              : 등록된 모델 선택 (없으면 404)
→ aiohttp → ImageHandler         : 이미지 다운로드 + 로컬 캐시
→ preprocess(image).unsqueeze(0) : (1, 3, 224, 224) tensor
→ model.encode_image()           : torch.no_grad(), GPU 추론 → (768,) vector
→ ClusterInference.assign()      : cosine_distances → argmin → clusterId
→ {"clusterId": int, "feedAiModelId": int}
```

---

### POST /user/feed/clusterId

피드 행동 데이터를 받아 선호 클러스터 ID 상위 3개를 반환합니다.

**Request Body**:
```json
{
  "viewResult":      [{"clusterId": 42, "count": 5}],
  "commentResult":   [{"clusterId": 42, "count": 2}],
  "recommendResult": [{"clusterId": 108, "count": 3}],
  "scrapResult":     [{"clusterId": 33,  "count": 1}]
}
```

**Response**: `[42, 108, 33]`

**가중치** (`user.py` 상수, 현재 모두 1.0):

| 상수 | 기본값 |
|------|--------|
| `FEED_W_VIEW` | 1.0 |
| `FEED_W_COMMENT` | 1.0 |
| `FEED_W_RECOMMEND` | 1.0 |
| `FEED_W_SCRAP` | 1.0 |
| `FEED_TOP_K` | 3 |

각 클러스터별 `count × weight` 합산 후 내림차순 정렬.

---

### POST /user/recruit/clusterId

구인 행동 데이터를 받아 선호 구인 클러스터 ID 상위 3개를 반환합니다.

**Request Body**:
```json
{
  "viewResult":  [{"clusterId": 42, "count": 10}],
  "applyResult": [{"clusterId": 42, "count": 2}],
  "scrapResult": [{"clusterId": 42, "count": 1}]
}
```

**Response**: `[42, 108, 33]`

**스코어링 로직**:

```
reaction_score = RECRUIT_W_APPLY × apply + RECRUIT_W_SCRAP × scrap
score = reaction_score + RECRUIT_W_VIEW × view   # RECRUIT_SCORE_MODE="sum"

threshold = avg_score × RECRUIT_N_MULTIPLIER
→ threshold 이상인 클러스터만 후보 → 상위 RECRUIT_TOP_K개 반환
```

- `RECRUIT_MIN_VIEWS = 5` 미만 클러스터는 후보에서 제외
- 반응(지원·스크랩)이 조회 대비 평균 이상인 클러스터를 선호로 판단

**가중치** (`user.py` 상수):

| 상수 | 값 | 의미 |
|------|----|------|
| `RECRUIT_W_APPLY` | 3.0 | 지원 가중치 |
| `RECRUIT_W_SCRAP` | 1.0 | 스크랩 가중치 |
| `RECRUIT_W_VIEW` | 0.3 | 조회 가중치 |
| `RECRUIT_MIN_VIEWS` | 5 | 최소 조회 수 |
| `RECRUIT_N_MULTIPLIER` | 1.5 | 선호 판단 threshold 배수 |
| `RECRUIT_TOP_K` | 3 | 반환 클러스터 수 |

**Pydantic 모델**:
```python
class ClusterCount(BaseModel):
    clusterId: int
    count: int

class ClusterRequest(BaseModel):       # 피드용
    viewResult: List[ClusterCount] = []
    commentResult: List[ClusterCount] = []
    recommendResult: List[ClusterCount] = []
    scrapResult: List[ClusterCount] = []

class RecruitClusterRequest(BaseModel): # 구인용
    viewResult: List[ClusterCount] = []
    applyResult: List[ClusterCount] = []
    scrapResult: List[ClusterCount] = []
```

---

## 설계 결정 사항

**CLIP ViT-L/14 선택**: 768차원 출력으로 의미론적 유사도가 높으며, 텍스트-이미지 공동 임베딩 공간을 활용해 이미지 내용 기반 군집화 가능. ViT-B 계열(512차원) 대비 더 풍부한 표현력 제공.

**PCA는 밀도 기반 알고리즘에만 적용**: HDBSCAN/DBSCAN은 차원의 저주 때문에 50차원으로 축소. K-means는 실시간 추론과 같은 공간(L2 정규화된 768차원)에서 학습하도록 PCA를 생략. (1번 모델과 6월 운영본 `output/model/1.ViT-L-14_PCA/legacy_202606_k500`은 PCA 50차원에서 학습되어 학습 라벨과 실시간 할당이 일부 어긋남)

**오프라인 최종 라벨 = 실시간 할당**: K-means 학습 후 저장한 중심점으로 `ClusterInference.assign()`을 전체 데이터에 다시 적용해 최종 clusterId를 정함. 운영 서버와 같은 코드이므로 같은 임베딩이면 오프라인 결과와 실시간 결과가 항상 일치. K-means 라벨과의 일치율은 `parameters.txt`에 기록.

**DB 저장 구조**: 기존 테이블 사용. `feedAiModel`(모델 등록, isActive) + `feedCluster(feedId, clusterId, feedAiModelId)`. 이미지 URL은 `feed.image` JOIN. 프론트에서 feedAiModelId만 바꿔 모델별 결과를 비교 가능. 새 모델은 `isActive='false'`로 등록.

**코사인 거리 사용**: L2 정규화 후 유클리드 거리와 코사인 거리가 수학적으로 동치이나, 추론 시 정규화 여부와 무관하게 일관된 결과 보장을 위해 `sklearn.metrics.pairwise.cosine_distances`를 명시적으로 사용.

**중심점을 원본 차원으로 저장**: 추론 시 PCA 모델 없이 `centroids.npy`만으로 클러스터 할당 가능 → 배포 의존성 최소화. 모델 교체 시 `centroids.npy` + `centroids_info.json` 두 파일만 교체 후 서버 재시작.

**feedAiModelId를 int 타입으로 관리**: 1부터 시작하는 정수로 모델 버전을 식별. 요청 시 입력으로 받아 match/case로 모델을 선택하고 응답에도 포함. 새 모델 추가 시 `clusterInferences` dict + match/case에 등록.

**싱글톤 서비스 패턴**: CLIP 모델(~2.4초 초기화)과 중심점을 서버 시작 시 1회 로드하고 재사용 → 요청당 추론 레이턴시 ~13ms 달성.

---

## 신규 피드 배치 할당

`pipeline/batch_assign.py` — 수동 실행 (주기 실행이 필요하면 `pipeline/run_batch_assign.sh`를 cron에 등록)

```
DB feedCluster에 행이 없는 (피드, 모델) 조합 조회  (+ --retry-failed 시 clusterId=-999 행)
  → 피드 첫 이미지 1회 다운로드 → 필요한 임베딩 모델로 임베딩 (같은 임베딩은 한 번만)
  → paths.MODELS[id]["serving_k"] 폴더의 중심점으로 ClusterInference.assign()  (운영 서버와 같은 코드)
  → feedCluster INSERT (그사이 다른 경로로 행이 생겼으면 건너뜀) / -999 행은 UPDATE
  → 새 임베딩은 output/embeddings/{모델}/incremental/{시각}.npz 로 저장 (재학습 때 합칠 수 있음)
```

- 대상: DB `feedAiModel`에 있고 `paths.MODELS`에 등록되어 있으며 중심점 파일이 있는 모델 전체
- 잠금 파일(`output/logs/batch_assign.lock`)로 중복 실행 방지, 이미지 로드 실패는 다음 실행 때 재시도
- 수동 실행: `python pipeline/batch_assign.py` (미리보기) / `--execute` (반영)

---

## 선호 클러스터 순위: 전환율 반영

`pipeline/cluster_scoring.py` — 점수 = 행동 횟수 합 × 전환율 배수

- 전환율: 첫 연락 10분 전 안에 본 상대 피드로 연결된 연락 수 ÷ 조회 수 (`experiments/analysis/contact_attribution.py`)
- 배수: (연락 + 1000 × 전체 전환율) / (조회 + 1000) ÷ 전체 전환율, 0.5~2배로 제한
- 검증: `experiments/analysis/eval_conversion_ranking.py` (2026-09-01 기준 시간 분할, 유저 1,098명)
- 폐기됨 (2026-10-30): 추천과 뷰어에서 전환율 제거, 행동 기준으로 전환. 코드는 v1·v2 모델 재현용으로만 남음

---

## 피드 추천 모델

**채택 (2026-11-07): AI 모델 (연락 데이터 사용, LightGBM v2), 10월까지 학습한 `mix_k1000_v2_oct`.** `pipeline/recommender/recommend.py`의 `adopted_recommender()`

- 입력: 유저 × 클러스터 1,000개마다 34개 값 (`features.FEATURES`) — 그 클러스터에 대한 행동 수·비중·순위·최근성, 취향 벡터 유사도, 클러스터 인기, 활동량, 과거 연락, 클러스터 연락 통계, 사람 조건(유형·성별·페이, 작성자 구성과의 지역·분야·페이 일치)
- 출력: 클러스터 1,000개의 비율(합 1) = 이후 14일 연락이 그 클러스터에서 나올 비율 추정 → 상위 50개 클러스터 비율대로 피드 500개 배분
- 클러스터 안 피드: 최신순 (2026-11-07 변경), 작성자당 최대 2개. 제외 조건은 아래 v2와 같음. 10/31 시점 → 11/7 연락 648명 비교에서 목록 500개에 든 실제 연락 상대 수가 취향순 0.77명, 지금 앱 최신순 0.76명, 이 방식 1.08명 (최신순에 유리한 비교)
- 학습 (`train_october.py`): 스냅샷 7/1~10/1, 검증 10/15로 반복 수 결정 후 학습+검증으로 최종 학습. 10/31 시점 → 11/7 연락 647명 평가에서 9/15까지 학습한 모델보다 예측률 상위 20개 16.4→18.1%, 50개 27.9→30.1% (둘 다 95% 범위가 0 위). 결과 `output/recommender/october/result.json`
- 최신순(지금 앱) 비교 (`eval_metrics.py`, 10/1 → 10/30, 1,471명): 기간 중 올라온 피드의 클러스터 순서 예측률 상위 20개 7.0%, 50개 17.1% vs AI 모델 13.9%, 27.3%. 정답이 최신순 화면에서 나와 최신순에 유리한 비교
- 서비스 반영 전 할 일: DB `feedCluster`를 K=1000으로 교체(`paths.MODELS[3]["serving_k"]` 함께 변경), 서비스 서버에서 `adopted_recommender()` 호출 경로 연결
- 뷰어: `/recommend`(채택 모델 추천 500개), `/compare`(최신순과 나란히 놓은 모의 피드, 10/31 시점 목록 + 이후 실제 연락·조회 표시)

**이전 채택 (2026-10-30, 비교용으로 유지): 성향 규칙.** SigLIP 2, K=1000, 유저 행동 상위 40개 클러스터 = 유의미한 선호. `pipeline/recommender/tendency.py`

- 성향: 행동 10회 미만 탐색형, 10~29회 소량형, 30회 이상은 같은 활동량 구간 안의 (S20+S50)/2 3등분으로 분산/보통/집중형
- 배분: 개인 선호 40개 + 탐색 50개. 탐색 비율은 탐색 70%, 소량 40%, 집중 10%, 보통 15%, 분산 20%. 유저당 피드 500개
- 탐색 클러스터: 유저 취향 근접도 + 같은 유형 인기의 표준화 점수 합 (`EXPLORE_MODE="hybrid"`, 10/1~10/13 기간으로 선택, `eval_explore.py`)
- 평가 (10/13 시점 → 10/31까지 연락, 1,095명, 결과 `output/recommender/tendency_k1000_eval_1013.json`): 예측률 31.8%. 같은 수의 클러스터를 고른 행동 상위 19.4%, 유형별 행동 인기 29.5%. 개인 클러스터 수를 30/60/100으로 두던 이전 설정은 35.1%
- `eval_tendency_sim.py`: 10/1 시점 추천 → 10/31까지 연락으로 평가한 성향별 N=0~200 예측률 표. 정확한 리뉴얼 날짜를 몰라 10/1을 경계로 가정. `--target behavior`는 같은 기간 전체 활동 점유율을 정답으로 계산 (뷰어 `/tendency/behavior`). `behavior_weight_sim.py`: 이 페이지의 행동별 입력·정답 가중치 슬라이더용 재계산 (성향 분류와 탐색 클러스터는 고정) (`output/recommender/tendency_sim_k1000.json`). 뷰어 `/tendency`에서 슬라이더로 확인
- DB `feedCluster`는 아직 K=1000으로 교체하지 않음. 교체할 때 `paths.MODELS[3]["serving_k"]`도 함께 변경

이하 LightGBM 모델(v1~v3) 개발 기록 — 유저 → 클러스터 배분 비율 → 피드 (처음엔 SigLIP 2, K=500, 피드 50개)

- `train.py`: (유저, 클러스터) LightGBM, 유저 단위 softmax. 정답은 이후 14일 연락의 클러스터 비율
- `recommend.py`: 상위 20개 클러스터 비율대로 50칸 배분, 클러스터 안에서 취향 유사도 + 조회 인기로 선정
- 제외: 반응한 피드, 본인, 이미 연락한 상대, 삭제·성인물·미완료 피드, 비정상 계정, 다른 언어 작성자 (작성자당 최대 2개)
- K=1000으로 재학습 (`mix_k1000*`, 9/15까지 데이터). `eval_clusters.py`·`eval_metrics.py` 평가는 10/1 시점 예측 → 10/30까지 정답. K=500 결과는 `mix_k500*`에 보관 (9/15 기간은 `mix_k500_v2/period_0915/`)
- `eval_feeds.py`: 시점 추천 → 연락 적중 평가, 현재 저장된 결과는 9/15 → 10/2 기간 (결과 `output/recommender/mix_k500/feed_metrics.json`)
- `eval_clusters.py`, `eval_metrics.py`: 유저별 클러스터 예측률, 여러 정답(연락 10분·1시간·1일, 스크랩, 좋아요)·지표 평가
- `train_tendency_model.py`: 성향을 입력에 넣고 성향별로 클러스터 수를 다르게 고르는 AI 모델 3 (`mix_k1000_v4_message`, `mix_k1000_v4_behavior`). 개수는 9/15~10/1로 결정, 결과 `mix_k1000_v4/tendency_models.json`
- `train_cf_model.py`: 협업 필터링 실험. 유저×클러스터, 유저×작성자(SVD 64차원) 점수를 단독으로, 또는 AI 모델 입력에 더해 평가 (`mix_k1000_v5_*`, 결과 `mix_k1000_v5/cf_eval.json`)
- 뷰어: `/recommend`, `/prediction`

---

## 환경 변수 (.env)

| 변수 | 설명 |
|------|------|
| `MYSQL_HOST` | MySQL 호스트 |
| `MYSQL_USER` | MySQL 사용자 |
| `MYSQL_PASSWORD` | MySQL 비밀번호 |
| `MYSQL_DATABASE` | 데이터베이스명 |
| `RAW_DATA_PATH` | 이미지 캐시 루트 경로 |
| `FEED_CLIP_MODEL` | CLIP 모델명 (기본: `ViT-L/14`) |
| `FEED_VECTOR_DIM` | 임베딩 차원 (기본: `768`) |
| `FEED_AI_MODEL_ID` | 학습 결과에 기록할 모델 ID (기본: `1`) |

---

## 빠른 실행 가이드

```bash
# 임베딩 추출 (3개 모델 동시, 중단 시 같은 명령으로 이어서)
conda run -n grade_project python pipeline/extract_embeddings.py

# 모델별 학습 — 임베딩 모델/학습 방식/저장 폴더는 pipeline/paths.py의 MODELS[번호]에서 결정
FEED_AI_MODEL_ID=3 K_VALUES=100,500,1000 USE_SAVED_EMBEDDING=1 USE_VISUALIZATION=0 USE_REALTIME_BENCHMARK=0 conda run -n grade_project python pipeline/main.py

# 전체 파이프라인 (DB → 임베딩 → 군집화 → 저장)
conda run -n grade_project python pipeline/main.py

# 결과 DB 업로드 (기본은 미리보기, --execute 시 실제 반영)
conda run -n grade_project python pipeline/upload_clusters.py --result <result_*.json> --new --title "모델 이름"
conda run -n grade_project python pipeline/upload_clusters.py --result <result_*.json> --replace 1   # 백업 후 교체

# 모델 비교 뷰어 (http://127.0.0.1:8501)
conda run -n grade_project python experiments/viewer/app.py

# 유저별 클러스터 선호도 분석
conda run -n grade_project python pipeline/user_cluster_affinity.py --result <result_*.json>

# --- 실험 ---
# 최적 K값 탐색
conda run -n grade_project python experiments/analysis/search_k.py

# 실시간 추론 벤치마크
conda run -n grade_project python experiments/analysis/realtime_benchmark.py

# 실험용 독립 API 서버 (models/1 상대경로 때문에 server 폴더에서 실행)
cd experiments/server && conda run -n grade_project python api_server.py
```
