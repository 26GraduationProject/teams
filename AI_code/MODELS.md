# 추천 모델 구성 (2026-12-05 기준)

지금 운영에 올린 추천 두 개(연락·반응)의 구성, DB 번호, 갱신 방법을 정리한 문서입니다. 어떻게 이 구성을 고르게 됐는지는 `HISTORY_2026-11.md`에 있습니다.

## 전체 흐름

```
피드 이미지 ──SigLIP 2 임베딩(1152차원)──▶ 가장 가까운 중심점 ──▶ 피드 클러스터 (feedCluster)
                                                                         │
유저 행동·프로필 ──▶ 유저 × 클러스터 입력 ──LightGBM──▶ 클러스터별 비율 ──▶ 유저 클러스터 (userFeedCluster)
                                                                         │
                         백엔드: 유저 클러스터 비율대로 칸을 나누고, 각 클러스터의 최신 피드로 채움
```

## 두 추천

| | **연락 추천** | **반응 추천** |
|---|---|---|
| 목적 | 연락(메시지)할 만한 상대의 피드 | 조회·좋아요·댓글·스크랩할 만한 피드 |
| 클러스터 수 | K=100 | K=30 |
| 유저마다 보내는 클러스터 | 비율 상위 50개 | 30개 전부 (상위 50개로 자르는데 30개뿐) |
| 학습 정답 | 14일 안에 연락한 상대 피드의 클러스터 | 14일 안에 반응한 피드의 클러스터 |
| 입력 | 전체 입력 34개 | 연락 관련 입력 8개를 뺀 26개 |
| 모델 파일 | `output/recommender/k_search/k100/model.txt` | `output/recommender/reaction/k30/no_contact/model.txt` |
| 중심점 | `output/recommender/k_search/k100/centroids.npy` | `output/recommender/k_search/k30/centroids.npy` |
| DB 피드 클러스터 | `feedAiModelId` **5** | `feedAiModelId` **6** |
| DB 유저 클러스터 | `userFeedAiModelId` **4** | `userFeedAiModelId` **5** |

⚠ 유저 클러스터 5번(반응)의 짝은 피드 클러스터 **6번**입니다. 클러스터 번호는 짝이 되는 피드 클러스터 모델 기준이라, 짝이 틀리면 엉뚱한 피드가 나옵니다.

## 1. 임베딩

- **모델:** SigLIP 2 (`ViT-SO400M-14-SigLIP2-378`), 1152차원. 임베딩 4종(ViT-L/14 두 가지, SigLIP 2, DINOv2) 비교에서 채택(10월).
- **입력:** 피드의 첫 번째 이미지 (CloudFront 주소)
- **저장:** `output/embeddings/ViT-SO400M-14-SigLIP2-378/saved_features_all.npz` (11/7까지 436,536개) + `incremental/*.npz` (배치로 받은 새 피드)

## 2. 클러스터

- **학습:** faiss 구면 K-평균 (코사인), niter 25, seed 42, 11/1 이전 피드로 학습 (`pipeline/recommender/search_k.py`)
- **배정:** 정규화한 임베딩과 가장 가까운 중심점 (코사인). 실험, DB 업로드, 배치(`inference/cluster_inference.py`)가 모두 같은 기준입니다.
- **번호:** 중심점 순서 그대로 0 ~ K-1
- **운영 복사본:** `output/model/5.SigLIP2_contact/k100/`, `output/model/6.SigLIP2_reaction/k30/` (`centroids.npy`, `centroids_info.json`)
- **클러스터 크기 (피드 446,953개):** K=100은 105~10,233개, K=30은 4,618~30,785개
- **중요:** 클러스터를 다시 학습하면 번호가 바뀌어서 모델도 다시 학습해야 합니다. 새 피드는 기존 중심점에 배정만 합니다.

## 3. 추천 모델 (유저 × 클러스터 비율)

- **구조:** LightGBM. 한 유저의 모든 클러스터를 한 그룹으로 보고, 그룹 안에서 softmax 교차 엔트로피로 학습합니다. 출력 점수를 softmax 해서 클러스터 비율을 만듭니다.
- **학습 데이터:** 2026-07-01 ~ 10-01 사이 2주 간격 스냅샷 7개. 스냅샷마다 그때까지의 행동으로 입력을 만들고, 이후 14일 행동을 정답으로 씁니다. 검증은 10/15 스냅샷.
- **입력 (`pipeline/recommender/features.py`의 `FEATURES`, 34개)**

| 묶음 | 입력 |
|---|---|
| 클러스터 행동 | 조회·좋아요·댓글·스크랩 수(log), 유저 행동 중 이 클러스터 비중, 순위, 최근 14·30일 행동, 마지막 행동 뒤 경과일 |
| 취향 유사도 | 유저 평균 임베딩과 중심점 코사인, 최근 행동 임베딩과 코사인 |
| 연락 (반응 추천에서는 뺌, 8개) | 이 클러스터로 한 과거 연락 비중·수, 클러스터 전체 연락 수, 전환 배수, 전체·유형별 연락 비중, 유저 연락 수, 유형 상대 일치 |
| 클러스터·유저 규모 | 클러스터 조회 수, 유저 전체 행동 수·클러스터 수, 유저 유형 |
| 사람 조건 | 클러스터 작성자들과 지역·분야·페이 일치, 동성 비중, 작성자 성별·유형(모델·사진·뷰티·회사) 구성, 유저 성별·페이 |

- **반응 추천:** 연락 입력 8개를 학습 때 0으로 고정해서 학습했습니다. 그래서 모델이 그 입력을 쓰지 않습니다.
- **행동이 없는 유저:** 입력이 비어 있어도 사람 조건과 클러스터 규모로 비율이 나옵니다(탐색 클러스터). 유저당 실제 행동이 있는 클러스터는 중앙값 8~9개이고, 나머지는 모델이 추정한 클러스터입니다.

## 4. 유저 클러스터 비율 (11,173명 실측, 중앙값)

| | 1위 비율 | 상위 5개 합 | 상위 10개 합 | 꼴찌 | 피드 100개 중 칸을 받는 클러스터 |
|---|---|---|---|---|---|
| 연락 (50개) | 6.7% | 25% | 41% | 0.9% | 50개 |
| 반응 (30개) | 13% | 42% | 64% | 0.4% | 29개 |

반응 추천은 클러스터를 고르기보다 30개 전부에 비율을 다르게 주는 방식입니다. 피드 100개 중 약 64개가 상위 10개 클러스터에서 나옵니다.

## 5. 목록 채우기 (백엔드가 할 일)

1. `userFeedCluster`에서 유저의 행(클러스터 번호, 순위, 비율)을 읽습니다.
2. 목록 칸 수를 비율대로 클러스터에 나눕니다.
3. 클러스터마다 짝 피드 클러스터(`feedCluster`)에서 최신 피드로 채웁니다.
   - 후보: 삭제·성인물·미완료가 아닌 피드, 정상 계정 작성자, 유저와 같은 언어
   - 제외: 본인 피드, 이미 본(조회·좋아요·댓글·스크랩) 피드, 이미 연락한 상대의 피드
   - 작성자당 최대 2개 (목록 전체 기준)
   - 클러스터 피드가 모자라면 비율 큰 클러스터부터 남은 칸을 더 채웁니다.
4. 유저 클러스터가 없는 유저(최근 30일 활동 없음, 신규 가입)는 최신순으로 대신합니다.

실험 평가는 이 규칙으로 피드 100개를 채워서 채점했습니다.

## 6. DB 구성

### 피드 클러스터 (`feedAiModel` + `feedCluster`)
| 번호 | 내용 | 상태 |
|---|---|---|
| 2 | ViT-L/14 · K=1000 | 꺼짐, 갱신 중단 |
| 3 | SigLIP 2 · K=1000 (11/7 채택 모델용) | **켜짐**, 갱신 중단 |
| 4 | DINOv2 · K=1000 | 꺼짐, 갱신 중단 |
| **5** | **SigLIP 2 · K=100 (연락 추천)** | 꺼짐, 매일 배치 대상 |
| **6** | **SigLIP 2 · K=30 (반응 추천)** | 꺼짐, 매일 배치 대상 |

### 유저 클러스터 (`userFeedAiModel` + `userFeedCluster`)
| 번호 | 내용 | 짝 피드 클러스터 | 상태 |
|---|---|---|---|
| 1 | AI 모델 v2 (연락) · 상위 50개 · 11/7 데이터 | 3 | **켜짐**, 갱신 중단 |
| 2 | 성향별 AI 모델 | 3 | 꺼짐, 갱신 중단 |
| 3 | `model3-top10-pilot-20261201-v1` (12/1, 백엔드 시험용으로 추정) | 3으로 추정 | 꺼짐 |
| **4** | **연락 추천 · K=100 · 상위 50개** | **5** | 꺼짐, 매일 배치 대상 |
| **5** | **반응 추천 · K=30 · 30개** | **6** | 꺼짐, 매일 배치 대상 |

## 7. 갱신

| 무엇 | 실행 | 주기 |
|---|---|---|
| 새 피드 클러스터 (`feedCluster` 5·6번) | `pipeline/run_assign_batch.sh` | **크론 10분마다** (2026-12-05~) |
| 유저 클러스터 (`userFeedCluster` 4·5번) | `pipeline/run_daily_batch.sh` | 손으로 실행 (크론 보류) |

### 새 피드 클러스터 (크론)

```
MAILTO=""
*/10 * * * * /home/inpose/grade_project/pipeline/run_assign_batch.sh
```

- `batch_assign.py --execute`를 실행합니다. 이전 실행이 안 끝났으면 건너뜁니다(`flock`).
- 새 피드가 없으면 약 3초 만에 끝나고 로그를 남기지 않습니다. 새 피드가 있으면 10~60초 걸리고, 대부분은 이미지 모델 로드 시간입니다.
- **로그:** 반영했거나 실패한 실행만 `output/logs/assign_batch_YYYYMM.log`에 남습니다.
- **이미지 실패:** 이미지를 못 받은 피드는 DB에 표시하지 않고 `output/logs/batch_assign_failed.json`에 기록합니다. 재시도 간격은 1시간 → 2시간 → 4시간 → … 최대 24시간으로 늘어납니다.
- **멈추기:** `crontab -e`에서 해당 줄을 지우거나 `#`로 막으면 됩니다.

### 유저 클러스터 (손으로 실행)

```bash
/home/inpose/grade_project/pipeline/run_daily_batch.sh
```

| 순서 | 스크립트 | 하는 일 |
|---|---|---|
| 1 | `pipeline/batch_assign.py --execute` | `feedCluster` 5·6번에 없는 피드의 이미지를 받아 임베딩 → 클러스터 배정 → 삽입. 임베딩은 `incremental/`에 저장 (대상 모델: `paths.BATCH_MODELS = [5, 6]`) |
| 2 | `pipeline/recommender/upload_user_clusters.py --kind contact --refresh --execute` | DB 원본을 새로 받아 운영 캐시(`output/recommender/serving/`) 갱신 → 최근 30일 활동 유저의 연락 유저 클러스터를 계산해 `userFeedAiModelId=4` 행을 교체 (한 트랜잭션) |
| 3 | `pipeline/recommender/upload_user_clusters.py --kind react --execute` | 같은 캐시로 반응 유저 클러스터 계산 → `userFeedAiModelId=5` 행 교체 |

- **로그:** `output/logs/daily_batch_YYYYMM.log`. 앞 단계가 실패하면 멈춥니다.
- **걸리는 시간:** 새 피드 수백 개 기준 수 분 (데이터 받기 약 1분, 유저 클러스터 계산 각 10~20초, DB 쓰기 각 10~20초)
- **번호 기록:** 유저 클러스터 번호는 `output/recommender/serving/user_models.json`(`{"contact": 4, "react": 5}`)에서 읽습니다.
- **크론:** 보류. 손으로 실행합니다. 1단계는 크론과 같은 작업이라 겹쳐도 잠금 때문에 안전합니다.
- **실험 데이터와 분리:** 운영 캐시는 실험 캐시(`output/recommender/raw_cache.pkl`)와 따로 있어서, 배치를 돌려도 실험 결과는 바뀌지 않습니다.

## 8. DB에 쓰는 코드

모두 `pipeline/` 아래에 있습니다. `--execute`를 붙여야 실제로 쓰고, 빼면 미리보기만 합니다. 접속은 `utils/Mysql.py`를 거치고, 접속 정보는 `.env`에서 읽습니다.

**지금 운영에 쓰는 것**

| 파일 | 쓰는 표 | 하는 일 | 언제 |
|---|---|---|---|
| `pipeline/batch_assign.py` | `feedCluster` (추가 / 실패 표시 -999 행 갱신) | 클러스터가 없는 새 피드를 임베딩해 5·6번에 배정 | 크론 10분마다 (`run_assign_batch.sh`) |
| `pipeline/recommender/upload_user_clusters.py` | `userFeedCluster` (해당 모델 행을 지우고 다시 넣음), `userFeedAiModel` (`--new`일 때 등록) | 유저별 클러스터 비율 계산 → 연락 4번 / 반응 5번 교체 | 손으로 (`run_daily_batch.sh`) |
| `pipeline/upload_clusters.py` | `feedAiModel` (등록), `feedCluster` (추가, 교체 시 지움) | 피드 클러스터 결과 파일 전체를 한 번에 올림 | 처음 등록할 때만 |

**지금은 운영에 안 쓰는 것**

| 파일 | 쓰는 표 | 하는 일 |
|---|---|---|
| `pipeline/user_cluster_affinity.py` | `userFeedCluster` (지우고 다시 넣음) | 예전 방식: 행동 횟수로 유저별 상위 클러스터 (1번 모델 시절) |
| `pipeline/feed_vectorize.py` | `feed.vectorizeStatus` (값만 바꿈) | 비슷한 피드 검색용 CLIP 인덱스 만들기 + 처리 상태 표시 (옛 AI 서버 코드 대체) |

## 9. 관련 코드

| 파일 | 역할 |
|---|---|
| `pipeline/paths.py` | 피드 클러스터 모델 목록(`MODELS`)과 배치 대상(`BATCH_MODELS`) |
| `pipeline/recommender/serving.py` | 운영 추천 설정(`SERVING`), 중심점·전체 피드 클러스터 내보내기(`export`), 운영 데이터 로드 |
| `pipeline/upload_clusters.py` | 피드 클러스터 결과를 DB에 새로 등록하거나 교체 |
| `pipeline/batch_assign.py` | 새 피드 임베딩 + 클러스터 배정 |
| `pipeline/run_assign_batch.sh`, `run_daily_batch.sh` | 크론용 새 피드 배정 / 손으로 돌리는 전체 배치 |
| `pipeline/recommender/upload_user_clusters.py` | 유저 클러스터 계산 + DB 교체 |
| `pipeline/recommender/search_k.py` | K 탐색 (클러스터·연락 모델 학습, 평가) |
| `pipeline/recommender/train_reaction.py` | 반응 모델 학습·하루 단위 평가 |
| `pipeline/recommender/hourly_eval.py`, `hourly_k.py` | 1시간 단위 평가 |
| `pipeline/recommender/live_compare.py` | 실서비스 AI 추천 대 최신순 비교 (`/live`) |
| `experiments/viewer/lab_data.py`, `lab.html` | 실험 비교 페이지 (`/lab`), 채택 표시(`ADOPTED`) |

## 처음부터 다시 등록할 때

```bash
cd /home/inpose/grade_project && PYTHONPATH=. python pipeline/recommender/serving.py export
```

그다음 아래를 차례로 실행합니다. 모두 `--execute`를 빼면 미리보기만 합니다.
1. `pipeline/upload_clusters.py --result output/model/5.SigLIP2_contact/k100/result_full_k100.json --new --id 5 --title ... --execute` (6번도 같은 방식)
2. `pipeline/batch_assign.py --execute` (임베딩 없는 피드)
3. `pipeline/recommender/upload_user_clusters.py --kind contact --new --refresh --title ... --execute`, `--kind react --new --title ... --execute`
