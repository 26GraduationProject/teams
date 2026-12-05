"""
산출물 경로 + 모델 목록 (한 곳에서 관리)

output/
├── embeddings/{임베딩 모델}/saved_features_all.npz   # 피드 이미지 임베딩 (모델 간 공유)
├── model/{feedAiModelId}.{이름}/k{K}/               # 학습 결과 (중심점, 결과 JSON, 유저 선호 등)
├── vectorized/                                     # 피드 유사 검색 FAISS 인덱스 + 매핑
├── analysis/   legacy/   logs/   db_backup/   viewer_thumbs/

새 모델을 추가할 때는 MODELS에 feedAiModelId를 키로 한 줄 추가
(DB feedAiModel의 id와 같은 번호를 쓴다)
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "output")
EMBEDDINGS_DIR = os.path.join(OUTPUT, "embeddings")
MODEL_DIR = os.path.join(OUTPUT, "model")
LOG_DIR = os.path.join(OUTPUT, "logs")
DB_BACKUP_DIR = os.path.join(OUTPUT, "db_backup")
VECTORIZED_DIR = os.path.join(OUTPUT, "vectorized")   # 피드 유사 검색 FAISS 인덱스 (feed.index, feedMapping.json)

# feedAiModelId → 폴더명 / 임베딩 모델 / 학습 방식 / 서비스 중인 K (DB feedCluster에 올라간 K)
# 추천에 채택한 임베딩은 3번 SigLIP 2, K=1000 (채택 모델: pipeline/recommender/recommend.py adopted_recommender)
# serving_k는 DB feedCluster에 올라간 버전 기준. 2026-11-07 DB를 비운 뒤 2·3·4번을 K=1000으로 다시 올림 (3번만 isActive)
# 1번은 DB에 없음 (feedAiModel에 없는 모델은 batch_assign이 건너뜀)
MODELS = {
    1: {"dir": "1.ViT-L-14_PCA", "label": "ViT-L/14 · PCA", "embedding": "ViT-L/14", "train_mode": "legacy_pca", "serving_k": 500},
    2: {"dir": "2.ViT-L-14_noPCA", "label": "ViT-L/14 · PCA 제거", "embedding": "ViT-L/14", "train_mode": "realtime", "serving_k": 1000},
    3: {"dir": "3.SigLIP2", "label": "SigLIP 2", "embedding": "ViT-SO400M-14-SigLIP2-378", "train_mode": "realtime", "serving_k": 1000},
    4: {"dir": "4.DINOv2", "label": "DINOv2", "embedding": "dinov2_vitl14", "train_mode": "realtime", "serving_k": 1000},
    # 2026-12-05 채택: 추천 K 탐색(pipeline/recommender/search_k.py)의 중심점을 그대로 씀 (클러스터 번호 = 중심점 순서)
    5: {"dir": "5.SigLIP2_contact", "label": "SigLIP 2 · K=100 (연락 추천)", "embedding": "ViT-SO400M-14-SigLIP2-378", "train_mode": "k_search", "serving_k": 100},
    6: {"dir": "6.SigLIP2_reaction", "label": "SigLIP 2 · K=30 (반응 추천)", "embedding": "ViT-SO400M-14-SigLIP2-378", "train_mode": "k_search", "serving_k": 30},
}

# 매일 배치(pipeline/run_daily_batch.sh)가 돌리는 모델. 2·3·4번은 2026-12-05부터 갱신 중단
BATCH_MODELS = [5, 6]


def embedding_slug(name: str) -> str:
    return name.replace("/", "-").replace("@", "-")


def embedding_dir(name: str) -> str:
    return os.path.join(EMBEDDINGS_DIR, embedding_slug(name))


def embedding_file(name: str, sample_label: str = "all") -> str:
    return os.path.join(embedding_dir(name), f"saved_features_{sample_label}.npz")


def model_dir(model_id: int) -> str:
    return os.path.join(MODEL_DIR, MODELS[model_id]["dir"])


def model_k_dir(model_id: int, k: int) -> str:
    """학습 결과 폴더: output/model/{id}.{이름}/k{K}"""
    return os.path.join(model_dir(model_id), f"k{k}")


def result_json(model_id: int, k: int) -> str:
    return os.path.join(model_k_dir(model_id, k), f"result_KMeans_k{k}.json")


def serving_dir(model_id: int) -> str:
    """DB feedCluster에 올라간 버전의 중심점 폴더 (신규 피드 배치 할당에 사용)"""
    return model_k_dir(model_id, MODELS[model_id]["serving_k"])
