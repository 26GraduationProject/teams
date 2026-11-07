import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import aiohttp
import json
import numpy as np
import torch
from datetime import datetime
from dotenv import load_dotenv
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from pipeline.clustering_factory import run_clustering
from pipeline.visualize_2d import run_visualization
from utils.Mysql import Mysql
from utils import ImageHandler
from utils.image_url import cdn_url
from utils.clip_config import CLIP_MODEL_NAME, FEED_VECTOR_DIM

load_dotenv()


# =====================================================
# 중심점 관리 함수
# =====================================================
def compute_centroids(features, labels, normalized=True):
    """
    각 클러스터의 중심점을 계산합니다.
    노이즈 포인트(-1)는 제외합니다.
    normalized=True : L2 정규화된 벡터의 평균을 구한 뒤 다시 L2 정규화 (신규 방식)
    normalized=False: 원본 벡터의 단순 평균 (구 방식)

    Returns:
        centroids: (num_clusters, feature_dim) 배열 (단위 벡터)
        cluster_ids: 클러스터 ID 리스트
    """
    from sklearn.preprocessing import normalize

    normalized_features = normalize(features, norm='l2') if normalized else features
    cluster_ids = sorted(set(labels))

    # 노이즈 포인트(-1) 제거
    if -1 in cluster_ids:
        cluster_ids.remove(-1)

    centroids = []
    for cluster_id in cluster_ids:
        mask = labels == cluster_id
        cluster_features = normalized_features[mask]
        centroid = np.mean(cluster_features, axis=0)
        centroids.append(centroid)

    centroids = np.array(centroids, dtype=np.float32)
    return (normalize(centroids, norm='l2') if normalized else centroids), cluster_ids


def clusters_by_category(feed_ids, labels):
    """{clusterId(str): [feedId, ...]} — 한 번 순회로 구성 (클러스터 순 정렬)"""
    from collections import defaultdict

    grouped = defaultdict(list)
    for feed_id, label in zip(feed_ids, labels):
        if feed_id is not None:
            grouped[int(label)].append(int(feed_id))
    return {str(cluster_id): grouped[cluster_id] for cluster_id in sorted(grouped)}


def assign_like_realtime(centroid_dir, features, batch_size=20000):
    """
    운영 서버와 동일한 ClusterInference.assign()으로 전체 벡터를 다시 할당합니다.
    오프라인 결과(clusterId)가 실시간 추론 결과와 항상 일치하도록 최종 라벨로 사용합니다.
    """
    from inference.cluster_inference import ClusterInference

    inference = ClusterInference(centroid_dir)
    labels, distances = [], []
    for start in range(0, len(features), batch_size):
        result = inference.assign(features[start:start + batch_size])
        labels.extend(result["cluster_ids"])
        distances.extend(result["distances_to_center"])
    return np.array(labels), np.array(distances)


def assign_vector_to_cluster(vector, centroids, cluster_ids):
    """
    새로운 벡터를 가장 가까운 중심점의 클러스터로 할당합니다.
    
    Args:
        vector: (feature_dim,) 또는 (N, feature_dim) 배열
        centroids: (num_clusters, feature_dim) 배열
        cluster_ids: 클러스터 ID 리스트
    
    Returns:
        cluster_label 또는 cluster_labels 배열
    """
    from sklearn.metrics.pairwise import cosine_distances
    
    # 단일 벡터인 경우
    if vector.ndim == 1:
        distances = cosine_distances([vector], centroids)[0]
        closest_cluster_idx = np.argmin(distances)
        return cluster_ids[closest_cluster_idx]
    
    # 여러 벡터인 경우
    else:
        distances = cosine_distances(vector, centroids)
        closest_indices = np.argmin(distances, axis=1)
        return np.array([cluster_ids[idx] for idx in closest_indices])


# =====================================================
# 임베딩 모델
# =====================================================
# FEED_AI_MODEL_ID: pipeline/paths.py의 MODELS 번호 (DB feedAiModel id와 동일)
#   → 임베딩 모델 / 학습 방식 / 저장 폴더(output/model/{id}.{이름}/k{K})를 MODELS에서 가져옴
# EMBEDDING_MODEL, TRAIN_MODE 환경변수로 덮어쓸 수 있음
# 저장된 임베딩(USE_SAVED_EMBEDDING)을 쓰면 모델을 로드하지 않음
from pipeline import paths

FEED_AI_MODEL_ID = int(os.getenv("FEED_AI_MODEL_ID", "1"))
_REGISTERED = paths.MODELS.get(FEED_AI_MODEL_ID, {})
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", _REGISTERED.get("embedding", CLIP_MODEL_NAME))

def _env_flag(name, default):
    value = os.getenv(name)
    return default if value is None else value.lower() in ("1", "true", "yes")


async def main():
    # --- [ 설정 파라미터 ] ---
    # [학습 방식]
    # "realtime"  : PCA 없이 정규화된 원본 차원에서 학습 + 운영 서버와 같은 방식으로 최종 할당 (신규)
    # "legacy_pca": PCA 50D에서 K-means, 원본 벡터 평균 중심점, K-means 라벨 그대로 사용 (구 방식)
    TRAIN_MODE = os.getenv("TRAIN_MODE", _REGISTERED.get("train_mode", "realtime"))
    assert TRAIN_MODE in ("realtime", "legacy_pca"), TRAIN_MODE

    # 학습 결과는 모델 폴더 아래 K별로 저장 (예: output/model/3.SigLIP2/k500/)
    # MODELS에 없는 번호면 output/model/{id}.unregistered/
    SAVE_DIRECTORY = os.getenv(
        "OUTPUT_DIR",
        paths.model_dir(FEED_AI_MODEL_ID) if _REGISTERED
        else os.path.join(paths.MODEL_DIR, f"{FEED_AI_MODEL_ID}.unregistered"),
    )
    SAMPLE_SIZE = None  # None = DB의 모든 레코드, 정수 = 해당 개수만 가져오기
    TEST_SIZE = 10     # 테스트용 샘플 크기
    # SAMPLE_SIZE가 None이면 모든 DB 레코드, 아니면 SAMPLE_SIZE + TEST_SIZE 개 조회
    TOTAL_SIZE = SAMPLE_SIZE + TEST_SIZE if SAMPLE_SIZE is not None else None
    USE_DB = True  # True: MySQL에서 데이터 조회, False: 로컬 폴더 스캔
    
    # [테스트 데이터 평가] True: 테스트 데이터로 모델 평가, False: 테스트 건너뛰기
    USE_TEST_DATA = _env_flag("USE_TEST_DATA", True)
    
    # [실시간 벤치마크] True: 저장된 중심점으로 실시간 추론 시간 측정, False: 벤치마크 건너뛰기
    USE_REALTIME_BENCHMARK = _env_flag("USE_REALTIME_BENCHMARK", True)
    BENCHMARK_ITERATIONS = 10  # 벤치마크 반복 횟수
    
    # [임베딩 고정 옵션]
    # True : 기존에 뽑아둔 데이터를 그대로 사용 (파라미터 비교 튜닝용)
    # False: 무시하고 새로운 데이터를 다시 추출 (새로운 데이터 테스트용)
    USE_SAVED_EMBEDDING = _env_flag("USE_SAVED_EMBEDDING", False)

    # [시각화] t-SNE는 전체 데이터에서 매우 느림
    USE_VISUALIZATION = _env_flag("USE_VISUALIZATION", True)
    
    sample_label = "all" if SAMPLE_SIZE is None else str(SAMPLE_SIZE)
    EMBEDDING_FILE = os.getenv("EMBEDDING_FILE", paths.embedding_file(EMBEDDING_MODEL, sample_label))
    TEST_FEATURES_FILE = os.path.join(os.path.dirname(EMBEDDING_FILE), f"test_features_{TEST_SIZE}.npz")
    os.makedirs(os.path.dirname(EMBEDDING_FILE), exist_ok=True)
    
    # 군집화 방식 선택: 1(HDBSCAN), 2(DBSCAN), 3(K-means)
    METHOD = 3 
    
    # K-means 비교용 K값들
    K_VALUES = [int(k) for k in os.getenv("K_VALUES", "500").split(",")]
    
    # HDBSCAN/DBSCAN 공통 파라미터
    MIN_SIZE = 15        # HDBSCAN 최소 군집 크기
    MIN_SAMPLES = 3      # HDBSCAN/DBSCAN 최소 샘플 수 (낮을수록 노이즈 감소)
    EPS = 0.4            # HDBSCAN(epsilon)/DBSCAN(eps) 거리 기준 (높을수록 노이즈 감소)

    SILHOUETTE_SAMPLE = 20000  # 실루엣은 O(n²)이므로 샘플링
    # -----------------------

    # 선택된 메서드에 따라 메서드 이름 결정
    if METHOD == 1:
        method_name = "HDBSCAN"
    elif METHOD == 2:
        method_name = "DBSCAN"
    elif METHOD == 3:
        method_name = "KMeans"
    else:
        method_name = "Unknown"

    print(f"\n=== [ 파이프라인 시작: {method_name} 알고리즘 (다중 파라미터 비교) ] ===")
    
    # 출력 폴더가 없다면 생성
    if not os.path.exists(SAVE_DIRECTORY):
        os.makedirs(SAVE_DIRECTORY)
        print(f"  - 출력 폴더를 생성했습니다: {SAVE_DIRECTORY}")
    
    # 1. 특징 추출 (옵션에 따른 분기 처리)
    # 클러스터링용 + 테스트용 데이터를 함께 로드하고 인덱싱으로 분리
    if USE_SAVED_EMBEDDING and os.path.exists(EMBEDDING_FILE):
        print(f"  - [옵션: True] 고정된 임베딩 데이터를 불러옵니다. (시간 단축!)")
        
        # 클러스터링용 데이터 로드 (이전 버전 파일에는 urls가 없을 수 있음)
        train_data = np.load(EMBEDDING_FILE)
        train_filenames = train_data['filenames']
        train_features = train_data['features']
        train_urls = train_data['urls'] if 'urls' in train_data.files else np.array([None] * len(train_filenames))
        
        # 테스트용 데이터 로드 (없으면 비움)
        if os.path.exists(TEST_FEATURES_FILE):
            test_data = np.load(TEST_FEATURES_FILE)
            test_filenames = test_data['filenames']
            test_features = test_data['features']
        else:
            test_filenames = np.array([])
            test_features = np.array([])
        
        print(f"  - 클러스터링 데이터: {len(train_filenames)}개")
        print(f"  - 테스트 데이터: {len(test_filenames)}개")
    else:
        if not USE_SAVED_EMBEDDING:
            print("  - [옵션: False] 기존 데이터를 무시하고 새로운 데이터를 추출합니다.")
        else:
            print("  - [최초 실행] 저장된 데이터가 없어 특징 추출을 새로 진행합니다.")
        
        if SAMPLE_SIZE is not None:
            print(f"  - [총 {TOTAL_SIZE}개] MySQL에서 피드 데이터를 조회 중...")
        else:
            print(f"  - [모든 레코드] MySQL에서 피드 데이터를 조회 중...")
        
        all_filenames, all_features, all_urls = await fetch_features_from_db(TOTAL_SIZE)
        
        # 인덱싱으로 분리
        if SAMPLE_SIZE is not None:
            # SAMPLE_SIZE가 정수면 학습/테스트 분리
            train_filenames = all_filenames[:SAMPLE_SIZE]
            train_features = all_features[:SAMPLE_SIZE]
            train_urls = all_urls[:SAMPLE_SIZE]
            test_filenames = all_filenames[SAMPLE_SIZE:]
            test_features = all_features[SAMPLE_SIZE:]
        else:
            # SAMPLE_SIZE가 None이면 모두 학습 데이터, 테스트는 비움
            train_filenames = all_filenames
            train_features = all_features
            train_urls = all_urls
            test_filenames = np.array([])
            test_features = np.array([])
        
        # 저장
        np.savez(EMBEDDING_FILE, filenames=train_filenames, features=train_features, urls=train_urls)
        print(f"  - [저장 완료] 클러스터링 데이터: {EMBEDDING_FILE}")
        
        np.savez(TEST_FEATURES_FILE, filenames=test_filenames, features=test_features)
        print(f"  - [저장 완료] 테스트 데이터: {TEST_FEATURES_FILE}")
    
    # 클러스터링용 데이터로 이름 통일
    filenames = train_filenames
    features = train_features
    urls = train_urls
    
    # 2. K값별 군집화 실행 및 저장
    print(f"\n  - K값별 군집화를 시작합니다: {K_VALUES}")
    
    for k_value in K_VALUES:
        print(f"\n  *** K={k_value} 실행 중... ***")
        
        # 2-1. 군집화 실행
        labels, clustering_info = run_clustering(
            features, 
            method=METHOD, 
            n_clusters=k_value,
            min_cluster_size=MIN_SIZE, 
            min_samples=MIN_SAMPLES, 
            epsilon=EPS,
            kmeans_use_pca=(TRAIN_MODE == "legacy_pca")
        )
        
        # 2-2. 중심점(centroids) 계산
        centroids, cluster_ids = compute_centroids(features, labels, normalized=(TRAIN_MODE == "realtime"))
        print(f"    - 중심점 계산 완료: {len(centroids)}개 클러스터")
        
        # 2-2-0. K값별 서브디렉토리 생성
        subdir_name = f"k{k_value}"
        subdir_path = os.path.join(SAVE_DIRECTORY, subdir_name)
        os.makedirs(subdir_path, exist_ok=True)
        print(f"    - 디렉토리 생성: {subdir_path}")
        
        # 2-2-1. 중심점 저장 (numpy)
        centroids_path = os.path.join(subdir_path, "centroids.npy")
        np.save(centroids_path, centroids)
        print(f"    - 중심점 저장: {centroids_path}")
        
        # 2-2-2. 중심점 정보 저장 (JSON)
        centroids_info = {
            "num_clusters": len(centroids),
            "feature_dimension": features.shape[1],
            "cluster_ids": [int(cid) for cid in cluster_ids],
            "centroid_shape": list(centroids.shape),
            "feedAiModelId": FEED_AI_MODEL_ID,
            "clip_model": EMBEDDING_MODEL,
            "algorithm": method_name,
            "k": k_value if METHOD == 3 else None,
            "train_mode": TRAIN_MODE,
            "preprocessing": ("L2 normalize (no PCA), centroids = L2-normalized cluster mean"
                              if TRAIN_MODE == "realtime" else
                              "L2 normalize + PCA 50D for K-means, centroids = raw cluster mean"),
            "assign_metric": "cosine",
            "created_at": datetime.now().isoformat()
        }
        centroids_info_path = os.path.join(subdir_path, "centroids_info.json")
        with open(centroids_info_path, 'w', encoding='utf-8') as f:
            json.dump(centroids_info, f, indent=2, ensure_ascii=False)
        print(f"    - 중심점 정보 저장: {centroids_info_path}")
        
        # 2-2-3. 운영 서버와 동일한 ClusterInference로 전체 재할당 → 최종 라벨
        #        (오프라인 결과 = 실시간 추론 결과가 되도록 보장)
        #        legacy_pca는 구 방식대로 K-means 라벨을 유지하고 일치율만 기록
        kmeans_labels = labels
        realtime_labels, realtime_distances = assign_like_realtime(subdir_path, features)
        agreement = float(np.mean(kmeans_labels == realtime_labels)) if METHOD == 3 else -1.0
        if TRAIN_MODE == "realtime":
            labels, assign_distances = realtime_labels, realtime_distances
        else:
            # 각 이미지가 속한 K-means 클러스터 중심점까지의 코사인 거리
            from sklearn.preprocessing import normalize
            idx = np.searchsorted(np.array(cluster_ids), labels)
            assign_distances = 1.0 - np.sum(
                normalize(features.astype(np.float32)) * normalize(centroids)[idx], axis=1
            )
        empty_clusters = len(set(cluster_ids) - set(labels.tolist()))
        print(f"    - 실시간 방식 재할당: 군집화 라벨과 일치율 {agreement:.4%}, 최종 라벨 기준 빈 클러스터 {empty_clusters}개")

        # 2-3. 클러스터링 평가 지표 계산 (최종 라벨 기준)
        # 노이즈 포인트(-1)를 제외하고 계산
        non_noise_mask = labels != -1
        n_non_noise = np.sum(non_noise_mask)
        
        # SSE 값 추출 (K-means의 경우만 값이 있음)
        sse = clustering_info.get('inertia', -1.0)
        
        if n_non_noise > 0:
            features_for_eval = features[non_noise_mask]
            labels_for_eval = labels[non_noise_mask]
            n_clusters = len(np.unique(labels_for_eval))
            
            # 평가 지표 계산 (유효한 클러스터가 2개 이상이고, 샘플 수 > 클러스터 수)
            if n_clusters > 1 and n_non_noise > n_clusters:
                silhouette_avg = silhouette_score(
                    features_for_eval, labels_for_eval,
                    metric="cosine", sample_size=min(SILHOUETTE_SAMPLE, n_non_noise), random_state=42
                )
                davies_bouldin = davies_bouldin_score(features_for_eval, labels_for_eval)
                
                # Calinski-Harabasz는 높은 차원에서 NaN이 될 수 있으므로 예외 처리
                try:
                    calinski_harabasz = calinski_harabasz_score(features_for_eval, labels_for_eval)
                    # NaN 체크: 수치 계산 오류로 NaN이 발생한 경우
                    if np.isnan(calinski_harabasz):
                        print(f"    - 경고: Calinski-Harabasz 계산 오류 (차원: {features.shape[1]}, 클러스터: {n_clusters}, 샘플: {n_non_noise})")
                        calinski_harabasz = -1.0
                except Exception as e:
                    print(f"    - 경고: Calinski-Harabasz 계산 실패 ({str(e)})")
                    calinski_harabasz = -1.0
            else:
                silhouette_avg = -1.0
                davies_bouldin = -1.0
                calinski_harabasz = -1.0
                if n_clusters <= 1:
                    print(f"    - 경고: 클러스터가 1개 이하입니다 (유효한 클러스터: {n_clusters})")
                elif n_non_noise <= n_clusters:
                    print(f"    - 경고: 샘플 수({n_non_noise}) <= 클러스터 수({n_clusters})")
        else:
            silhouette_avg = -1.0
            davies_bouldin = -1.0
            calinski_harabasz = -1.0
            print(f"    - 경고: 노이즈가 아닌 샘플이 없습니다")
        
        print(f"    - SSE (Sum of Squared Errors): {sse:.4f}")
        print(f"    - 실루엣 계수: {silhouette_avg:.4f}")
        print(f"    - Davies-Bouldin 지수: {davies_bouldin:.4f}")
        print(f"    - Calinski-Harabasz 지수: {calinski_harabasz:.4f}")
        
        # 2-4. 테스트 데이터로 최종 모델 평가 (USE_TEST_DATA 플래그로 조정 가능)
        test_stats = {}  # 기본값 설정
        
        if USE_TEST_DATA:
            from sklearn.metrics.pairwise import cosine_distances
            test_assigned_labels = []
            test_distances = []
            
            for test_vector in test_features:
                distances = cosine_distances([test_vector], centroids)[0]
                closest_idx = np.argmin(distances)
                assigned_cluster = cluster_ids[closest_idx]
                
                test_assigned_labels.append(assigned_cluster)
                test_distances.append(float(distances[closest_idx]))
            
            test_assigned_labels = np.array(test_assigned_labels)
            test_distances = np.array(test_distances)
            
            # 테스트 데이터 평가 통계 (NaN 처리)
            test_stats = {
                "test_samples": len(test_features),
                "mean_distance": float(np.mean(test_distances)) if not np.isnan(np.mean(test_distances)) else -1.0,
                "std_distance": float(np.std(test_distances)) if not np.isnan(np.std(test_distances)) else -1.0,
                "min_distance": float(np.min(test_distances)) if len(test_distances) > 0 else -1.0,
                "max_distance": float(np.max(test_distances)) if len(test_distances) > 0 else -1.0
            }
            
            print(f"    - 테스트 데이터 평가 완료 ({len(test_features)}개)")
            print(f"      중심점까지 평균 거리: {test_stats['mean_distance']:.4f}")
            print(f"      중심점까지 표준편차: {test_stats['std_distance']:.4f}")
            
            # 테스트 결과 저장
            test_results_path = os.path.join(subdir_path, "test_results.json")
            test_results = {
                "test_statistics": test_stats,
                "test_assigned_clusters": [int(c) for c in test_assigned_labels],
                "test_distances": test_distances.tolist(),
                "test_filenames": test_filenames.tolist()
            }
            with open(test_results_path, 'w', encoding='utf-8') as f:
                json.dump(test_results, f, indent=2, ensure_ascii=False)
            print(f"    - 테스트 결과 저장: {test_results_path}")
        
        # 2-5. 시각화 저장
        result_filename = f"result_{method_name}_k{k_value}"
        output_path = os.path.join(subdir_path, f"{result_filename}.png")
        if USE_VISUALIZATION:
            run_visualization(features, labels, output_filename=output_path)
            print(f"    - 시각화 저장: {output_path}")
        
        # 2-6. JSON 파일 저장
        # feedId 추출 (filenames에서 "feed_123_0" 형태로 저장됨)
        feed_ids = []
        for filename in filenames:
            try:
                # "feed_{feedId}_{url_idx}" 형식에서 feedId 추출
                parts = filename.split('_')
                feed_id = int(parts[1]) if len(parts) >= 2 else None
                feed_ids.append(feed_id)
            except (ValueError, IndexError):
                feed_ids.append(None)
        
        # 결과 생성
        results_json = {
            "metadata": {
                "total_samples": len(filenames),
                "num_clusters": len(set(labels)) - (1 if -1 in labels else 0),
                "noise_count": int(list(labels).count(-1)),
                "algorithm": method_name,
                "feedAiModelId": FEED_AI_MODEL_ID,
                "clip_model": EMBEDDING_MODEL,
                "train_mode": TRAIN_MODE,
                "kmeans_realtime_agreement": agreement,
                "params": {
                    "k": k_value if METHOD == 3 else None,
                    "min_size": MIN_SIZE if METHOD == 1 else None,
                    "min_samples": MIN_SAMPLES,
                    "eps": EPS
                },
                "evaluation_metrics": {
                    "sse": float(sse) if sse >= 0 else -1.0,
                    "silhouette_score": float(silhouette_avg) if not np.isnan(silhouette_avg) else -1.0,
                    "davies_bouldin_index": float(davies_bouldin) if not np.isnan(davies_bouldin) else -1.0,
                    "calinski_harabasz_index": float(calinski_harabasz) if not np.isnan(calinski_harabasz) else -1.0
                },
                "test_metrics": test_stats,
                "timestamp": datetime.now().isoformat()
            },
            "results": [
                {
                    "feedId": int(feed_id) if feed_id else None,
                    "index": int(filename.split('_')[-1]) if filename else 0,
                    "imageUrl": str(url) if url is not None else None,
                    "clusterId": int(label),
                    "distance": round(float(dist), 6),
                    "feedAiModelId": FEED_AI_MODEL_ID
                }
                for feed_id, label, filename, url, dist in zip(feed_ids, labels, filenames, urls, assign_distances)
            ],
            "clusters_by_category": clusters_by_category(feed_ids, labels)
        }
        
        # JSON 파일 저장
        json_filename = output_path.replace('.png', '.json')
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(results_json, f, indent=2, ensure_ascii=False)
        print(f"    - JSON 저장: {json_filename}")
        
        # 2-7. 파라미터 텍스트 파일 저장
        params_filename = os.path.join(subdir_path, "parameters.txt")
        with open(params_filename, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write(f"[ {method_name.upper()} 클러스터링 파라미터 ]\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"실행 일시: {datetime.now().isoformat()}\n\n")
            f.write("[ 기본 설정 ]\n")
            f.write(f"  - 알고리즘: {method_name}\n")
            f.write(f"  - feedAiModelId: {FEED_AI_MODEL_ID}\n")
            f.write(f"  - 임베딩 모델: {EMBEDDING_MODEL}\n")
            f.write(f"  - 학습 방식: {TRAIN_MODE}\n")
            f.write(f"  - 군집화 라벨 ↔ 실시간 재할당 일치율: {agreement:.4%}\n")
            f.write(f"  - 샘플 크기: {len(filenames)}\n")
            f.write(f"  - 특징 차원: {features.shape[1]}\n\n")
            f.write("[ K-means 파라미터 ]\n")
            f.write(f"  - K값: {k_value}\n\n")
            f.write("[ HDBSCAN/DBSCAN 공통 파라미터 ]\n")
            f.write(f"  - MIN_SIZE: {MIN_SIZE}\n")
            f.write(f"  - MIN_SAMPLES: {MIN_SAMPLES}\n")
            f.write(f"  - EPS: {EPS}\n\n")
            f.write("[ 결과 통계 ]\n")
            f.write(f"  - 생성된 클러스터: {results_json['metadata']['num_clusters']}\n")
            f.write(f"  - 노이즈 포인트: {results_json['metadata']['noise_count']}\n\n")
            f.write("[ 평가 지표 ]\n")
            f.write(f"  - SSE (Sum of Squared Errors): {sse:.4f}\n")
            f.write(f"    (K-means 고유 지표, 낮을수록 좋음, K값이 커질수록 감소)\n")
            f.write(f"  - 실루엣 계수 (Silhouette Score): {silhouette_avg:.4f}\n")
            f.write(f"    (범위: -1 ~ 1, 1에 가까울수록 좋음)\n")
            f.write(f"  - Davies-Bouldin 지수: {davies_bouldin:.4f}\n")
            f.write(f"    (범위: 0 이상, 0에 가까울수록 좋음)\n")
            f.write(f"  - Calinski-Harabasz 지수: {calinski_harabasz:.4f}\n")
            f.write(f"    (범위: 0 이상, 높을수록 좋음)\n\n")
            if USE_TEST_DATA:
                f.write("[ 테스트 데이터 평가 ]\n")
                f.write(f"  - 테스트 샘플: {test_stats['test_samples']}개\n")
                f.write(f"  - 평균 거리: {test_stats['mean_distance']:.4f}\n")
                f.write(f"  - 표준편차: {test_stats['std_distance']:.4f}\n")
                f.write(f"  - 최소 거리: {test_stats['min_distance']:.4f}\n")
                f.write(f"  - 최대 거리: {test_stats['max_distance']:.4f}\n\n")
            f.write("=" * 60 + "\n")
        print(f"    - 파라미터 저장: {params_filename}\n")
    
    print(f"\n=== [ 모든 작업 완료! ] ===")
    print(f"  - 클러스터링 데이터: {len(filenames)}개")
    print(f"  - 테스트 데이터: {len(test_filenames)}개")
    print(f"  - 출력 경로: {SAVE_DIRECTORY}")
    print(f"  - 생성된 비교 K값: {K_VALUES}")
    print(f"\n[ 저장된 파일 구조 ]")
    for k_value in K_VALUES:
        subdir_name = f"k{k_value}"
        subdir_path = os.path.join(SAVE_DIRECTORY, subdir_name)
        print(f"\n  📁 {subdir_name}/")
        print(f"    ├─ result_{method_name}_k{k_value}.png      (클러스터링 시각화)")
        print(f"    ├─ result_{method_name}_k{k_value}.json     (클러스터링 결과)")
        print(f"    ├─ centroids.npy                 (중심점 벡터: shape=(K, 768))")
        print(f"    ├─ centroids_info.json           (중심점 메타데이터)")
        print(f"    ├─ test_results.json             (테스트 평가 결과)")
        print(f"    └─ parameters.txt                (파라미터 + 평가 지표 정리)")
    
    print(f"\n[ 데이터 구조 ]")
    print(f"  클러스터링 데이터: {EMBEDDING_FILE}")
    print(f"  테스트 데이터: {TEST_FEATURES_FILE}")
    
    print(f"\n[ 새로운 벡터 할당 방법 ]")
    print(f"  from cluster_inference import ClusterInference")
    print(f"  ")
    print(f"  # 1. 중심점 로드")
    print(f"  inference = ClusterInference('{os.path.join(SAVE_DIRECTORY, subdir_name)}')")
    print(f"  ")
    print(f"  # 2. 새로운 벡터 할당")
    print(f"  result = inference.assign(new_vector)  # (feature_dim,) 또는 (N, feature_dim)")
    print(f"  cluster_id = result['cluster_id']      # 할당된 클러스터 ID")
    print(f"  distance = result['distance_to_center'] # 중심점까지의 거리")
    
    # 3. 실시간 벤치마크 실행 (선택적)
    if USE_REALTIME_BENCHMARK and METHOD == 3:  # K-means만 진행
        print(f"\n" + "=" * 60)
        print(f"[ 실시간 벤치마크 시작 ]")
        print(f"  - K값: {K_VALUES[-1]} (마지막 K값 사용)")
        print(f"=" * 60)
        
        try:
            from experiments.analysis.realtime_benchmark import run_realtime_benchmark, save_benchmark_results
            
            benchmark_centroid_dir = os.path.join(SAVE_DIRECTORY, f"k{K_VALUES[-1]}")
            
            benchmark_results = await run_realtime_benchmark(
                benchmark_centroid_dir, 
                k_value=K_VALUES[-1],
                num_iterations=BENCHMARK_ITERATIONS
            )
            
            if benchmark_results:
                save_benchmark_results(benchmark_results, SAVE_DIRECTORY)
        
        except Exception as e:
            print(f"\n⚠ 벤치마크 실행 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
    
    elif USE_REALTIME_BENCHMARK:
        print(f"\n⚠ 실시간 벤치마크는 K-means 방식(METHOD=3)에서만 지원됩니다.")
    
    print(f"\n" + "=" * 60)


async def fetch_features_from_db(sample_size):
    """
    MySQL에서 피드 데이터를 조회하고 이미지 특징을 추출합니다.
    feedVectorize.py의 방식을 참고하여 구현했습니다.
    """
    from pipeline.embedders import get_embedder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  - 임베딩 모델 로드: {EMBEDDING_MODEL} (Device: {device})")
    embedder = get_embedder(EMBEDDING_MODEL, device)
    
    mysql = Mysql()
    print(f"  - 사용 중인 디바이스: {device}")
    
    # MySQL에서 feed 데이터 조회
    if sample_size is not None:
        select_query = """
            SELECT feed.feedId, feed.image
            FROM feed 
            WHERE feed.image IS NOT NULL 
            ORDER BY feed.feedId DESC
            LIMIT %s
        """
        query_params = [sample_size]
    else:
        select_query = """
            SELECT feed.feedId, feed.image
            FROM feed 
            WHERE feed.image IS NOT NULL 
            ORDER BY feed.feedId DESC
        """
        query_params = []
    
    try:
        feeds = await mysql.do(select_query, query_params)
        print(f"  - MySQL에서 {len(feeds)}개 피드 조회 완료")
    except Exception as e:
        print(f"  - ❌ MySQL 조회 실패: {e}")
        await mysql.close()
        raise
    
    features_list = []
    valid_filenames = []
    valid_urls = []
    
    async with aiohttp.ClientSession() as session:
        for idx, (feedId, image_json_str) in enumerate(feeds):
            try:
                # MySQL에서 반환된 데이터 타입 처리 (문자열 또는 이미 파싱된 리스트)
                if isinstance(image_json_str, str):
                    image_urls = json.loads(image_json_str) or []
                elif isinstance(image_json_str, (list, tuple)):
                    image_urls = image_json_str
                else:
                    print(f"  - [경고] feedId={feedId}: 예상치 못한 데이터 타입 {type(image_json_str)}")
                    continue
                
                if not isinstance(image_urls, (list, tuple)):
                    print(f"  - [경고] feedId={feedId}: image_urls가 리스트가 아닙니다 ({type(image_urls)})")
                    continue
                
                for url_idx, url in enumerate(image_urls[:1]):  # 첫 번째 이미지만 처리
                    try:
                        # 딕셔너리 형태의 이미지 데이터 처리
                        if isinstance(url, dict):
                            url = url.get('image')  # 'image' 키에서 URL 추출
                        
                        if not isinstance(url, str) or not url:
                            continue
                        url = cdn_url(url)  # 이미지 접근은 CloudFront 주소로
                        
                        # ImageHandler로 이미지 다운로드 (캐싱 적용)
                        image = await ImageHandler.getImage(url, session)
                        if image is None:
                            continue
                        
                        # CLIP 모델로 특징 추출
                        with torch.no_grad():
                            vector = embedder.encode(embedder.preprocess(image).unsqueeze(0))[0]
                        
                        features_list.append(vector)
                        valid_filenames.append(f"feed_{feedId}_{url_idx}")
                        valid_urls.append(url)
                        
                    except Exception as e:
                        print(f"  - [에러] feedId={feedId}, url_idx={url_idx}: {e}")
                        continue
                
                if (idx + 1) % 500 == 0:
                    print(f"  - 진행 상황: [{idx + 1}/{len(feeds)}]")
                    
            except Exception as e:
                print(f"  - [에러] feedId={feedId} 처리 실패: {e}")
                continue
    
    await mysql.close()
    
    print(f"  - 최종 추출된 벡터: {len(features_list)}개")
    return np.array(valid_filenames), np.array(features_list), np.array(valid_urls)


if __name__ == "__main__":
    asyncio.run(main())
