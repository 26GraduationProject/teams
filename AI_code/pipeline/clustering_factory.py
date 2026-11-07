import numpy as np
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN, KMeans
import hdbscan

def run_clustering(features, method=1, n_clusters=10, min_cluster_size=15, min_samples=2, epsilon=0.1, kmeans_use_pca=False):
    """
    method: 1(HDBSCAN), 2(DBSCAN), 3(K-means)
    kmeans_use_pca: True면 K-means도 PCA 50D에서 학습 (구 방식, feedAiModelId=1 재현용)
    
    Returns:
        labels: 클러스터 라벨 배열
        clustering_info: {'inertia': SSE값(K-means일 때만), 'n_clusters': 클러스터 개수}
    """
    print(f"[Step 2] 군집화를 시작합니다. (방식: {method}, 데이터: {features.shape})")
    
    # 1. 전처리: L2 정규화 (코사인 유사도 효과)
    normalized_features = normalize(features, norm='l2')
    
    # 2. 차원 축소: 768D -> 50D (밀도 기반 알고리즘 전용)
    #    K-means는 실시간 추론과 같은 공간(정규화된 원본 차원)에서 학습하도록 PCA를 생략
    if method in (1, 2) or kmeans_use_pca:
        pca = PCA(n_components=50, random_state=42)
        reduced_features = pca.fit_transform(normalized_features)

    # 3. 선택된 알고리즘 실행
    clustering_info = {}
    
    if method == 1:
        print("  - 알고리즘: HDBSCAN 실행 중...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, 
            min_samples=min_samples,
            cluster_selection_epsilon=epsilon,
            cluster_selection_method='leaf'
        )
        labels = clusterer.fit_predict(reduced_features)

    elif method == 2:
        print(f"  - 알고리즘: DBSCAN (eps={epsilon}, min_samples={min_samples}) 실행 중...")
        # DBSCAN은 epsilon 값이 매우 중요합니다.
        clusterer = DBSCAN(eps=epsilon, min_samples=min_samples)
        labels = clusterer.fit_predict(reduced_features)

    elif method == 3:
        print(f"  - 알고리즘: K-means (k={n_clusters}) 실행 중...")
        # K-means는 미리 정해진 군집 개수(k)가 필요합니다.
        clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = clusterer.fit_predict(reduced_features if kmeans_use_pca else normalized_features)
        # K-means의 inertia(SSE) 저장
        clustering_info['inertia'] = float(clusterer.inertia_)
    
    else:
        print("  - [오류] 잘못된 방식 선택입니다. 기본값인 HDBSCAN으로 진행합니다.")
        return run_clustering(features, method=1)

    # 결과 통계
    unique_labels = set(labels)
    found_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    noise_count = list(labels).count(-1)
    clustering_info['n_clusters'] = found_clusters
    
    print(f"[Step 2] 완료: {found_clusters}개 군집 발견 (노이즈: {noise_count}개)")
    return labels, clustering_info