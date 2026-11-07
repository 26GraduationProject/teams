"""
학습된 클러스터 중심점을 사용하여 새로운 벡터를 할당하는 유틸 모듈
"""

import os
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_distances


class ClusterInference:
    """
    저장된 중심점을 로드하고 새로운 벡터를 할당하는 클래스
    """
    
    def __init__(self, centroid_dir):
        """
        중심점이 저장된 디렉토리에서 로드합니다.
        
        Args:
            centroid_dir: 예) '/home/inpose/grade_project/output/KMeans_data=130000_k=500'
        """
        self.centroid_dir = centroid_dir
        self.centroids = None
        self.cluster_ids = None
        self.info = None
        
        self._load_centroids()
    
    def _load_centroids(self):
        """중심점 파일을 로드합니다."""
        centroids_path = os.path.join(self.centroid_dir, "centroids.npy")
        info_path = os.path.join(self.centroid_dir, "centroids_info.json")
        
        if not os.path.exists(centroids_path):
            raise FileNotFoundError(f"중심점 파일을 찾을 수 없습니다: {centroids_path}")
        
        if not os.path.exists(info_path):
            raise FileNotFoundError(f"중심점 정보 파일을 찾을 수 없습니다: {info_path}")
        
        # 중심점 로드
        self.centroids = np.load(centroids_path)
        
        # 정보 로드
        with open(info_path, 'r', encoding='utf-8') as f:
            self.info = json.load(f)
        
        self.cluster_ids = self.info['cluster_ids']
        
        print(f"✓ 중심점 로드 완료")
        print(f"  - 클러스터 개수: {self.info['num_clusters']}")
        print(f"  - 특징 차원: {self.info['feature_dimension']}")
        print(f"  - 클러스터 ID: {self.cluster_ids}")
    
    def assign(self, vectors):
        """
        새로운 벡터를 가장 가까운 중심점의 클러스터로 할당합니다.
        
        Args:
            vectors: (N, feature_dim) 배열 또는 (feature_dim,) 배열
        
        Returns:
            cluster_ids: 할당된 클러스터 ID (또는 ID 배열)
        """
        # 단일 벡터인 경우
        if vectors.ndim == 1:
            distances = cosine_distances([vectors], self.centroids)[0]
            closest_center_idx = np.argmin(distances)
            cluster_label = self.cluster_ids[closest_center_idx]
            distance = float(distances[closest_center_idx])
            
            return {
                "cluster_id": cluster_label,
                "distance_to_center": distance,
                "closest_center_idx": int(closest_center_idx)
            }
        
        # 여러 벡터인 경우
        else:
            distances = cosine_distances(vectors, self.centroids)
            closest_indices = np.argmin(distances, axis=1)
            cluster_labels = np.array([self.cluster_ids[idx] for idx in closest_indices])
            min_distances = np.min(distances, axis=1)
            
            return {
                "cluster_ids": cluster_labels.tolist(),
                "distances_to_center": min_distances.tolist(),
                "closest_center_indices": closest_indices.tolist()
            }
    
    def get_centroid(self, cluster_id):
        """
        특정 클러스터의 중심점을 반환합니다.
        
        Args:
            cluster_id: 클러스터 ID
        
        Returns:
            centroid: 중심점 벡터
        """
        if cluster_id not in self.cluster_ids:
            raise ValueError(f"클러스터 ID {cluster_id}를 찾을 수 없습니다")
        
        idx = self.cluster_ids.index(cluster_id)
        return self.centroids[idx]
    
    def get_all_centroids(self):
        """
        모든 중심점을 반환합니다.
        
        Returns:
            dict: {cluster_id: centroid, ...}
        """
        return {
            cluster_id: self.centroids[i]
            for i, cluster_id in enumerate(self.cluster_ids)
        }
    
    def get_info(self):
        """클러스터 정보를 반환합니다."""
        return self.info


# 사용 예시
if __name__ == "__main__":
    # 1. 중심점 로드
    inference = ClusterInference("/home/inpose/grade_project/output/KMeans_data=130000_k=500")
    
    # 2. 新로운 벡터 테스트 (임의의 벡터)
    test_vector = np.random.randn(768)  # 768차원 벡터
    result = inference.assign(test_vector)
    print(f"\n[단일 벡터 할당]")
    print(f"  할당된 클러스터: {result['cluster_id']}")
    print(f"  중심점까지의 거리: {result['distance_to_center']:.4f}")
    
    # 3. 여러 벡터 할당
    test_vectors = np.random.randn(5, 768)
    results = inference.assign(test_vectors)
    print(f"\n[여러 벡터 할당]")
    print(f"  할당된 클러스터들: {results['cluster_ids']}")
    print(f"  중심점까지의 거리들: {[f'{d:.4f}' for d in results['distances_to_center']]}")
