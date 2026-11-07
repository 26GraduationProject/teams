"""
실제 서비스에서 사용하는 클러스터 할당 모듈
이미지 URL을 받아 CLIP 임베딩을 추출하고 클러스터를 할당합니다.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import aiohttp
import numpy as np
import torch
import clip
from typing import Dict, Optional, Tuple

from inference.cluster_inference import ClusterInference
from utils.clip_config import CLIP_MODEL_NAME
from utils import ImageHandler
from utils.image_url import cdn_url


class ClusterService:
    """
    프로덕션 환경에서 사용하는 클러스터 할당 서비스
    """
    
    def __init__(self, centroid_dir: str, device: Optional[str] = None):
        """
        서비스 초기화
        
        Args:
            centroid_dir: 저장된 중심점 디렉토리 경로
            device: 'cuda' 또는 'cpu' (None이면 자동 선택)
        """
        self.centroid_dir = centroid_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.preprocess = None
        self.inference = None
        
        print(f"[ClusterService] 초기화 중...")
        print(f"  - 디바이스: {self.device}")
        print(f"  - 모델: {CLIP_MODEL_NAME}")
        print(f"  - 중심점 경로: {centroid_dir}")
    
    async def initialize(self):
        """
        모델과 중심점을 로드합니다.
        서비스 시작 시 한 번만 호출하면 됩니다.
        """
        # CLIP 모델 로드
        print("[ClusterService] CLIP 모델 로드 중...")
        self.model, self.preprocess = clip.load(CLIP_MODEL_NAME, device=self.device)
        
        # 중심점 로드
        print("[ClusterService] 중심점 데이터 로드 중...")
        self.inference = ClusterInference(self.centroid_dir)
        
        print("[ClusterService] 초기화 완료 ✓")
    
    async def assign_cluster_from_url(self, image_url: str) -> Dict:
        """
        이미지 URL에서 클러스터를 할당합니다.
        
        Args:
            image_url: 이미지의 URL
        
        Returns:
            {
                "success": bool,
                "cluster_id": int,
                "distance_to_center": float,
                "centroid_index": int,
                "error": str (실패 시)
            }
        """
        if self.model is None or self.inference is None:
            return {
                "success": False,
                "error": "서비스가 초기화되지 않았습니다. initialize()를 먼저 호출하세요."
            }
        
        try:
            # 1. 이미지 다운로드
            async with aiohttp.ClientSession() as session:
                image = await ImageHandler.getImage(cdn_url(image_url), session)
            
            if image is None:
                return {
                    "success": False,
                    "error": f"이미지를 다운로드할 수 없습니다: {image_url}"
                }
            
            # 2. 이미지 전처리
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            
            # 3. CLIP 임베딩 추출
            with torch.no_grad():
                vector = self.model.encode_image(tensor).cpu().numpy()[0]
            
            # 4. 클러스터 할당
            result = self.inference.assign(vector)
            
            # 5. 결과 반환
            return {
                "success": True,
                "cluster_id": int(result["cluster_id"]),
                "distance_to_center": float(result["distance_to_center"]),
                "centroid_index": int(result["closest_center_idx"]),
                "feature_dimension": len(vector),
                "total_clusters": self.inference.info['num_clusters']
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"클러스터 할당 중 오류 발생: {str(e)}"
            }
    
    async def assign_cluster_from_vector(self, vector: np.ndarray) -> Dict:
        """
        사전 추출된 임베딩 벡터에서 클러스터를 할당합니다.
        (CLIP 임베딩을 이미 보유한 경우)
        
        Args:
            vector: (768,) 또는 (N, 768) numpy 배열
        
        Returns:
            {
                "success": bool,
                "cluster_ids": int 또는 [int],
                "distances": float 또는 [float],
                ...
            }
        """
        if self.inference is None:
            return {
                "success": False,
                "error": "서비스가 초기화되지 않았습니다."
            }
        
        try:
            result = self.inference.assign(vector)
            result["success"] = True
            return result
        
        except Exception as e:
            return {
                "success": False,
                "error": f"클러스터 할당 중 오류 발생: {str(e)}"
            }
    
    async def assign_clusters_batch(self, image_urls: list) -> list:
        """
        여러 이미지 URL에서 한 번에 클러스터를 할당합니다.
        
        Args:
            image_urls: 이미지 URL 리스트
        
        Returns:
            결과 딕셔너리 리스트
        """
        results = []
        for url in image_urls:
            result = await self.assign_cluster_from_url(url)
            results.append(result)
        
        return results
    
    def get_centroid(self, cluster_id: int) -> Optional[np.ndarray]:
        """
        특정 클러스터의 중심점을 반환합니다.
        
        Args:
            cluster_id: 클러스터 ID
        
        Returns:
            중심점 벡터 (768,)
        """
        if self.inference is None:
            return None
        
        try:
            return self.inference.get_centroid(cluster_id)
        except:
            return None
    
    def get_info(self) -> Dict:
        """서비스 정보를 반환합니다."""
        if self.inference is None:
            return {"initialized": False}
        
        return {
            "initialized": True,
            "device": self.device,
            "model": CLIP_MODEL_NAME,
            "centroid_dir": self.centroid_dir,
            **self.inference.get_info()
        }


# 싱글톤 패턴으로 서비스 인스턴스 관리
_service_instance: Optional[ClusterService] = None


async def init_cluster_service(centroid_dir: str) -> ClusterService:
    """
    클러스터 서비스를 초기화합니다 (한 번만 호출).
    
    Args:
        centroid_dir: 저장된 중심점 디렉토리
    
    Returns:
        ClusterService 인스턴스
    """
    global _service_instance
    
    if _service_instance is None:
        _service_instance = ClusterService(centroid_dir)
        await _service_instance.initialize()
    
    return _service_instance


async def get_cluster_service() -> Optional[ClusterService]:
    """
    초기화된 클러스터 서비스를 반환합니다.
    init_cluster_service()를 먼저 호출해야 합니다.
    """
    return _service_instance


async def assign_cluster(image_url: str) -> Dict:
    """
    편의 함수: 이미지 URL에서 클러스터를 바로 할당합니다.
    
    사용 예시:
        result = await assign_cluster("https://example.com/image.jpg")
        if result["success"]:
            print(f"클러스터: {result['cluster_id']}")
    """
    if _service_instance is None:
        return {"success": False, "error": "서비스가 초기화되지 않았습니다."}
    
    return await _service_instance.assign_cluster_from_url(image_url)


# =====================================================
# 사용 예시
# =====================================================

async def main():
    """
    실제 서비스 사용 예시
    """
    
    # 1. 서비스 초기화 (서버 시작 시 1회)
    centroid_dir = "/home/inpose/grade_project/output/KMeans_data=130000_k=500"
    service = await init_cluster_service(centroid_dir)
    
    # 2. 이미지 URL로 클러스터 할당
    test_url = "https://s3-inpose.s3.ap-northeast-2.amazonaws.com/inpose/84ee4a4689db3f1bf0c4e2a8ad579856745407d7b3698b645ff035d201ea6a012101594a6796bd03c0007f5e2eaef38b"
    
    print("\n[테스트 1] 이미지 URL로 클러스터 할당")
    result = await assign_cluster(test_url)
    print(f"  결과: {result}")
    
    # 3. 서비스 정보 조회
    print("\n[테스트 2] 서비스 정보")
    info = service.get_info()
    print(f"  클러스터 개수: {info['num_clusters']}")
    print(f"  특징 차원: {info['feature_dimension']}")
    print(f"  디바이스: {info['device']}")


if __name__ == "__main__":
    asyncio.run(main())
