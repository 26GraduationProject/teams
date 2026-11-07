"""
실시간 클러스터 할당 벤치마크 모듈
저장된 중심점을 사용하여 실제 이미지 한장으로 클러스터 할당하는데 걸리는 시간을 측정합니다.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
import aiohttp
import numpy as np
import torch
import time
from datetime import datetime
import json
import clip

from inference.cluster_inference import ClusterInference
from utils.clip_config import CLIP_MODEL_NAME
from utils import ImageHandler
from utils.image_url import cdn_url


async def run_realtime_benchmark(centroid_dir, k_value=500, num_iterations=10):
    """
    실시간 클러스터 할당 벤치마크를 실행합니다.
    
    Args:
        centroid_dir: 중심점이 저장된 디렉토리
        k_value: K-means의 K값 (로그 용도)
        num_iterations: 테스트 반복 횟수
    
    Returns:
        benchmark_results: 벤치마크 결과 딕셔너리
    """
    
    print("\n" + "=" * 70)
    print("[ 실시간 클러스터 할당 벤치마크 시작 ]")
    print("=" * 70)
    
    # 1. CLIP 모델 초기화
    print("\n[1단계] CLIP 모델 초기화 중...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  - 디바이스: {device}")
        print(f"  - 모델: {CLIP_MODEL_NAME}")
        
        model_start = time.time()
        model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)
        model_init_time = time.time() - model_start
        
        print(f"  ✓ CLIP 모델 로드 완료 ({model_init_time:.4f}초)")
    except Exception as e:
        print(f"  ✗ CLIP 모델 로드 실패: {e}")
        return None
    
    # 2. 중심점 로드
    print("\n[2단계] 중심점 데이터 로드 중...")
    try:
        centroid_load_start = time.time()
        inference = ClusterInference(centroid_dir)
        centroid_load_time = time.time() - centroid_load_start
        print(f"  ✓ 중심점 로드 완료 ({centroid_load_time:.4f}초)")
    except Exception as e:
        print(f"  ✗ 중심점 로드 실패: {e}")
        return None
    
    # 3. 테스트 이미지 다운로드 (MySQL에서 1개 가져오기)
    print(f"\n[3단계] 테스트 이미지 다운로드 중...")
    test_image = None
    download_time = 0.0
    
    try:
        from utils.Mysql import Mysql
        
        mysql = Mysql()
        select_query = """
            SELECT feed.feedId, feed.image
            FROM feed 
            WHERE feed.image IS NOT NULL 
            ORDER BY feed.feedId DESC
            LIMIT 1
        """
        
        feeds = await mysql.do(select_query)
        
        if feeds and len(feeds) > 0:
            feedId, image_json = feeds[0]
            print(f"  - 테스트 이미지: feedId={feedId}")
            
            # 이미지 URL 파싱
            if isinstance(image_json, str):
                import json as json_parser
                image_urls = json_parser.loads(image_json) or []
            else:
                image_urls = image_json if isinstance(image_json, (list, tuple)) else []
            
            if image_urls:
                # 첫 번째 이미지 다운로드
                url = image_urls[0]
                if isinstance(url, dict):
                    url = url.get('image', url)
                url = cdn_url(url)  # 이미지 접근은 CloudFront 주소로
                
                print(f"  - 다운로드 URL: {url}")
                
                download_start = time.time()
                async with aiohttp.ClientSession() as session:
                    test_image = await ImageHandler.getImage(url, session)
                download_time = time.time() - download_start
                
                if test_image:
                    print(f"  ✓ 이미지 다운로드 완료 ({download_time:.4f}초)")
                else:
                    print(f"  ✗ 이미지 다운로드 실패")
            
        else:
            print(f"  ✗ MySQL에서 테스트 이미지를 찾을 수 없습니다")
        
        await mysql.close()
        
    except Exception as e:
        print(f"  - 경고: 실제 이미지 다운로드 실패 ({e})")
        print(f"  - 대신 임의 벡터로 테스트합니다")
        download_time = 0.0
    
    # 4. 벤치마크 실행
    print(f"\n[4단계] 클러스터 할당 벤치마크 실행 중 ({num_iterations}회 반복)...")
    
    timing_results = {
        "preprocessing": [],      # CLIP 전처리
        "embedding": [],          # CLIP 임베딩 추출
        "assignment": [],         # 클러스터 할당
        "total": []               # 전체
    }
    
    async with aiohttp.ClientSession() as session:
        for iteration in range(num_iterations):
            # 각 반복마다 새로운 이미지 (또는 같은 이미지) 사용
            if test_image is None:
                # 임의 벡터 생성
                vector = np.random.randn(768)
                
                assignment_start = time.time()
                result = inference.assign(vector)
                assignment_time = time.time() - assignment_start
                
                iteration_time = {
                    "preprocessing": 0.0,
                    "embedding": 0.0,
                    "assignment": assignment_time,
                    "total": assignment_time
                }
            else:
                # 실제 이미지 처리
                iteration_total_start = time.time()
                
                # a) 전처리
                preprocess_start = time.time()
                try:
                    tensor = preprocess(test_image).unsqueeze(0).to(device)
                    preprocess_time = time.time() - preprocess_start
                except Exception as e:
                    print(f"    [반복 {iteration+1}] 전처리 실패: {e}")
                    continue
                
                # b) CLIP 임베딩 추출
                embedding_start = time.time()
                try:
                    with torch.no_grad():
                        vector = model.encode_image(tensor).cpu().numpy()[0]
                    embedding_time = time.time() - embedding_start
                except Exception as e:
                    print(f"    [반복 {iteration+1}] 임베딩 추출 실패: {e}")
                    continue
                
                # c) 클러스터 할당
                assignment_start = time.time()
                result = inference.assign(vector)
                assignment_time = time.time() - assignment_start
                
                iteration_total_time = time.time() - iteration_total_start
                
                iteration_time = {
                    "preprocessing": preprocess_time,
                    "embedding": embedding_time,
                    "assignment": assignment_time,
                    "total": iteration_total_time
                }
            
            timing_results["preprocessing"].append(iteration_time["preprocessing"])
            timing_results["embedding"].append(iteration_time["embedding"])
            timing_results["assignment"].append(iteration_time["assignment"])
            timing_results["total"].append(iteration_time["total"])
            
            if (iteration + 1) % max(1, num_iterations // 5) == 0 or iteration == num_iterations - 1:
                print(f"    [{iteration + 1}/{num_iterations}] 진행 중... (소요시간: {iteration_time['total']*1000:.2f}ms)")
    
    # 5. 결과 분석
    print(f"\n[5단계] 벤치마크 결과 분석 중...")
    
    benchmark_results = {
        "metadata": {
            "k_value": k_value,
            "centroid_dir": centroid_dir,
            "num_clusters": inference.info['num_clusters'],
            "feature_dimension": inference.info['feature_dimension'],
            "num_iterations": num_iterations,
            "device": device,
            "model": CLIP_MODEL_NAME,
            "test_image_used": test_image is not None,
            "timestamp": datetime.now().isoformat()
        },
        "timing_breakdown": {
            "model_initialization_ms": model_init_time * 1000,
            "centroid_loading_ms": centroid_load_time * 1000,
            "image_download_ms": download_time * 1000 if test_image else 0.0
        },
        "per_inference_timing": {
            "preprocessing_ms": {
                "mean": float(np.mean(timing_results["preprocessing"])) * 1000,
                "std": float(np.std(timing_results["preprocessing"])) * 1000,
                "min": float(np.min(timing_results["preprocessing"])) * 1000,
                "max": float(np.max(timing_results["preprocessing"])) * 1000
            },
            "embedding_extraction_ms": {
                "mean": float(np.mean(timing_results["embedding"])) * 1000,
                "std": float(np.std(timing_results["embedding"])) * 1000,
                "min": float(np.min(timing_results["embedding"])) * 1000,
                "max": float(np.max(timing_results["embedding"])) * 1000
            },
            "cluster_assignment_ms": {
                "mean": float(np.mean(timing_results["assignment"])) * 1000,
                "std": float(np.std(timing_results["assignment"])) * 1000,
                "min": float(np.min(timing_results["assignment"])) * 1000,
                "max": float(np.max(timing_results["assignment"])) * 1000
            },
            "total_per_inference_ms": {
                "mean": float(np.mean(timing_results["total"])) * 1000,
                "std": float(np.std(timing_results["total"])) * 1000,
                "min": float(np.min(timing_results["total"])) * 1000,
                "max": float(np.max(timing_results["total"])) * 1000
            }
        }
    }
    
    # 6. 결과 출력
    print("\n" + "=" * 70)
    print("[ 벤치마크 결과 ]")
    print("=" * 70)
    
    print("\n[초기화 시간]")
    print(f"  - CLIP 모델 로드: {benchmark_results['timing_breakdown']['model_initialization_ms']:.2f}ms")
    print(f"  - 중심점 로드: {benchmark_results['timing_breakdown']['centroid_loading_ms']:.2f}ms")
    print(f"  - 이미지 다운로드: {benchmark_results['timing_breakdown']['image_download_ms']:.2f}ms")
    
    print("\n[추론 단계별 소요시간 (평균값)]")
    print(f"  - 전처리: {benchmark_results['per_inference_timing']['preprocessing_ms']['mean']:.2f}ms "
          f"(±{benchmark_results['per_inference_timing']['preprocessing_ms']['std']:.2f}ms)")
    print(f"  - CLIP 임베딩 추출: {benchmark_results['per_inference_timing']['embedding_extraction_ms']['mean']:.2f}ms "
          f"(±{benchmark_results['per_inference_timing']['embedding_extraction_ms']['std']:.2f}ms)")
    print(f"  - 클러스터 할당: {benchmark_results['per_inference_timing']['cluster_assignment_ms']['mean']:.2f}ms "
          f"(±{benchmark_results['per_inference_timing']['cluster_assignment_ms']['std']:.2f}ms)")
    
    print("\n[전체 추론 시간 (이미지 1장 기준)]")
    total_mean = benchmark_results['per_inference_timing']['total_per_inference_ms']['mean']
    total_std = benchmark_results['per_inference_timing']['total_per_inference_ms']['std']
    total_min = benchmark_results['per_inference_timing']['total_per_inference_ms']['min']
    total_max = benchmark_results['per_inference_timing']['total_per_inference_ms']['max']
    
    print(f"  - 평균: {total_mean:.2f}ms")
    print(f"  - 표준편차: {total_std:.2f}ms")
    print(f"  - 최소: {total_min:.2f}ms")
    print(f"  - 최대: {total_max:.2f}ms")
    print(f"  - 처리량(throughput): {1000/total_mean:.1f} 이미지/초")
    
    print(f"\n[테스트 설정]")
    print(f"  - K값: {k_value}")
    print(f"  - 클러스터 개수: {benchmark_results['metadata']['num_clusters']}")
    print(f"  - 특징 차원: {benchmark_results['metadata']['feature_dimension']}")
    print(f"  - 반복 횟수: {num_iterations}")
    print(f"  - 디바이스: {device}")
    print(f"  - 테스트 이미지: {'사용함 (실제)' if test_image else '사용 안함 (임의 벡터)'}")
    
    print("\n" + "=" * 70)
    
    return benchmark_results


def save_benchmark_results(benchmark_results, output_dir):
    """
    벤치마크 결과를 JSON 파일로 저장합니다.
    
    Args:
        benchmark_results: 벤치마크 결과 딕셔너리
        output_dir: 저장할 디렉토리
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"realtime_benchmark_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(benchmark_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 벤치마크 결과 저장: {filepath}")
    return filepath


if __name__ == "__main__":
    # 테스트 실행
    centroid_dir = "/home/inpose/grade_project/output/KMeans_data=130000_k=500"
    benchmark_results = asyncio.run(
        run_realtime_benchmark(centroid_dir, k_value=500, num_iterations=10)
    )
    
    if benchmark_results:
        output_dir = "/home/inpose/grade_project/output"
        save_benchmark_results(benchmark_results, output_dir)
