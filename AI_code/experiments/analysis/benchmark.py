"""
CLIP 벡터화 의 실제 성능을 측정하는 벤치마크 스크립트
"""

import time
import numpy as np
import torch
import clip
from PIL import Image
from sklearn.metrics.pairwise import cosine_distances
import random

# CLIP 모델 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
print("[1] CLIP 모델 로드 중...")

start = time.time()
model, preprocess = clip.load("ViT-L/14", device=device)
load_time = (time.time() - start) * 1000
print(f"    모델 로드 시간: {load_time:.2f}ms\n")

# 테스트용 이미지 생성 (실제 이미지 대신 랜덤 이미지 사용)
print("[2] 테스트 이미지 생성...")
random_image = Image.new('RGB', (224, 224), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))

# 한 장 이미지 벡터화 시간 측정
print("[3] 한 장 이미지 벡터화 시간 측정 (1회)...")
times_single = []
for i in range(10):
    start = time.time()
    with torch.no_grad():
        image_tensor = preprocess(random_image).unsqueeze(0).to(device)
        vector = model.encode_image(image_tensor).cpu().numpy()[0]
    elapsed = (time.time() - start) * 1000
    times_single.append(elapsed)

print(f"    평균 시간: {np.mean(times_single):.4f}ms")
print(f"    최소 시간: {np.min(times_single):.4f}ms")
print(f"    최대 시간: {np.max(times_single):.4f}ms")
print(f"    표준편차: {np.std(times_single):.4f}ms\n")

# 배치 처리 (10개 이미지)
print("[4] 배치 처리 시간 측정 (10개 이미지를 한번에)...")
random_images = [Image.new('RGB', (224, 224), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))) for _ in range(10)]

times_batch = []
for i in range(5):
    start = time.time()
    with torch.no_grad():
        image_tensors = torch.stack([preprocess(img) for img in random_images]).to(device)
        vectors = model.encode_image(image_tensors).cpu().numpy()
    elapsed = (time.time() - start) * 1000
    times_batch.append(elapsed)

print(f"    10개 배치 시간: {np.mean(times_batch):.4f}ms")
print(f"    평균 이미지당 시간: {np.mean(times_batch)/10:.4f}ms\n")

# 중심점 거리 계산 시간 (클러스터 할당)
print("[5] 클러스터 할당 시간 측정...")
centroids = np.random.randn(500, 768)  # 500개 클러스터 중심점

times_assign = []
for i in range(100):
    start = time.time()
    distances = cosine_distances([vector], centroids)[0]
    closest_idx = np.argmin(distances)
    elapsed = (time.time() - start) * 1000
    times_assign.append(elapsed)

print(f"    평균 시간: {np.mean(times_assign):.4f}ms")
print(f"    최소 시간: {np.min(times_assign):.4f}ms")
print(f"    최대 시간: {np.max(times_assign):.4f}ms\n")

# 전체 시간 (한 이미지 기준)
print("=" * 60)
print("[ 전체 성능 요약 ]")
print("=" * 60)
print(f"한 장 이미지 처리 시간:")
print(f"  1. CLIP 벡터화: {np.mean(times_single):.4f}ms ⭐ (대부분)")
print(f"  2. 클러스터 할당: {np.mean(times_assign):.4f}ms (거의 무시할 수준)")
print(f"  3. 총 시간: {np.mean(times_single) + np.mean(times_assign):.4f}ms")
print(f"\n배치 처리 (10개):")
print(f"  총 시간: {np.mean(times_batch):.4f}ms")
print(f"  이미지당: {np.mean(times_batch)/10:.4f}ms")
print(f"\n💡 배치 처리가 더 효율적입니다!")
print("=" * 60)
