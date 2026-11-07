import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import torch
import numpy as np
from PIL import Image
import clip
from dotenv import load_dotenv
from utils.clip_config import CLIP_MODEL_NAME, FEED_VECTOR_DIM

load_dotenv()

# [추가] 엄청나게 큰 이미지도 경고 없이 열 수 있게 제한 해제
Image.MAX_IMAGE_PIXELS = None

def run_extraction(image_dir, sample_size=5000):
    """로컬 폴더에서 이미지를 스캔하고 특징을 추출합니다 (OpenAI CLIP)"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Step 1] 사용 중인 디바이스: {device}")
    print(f"[Step 1] 모델명: {CLIP_MODEL_NAME}, 벡터차원: {FEED_VECTOR_DIM}")
    
    # OpenAI CLIP 로드 (Project와 동일)
    model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    # os.walk는 자동으로 하위 폴더까지 모두 탐색합니다.
    all_paths = [os.path.join(r, f) for r, d, files in os.walk(image_dir) 
                 for f in files if f.lower().endswith(valid_extensions)]
    
    if len(all_paths) > sample_size:
        sampled_paths = random.sample(all_paths, sample_size)
    else:
        sampled_paths = all_paths
        
    print(f"[Step 1] 총 {len(sampled_paths)}장의 이미지 특징 추출을 시작합니다.")

    features_list = []
    valid_filenames = []

    for idx, path in enumerate(sampled_paths):
        try:
            image = Image.open(path).convert("RGB")
            
            # OpenAI CLIP 전처리 (Project와 동일)
            with torch.no_grad():
                image_processed = preprocess(image).unsqueeze(0).to(device)
                vector = model.encode_image(image_processed).cpu().numpy()[0]
            
            features_list.append(vector)
            valid_filenames.append(os.path.basename(path))
            
            if (idx + 1) % 500 == 0:
                print(f"  - 진행 상황: [{idx + 1}/{len(sampled_paths)}]")
                
        except Exception as e:
            print(f"  - [에러] {os.path.basename(path)} 처리 실패: {e}")

    # (N, 512) 형태의 2차원 numpy 배열로 변환
    return np.array(valid_filenames), np.array(features_list)
