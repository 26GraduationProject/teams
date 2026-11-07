import os
from typing import Union
import aiohttp
from io import BytesIO
from PIL import Image
from dotenv import load_dotenv
load_dotenv()

def getLocalImagePath(image_url: str, cache_dir : str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    filename = os.path.basename(image_url) + ".jpg"
    return os.path.join(cache_dir, filename)

async def getImage(url: str, session) -> Union[Image.Image, None]:
    # URL 타입 검증
    if not isinstance(url, str) or not url:
        print(f"[imageHandler] ❌ 잘못된 URL: {type(url)} - {url}")
        return None
    
    local_path = getLocalImagePath(url, cache_dir=str(os.getenv("RAW_DATA_PATH"))+'/raw/image')
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    # ✅ 캐시 있으면 로드
    if os.path.exists(local_path):
        try:
            return Image.open(local_path).convert("RGB")
        except Exception as e:
            print(f"[imageHandler] ⚠️ 캐시 로드 실패 → 다시 다운로드 시도: {e}")
            os.remove(local_path)  # 손상 파일 삭제

    try:
        async with session.get(url, timeout=20) as response:
            if response.status != 200:
                raise Exception(f"HTTP {response.status}")
            if "image" not in response.headers.get("Content-Type", ""):
                raise Exception(f"Invalid Content-Type: {response.headers.get('Content-Type')}")

            print("✅ 로컬데이터 없음, 이미지 원격 로드")
            data = await response.read()
            image = Image.open(BytesIO(data)).convert("RGB")

            try:
                image.save(local_path, format="JPEG", quality=100)
            except Exception as e:
                print(f"[imageHandler] ⚠️ 저장 실패: {e}")

            return image

    except Exception as e:
        print(f"[imageHandler] ❌ 이미지 로드 실패: {url} / {e}")
        return None
