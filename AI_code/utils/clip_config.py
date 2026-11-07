import os


CLIP_MODEL_NAME = os.getenv("FEED_CLIP_MODEL", "ViT-L/14")

CLIP_VECTOR_DIMS = {
    "RN50": 1024,
    "RN101": 512,
    "RN50x4": 640,
    "RN50x16": 768,
    "RN50x64": 1024,
    "ViT-B/32": 512,
    "ViT-B/16": 512,
    "ViT-L/14": 768,
    "ViT-L/14@336px": 768,
}


FEED_VECTOR_DIM = int(
    os.getenv("FEED_VECTOR_DIM", str(CLIP_VECTOR_DIMS.get(CLIP_MODEL_NAME, 768)))
)
