"""
임베딩 모델 래퍼 — 모델마다 전처리/추론 방식이 달라 공통 인터페이스로 감쌈

    embedder = get_embedder("ViT-L/14", device)
    tensor = embedder.preprocess(pil_image)        # (3, H, W)
    vectors = embedder.encode(torch.stack(tensors))  # (N, dim) numpy

지원 모델 (EMBEDDING_MODELS 키):
    ViT-L/14                      OpenAI CLIP (운영 서버와 동일한 로딩/전처리)
    ViT-SO400M-14-SigLIP2-378     Google SigLIP 2 (open_clip, webli)
    dinov2_vitl14                 Meta DINOv2 ViT-L/14 (torch.hub)
"""

import numpy as np
import torch


class OpenAIClipEmbedder:
    def __init__(self, name, device):
        import clip
        self.model, self.preprocess = clip.load(name, device=device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def encode(self, batch):
        return self.model.encode_image(batch.to(self.device)).float().cpu().numpy()


class OpenClipEmbedder:
    def __init__(self, name, pretrained, device):
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=pretrained, device=device
        )
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def encode(self, batch):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            return self.model.encode_image(batch.to(self.device)).float().cpu().numpy()


class Dinov2Embedder:
    def __init__(self, name, device):
        from torchvision import transforms
        self.model = torch.hub.load("facebookresearch/dinov2", name).to(device).eval()
        self.device = device
        # 표준은 중앙 크롭이지만, 세로 사진 위아래가 잘리지 않도록 전체 이미지를 224x224로 리사이즈
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    @torch.no_grad()
    def encode(self, batch):
        # CLS 토큰 (최종 LayerNorm 적용) 임베딩
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            return self.model(batch.to(self.device)).float().cpu().numpy()


EMBEDDING_MODELS = {
    "ViT-L/14": lambda device: OpenAIClipEmbedder("ViT-L/14", device),
    "ViT-SO400M-14-SigLIP2-378": lambda device: OpenClipEmbedder("ViT-SO400M-14-SigLIP2-378", "webli", device),
    "dinov2_vitl14": lambda device: Dinov2Embedder("dinov2_vitl14", device),
}


def get_embedder(name, device):
    if name not in EMBEDDING_MODELS:
        raise ValueError(f"지원하지 않는 모델: {name} (지원: {list(EMBEDDING_MODELS)})")
    return EMBEDDING_MODELS[name](device)


def model_slug(name):
    """임베딩 폴더명: output/embeddings/{slug}/"""
    from pipeline.paths import embedding_slug
    return embedding_slug(name)
