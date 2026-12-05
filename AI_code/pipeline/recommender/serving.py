"""
운영 추천 (2026-12-05 채택): 연락 추천 K=100 · 반응 추천 K=30, 두 개만 운영

    contact  연락 추천: 클러스터 feedAiModel 5번 (SigLIP 2 · K=100), 모델 k_search/k100 (연락 정답으로 학습)
    react    반응 추천: 클러스터 feedAiModel 6번 (SigLIP 2 · K=30), 모델 reaction/k30/no_contact (반응 정답으로만 학습, 연락 입력 8개 뺌)

클러스터 번호 = K 탐색 중심점의 순서(0 ~ K-1). 실험과 같은 코사인 최근접 할당이라 DB feedCluster와 추천 모델이 보는 클러스터가 같음

처음 한 번 (export): 중심점을 output/model/{5,6}.*/k{K}/로 복사하고, 임베딩이 있는 피드 전부의 클러스터를
    result_full_k{K}.json으로 저장 → pipeline/upload_clusters.py --new --id 5|6 으로 DB에 올림 (이미지 다운로드 없음)
매일: pipeline/run_daily_batch.sh (새 피드 클러스터 → 유저별 클러스터)

데이터 캐시는 실험용(raw_cache.pkl)과 따로 output/recommender/serving/에 둠 (매일 갱신해도 실험 결과가 바뀌지 않게)

실행: python pipeline/recommender/serving.py export
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import dataclasses
import json
import shutil
from datetime import datetime

import numpy as np

from pipeline import paths
from pipeline.recommender.data import OUT_DIR, load_dataset, load_profiles, load_raw, log

SERVING = {
    "contact": {"feed_model_id": 5, "k": 100, "model_dir": "k_search/k100", "label": "연락 추천 · K=100"},
    "react": {"feed_model_id": 6, "k": 30, "model_dir": "reaction/k30/no_contact", "label": "반응 추천 · K=30"},
}
TOP_CLUSTERS = 50
SERVING_DIR = os.path.join(OUT_DIR, "serving")
RAW_CACHE = os.path.join(SERVING_DIR, "raw_cache.pkl")
PROFILE_CACHE = os.path.join(SERVING_DIR, "profile_cache.pkl")


def centroids_of(kind):
    """K 탐색 중심점 (정규화)"""
    c = np.load(os.path.join(OUT_DIR, "k_search", f"k{SERVING[kind]['k']}", "centroids.npy")).astype(np.float32)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)


def assign(feed_ids, vectors, centroids):
    out = {}
    for i in range(0, len(feed_ids), 50000):
        part = np.argmax(vectors[i:i + 50000] @ centroids.T, axis=1)
        out.update(zip(feed_ids[i:i + 50000].tolist(), part.tolist()))
    return {int(f): int(c) for f, c in out.items()}


def load_base(refresh=False):
    """운영용 데이터 (실험 캐시와 분리), 새 피드 임베딩 포함"""
    raw = load_raw(refresh, cache=RAW_CACHE)
    profiles = load_profiles(refresh, cache=PROFILE_CACHE)
    return load_dataset(1000, raw=raw, profiles=profiles, incremental=True)


def dataset_for(base, kind):
    """같은 데이터에 이 추천의 K로 클러스터만 다시 붙임"""
    return dataclasses.replace(base, cluster_of=assign(base.feed_ids, base.embeddings, centroids_of(kind)))


def recommender(base, kind, as_of=None):
    from pipeline.recommender.search_k import recommender_for
    cfg = SERVING[kind]
    end = as_of or max(a[-1][0] for a in base.actions.values() if a)
    return recommender_for(dataset_for(base, kind), cfg["k"], cfg["model_dir"], as_of=end)


def export():
    """중심점 복사 + 임베딩 있는 피드 전부의 클러스터 → upload_clusters.py용 결과 파일"""
    base_ids, base_vecs = None, None
    for kind, cfg in SERVING.items():
        mid, k = cfg["feed_model_id"], cfg["k"]
        out_dir = paths.serving_dir(mid)
        os.makedirs(out_dir, exist_ok=True)
        src = os.path.join(OUT_DIR, "k_search", f"k{k}", "centroids.npy")
        shutil.copy(src, os.path.join(out_dir, "centroids.npy"))
        c = np.load(src)
        with open(os.path.join(out_dir, "centroids_info.json"), "w", encoding="utf-8") as f:
            json.dump({"num_clusters": int(c.shape[0]), "feature_dimension": int(c.shape[1]), "cluster_ids": list(range(c.shape[0])),
                       "source": os.path.relpath(src, paths.ROOT)}, f, indent=1)
        if base_ids is None:
            from pipeline.recommender.data import load_incremental
            emb = np.load(paths.embedding_file(paths.MODELS[mid]["embedding"]), allow_pickle=True)
            base_ids = np.array([int(x.split("_")[1]) for x in emb["filenames"]])
            base_vecs = emb["features"].astype(np.float32)
            base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True) + 1e-9
            inc_ids, inc_vecs = load_incremental(paths.MODELS[mid]["embedding"])
            have = set(base_ids.tolist())
            keep = [i for i, x in enumerate(inc_ids.tolist()) if x not in have and not have.add(x)]
            if keep:
                base_ids, base_vecs = np.concatenate([base_ids, inc_ids[keep]]), np.concatenate([base_vecs, inc_vecs[keep]])
            log(f"임베딩 피드 {len(base_ids):,}개 (새 피드 {len(keep):,}개 포함)")
        labels = assign(base_ids, base_vecs, centroids_of(kind))
        path = os.path.join(out_dir, f"result_full_k{k}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"metadata": {"feedAiModelId": mid, "k": k, "kind": kind, "createdAt": datetime.now().isoformat(timespec="seconds"),
                                    "centroids": os.path.relpath(src, paths.ROOT)},
                       "results": [{"feedId": fid, "clusterId": cid, "feedAiModelId": mid} for fid, cid in labels.items()]}, f)
        sizes = np.bincount(list(labels.values()), minlength=k)
        log(f"[{kind}] feedAiModelId={mid} K={k}: 피드 {len(labels):,}개 → {os.path.relpath(path, paths.ROOT)} "
            f"(클러스터 크기 최소 {sizes.min():,} · 최대 {sizes.max():,})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export"])
    args = parser.parse_args()
    export()
