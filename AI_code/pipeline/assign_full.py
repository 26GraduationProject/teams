"""
임베딩이 있는 모든 피드를 학습된 중심점으로 클러스터 할당 → upload_clusters.py에 넣을 수 있는 결과 파일 (DB 조회·쓰기 없음)

- 학습 결과(result_KMeans_k{K}.json)에 있는 피드는 그 값을 그대로 씀
- 학습 이후 임베딩된 피드(saved_features_all.npz, incremental/*.npz)는 같은 중심점으로 ClusterInference.assign() (운영 서버와 같은 코드)
- K-means를 다시 학습하지 않음: 다시 학습하면 클러스터 번호가 바뀌어 그 번호로 학습한 추천 모델을 쓸 수 없음
- 이미지 다운로드 없음: 임베딩이 없는 피드는 빠짐 (개수를 출력)

결과: output/model/{모델}/k{K}/result_full_k{K}.json  ({"metadata", "results": [{"feedId", "clusterId", "distance", "feedAiModelId", "source"}]})
실행: python pipeline/assign_full.py --model 3 --k 1000
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import glob
import json
from datetime import datetime

import numpy as np

from inference.cluster_inference import ClusterInference
from pipeline import paths

CHUNK = 20000


def load_embeddings(name):
    """(파일, feedId 목록, 벡터) — saved_features_all.npz 다음 incremental/*.npz. 겹치는 피드는 main에서 먼저 나온 것을 씀"""
    directory = paths.embedding_dir(name)
    for path in [paths.embedding_file(name), *sorted(glob.glob(os.path.join(directory, "incremental", "*.npz")))]:
        data = np.load(path, allow_pickle=True)
        yield path, [int(str(f).split("_")[1]) for f in data["filenames"]], data["features"]


def main(model_id, k):
    cfg = paths.MODELS[model_id]
    model_dir = paths.model_k_dir(model_id, k)
    with open(paths.result_json(model_id, k), encoding="utf-8") as f:
        trained = {r["feedId"]: r for r in json.load(f)["results"] if r.get("feedId") is not None}
    print(f"[{model_id}] {cfg['label']} K={k}: 학습 결과 {len(trained):,}개")
    inference = ClusterInference(model_dir)
    rows = {fid: {"feedId": fid, "clusterId": int(r["clusterId"]), "distance": r.get("distance"), "feedAiModelId": model_id, "source": "trained"}
            for fid, r in trained.items()}
    added = 0
    for path, ids, feats in load_embeddings(cfg["embedding"]):
        todo = [i for i, fid in enumerate(ids) if fid not in rows]
        print(f"  - {os.path.basename(path)}: 임베딩 {len(ids):,}개 중 새로 할당 {len(todo):,}개")
        for s in range(0, len(todo), CHUNK):
            part = todo[s:s + CHUNK]
            out = inference.assign(np.asarray(feats[part], dtype=np.float32))
            for i, cid, dist in zip(part, out["cluster_ids"], out["distances_to_center"]):
                rows[ids[i]] = {"feedId": ids[i], "clusterId": int(cid), "distance": round(float(dist), 6), "feedAiModelId": model_id, "source": "assigned"}
                added += 1
    results = sorted(rows.values(), key=lambda r: r["feedId"])
    path = os.path.join(model_dir, f"result_full_k{k}.json")
    meta = {"model": cfg["label"], "embedding": cfg["embedding"], "k": k, "createdAt": datetime.now().isoformat(timespec="seconds"),
            "trained": len(trained), "assigned": added, "total": len(results)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "results": results}, f, ensure_ascii=False)
    print(f"  → {path}: 전체 {len(results):,}개 (학습 {len(trained):,} + 할당 {added:,})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=int, default=3)
    parser.add_argument("--k", type=int, default=1000)
    args = parser.parse_args()
    main(args.model, args.k)
