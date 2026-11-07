"""
최적 K값 탐색
저장된 임베딩(saved_features_all.npz)으로 K값별 지표를 계산해 그래프를 저장합니다.

실행:
    conda run -n grade_project python search_k.py
    conda run -n grade_project python search_k.py --k-values 100 200 300 500 700 1000
    conda run -n grade_project python search_k.py --output-dir output/analysis/search_k
"""

import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


FEATURES_PATH = "output/embeddings/ViT-L-14/saved_features_all.npz"
DEFAULT_K_VALUES = [10, 30, 50]
SILHOUETTE_SAMPLE = 5000   # 실루엣은 O(n²)이므로 샘플링


def load_features(path: str) -> np.ndarray:
    print(f"[load] {path}")
    data = np.load(path)
    features = data["features"].astype(np.float32)
    print(f"[load] shape={features.shape}")
    return features


def run_search(features: np.ndarray, k_values: list) -> dict:
    results = {k: {} for k in k_values}

    rng = np.random.default_rng()
    sample_idx = rng.choice(len(features), size=min(SILHOUETTE_SAMPLE, len(features)), replace=False)
    sample = features[sample_idx]

    for k in k_values:
        print(f"\n[K={k}] 학습 중...")
        t0 = time.time()

        km = MiniBatchKMeans(
            n_clusters=k,
            batch_size=4096,
            n_init=3,
            verbose=0,
        )
        labels_all = km.fit_predict(features)
        elapsed = time.time() - t0

        inertia = km.inertia_
        labels_sample = km.predict(sample)

        sil = silhouette_score(sample, labels_sample, metric="cosine", sample_size=None)
        db = davies_bouldin_score(sample, labels_sample)

        results[k] = {
            "inertia": inertia,
            "silhouette": sil,
            "davies_bouldin": db,
            "elapsed_sec": elapsed,
        }
        print(f"  inertia={inertia:.1f}  silhouette={sil:.4f}  DB={db:.4f}  ({elapsed:.1f}s)")

    return results


def plot_results(results: dict, output_dir: str):
    import os
    os.makedirs(output_dir, exist_ok=True)

    k_vals = sorted(results.keys())
    inertia   = [results[k]["inertia"]       for k in k_vals]
    silhouette = [results[k]["silhouette"]   for k in k_vals]
    db        = [results[k]["davies_bouldin"] for k in k_vals]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("K-Means K값 탐색 (all data)", fontsize=14)

    # 1) Elbow (inertia)
    ax = axes[0]
    ax.plot(k_vals, inertia, "bo-", linewidth=2, markersize=6)
    ax.set_title("Elbow — Inertia (낮을수록 좋음)")
    ax.set_xlabel("K")
    ax.set_ylabel("Inertia")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
    ax.grid(True, alpha=0.3)

    # 2) Silhouette (높을수록 좋음)
    ax = axes[1]
    ax.plot(k_vals, silhouette, "go-", linewidth=2, markersize=6)
    best_k_sil = k_vals[int(np.argmax(silhouette))]
    ax.axvline(best_k_sil, color="red", linestyle="--", alpha=0.6, label=f"best K={best_k_sil}")
    ax.set_title("Silhouette Score (높을수록 좋음)")
    ax.set_xlabel("K")
    ax.set_ylabel("Score")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3) Davies-Bouldin (낮을수록 좋음)
    ax = axes[2]
    ax.plot(k_vals, db, "ro-", linewidth=2, markersize=6)
    best_k_db = k_vals[int(np.argmin(db))]
    ax.axvline(best_k_db, color="blue", linestyle="--", alpha=0.6, label=f"best K={best_k_db}")
    ax.set_title("Davies-Bouldin Index (낮을수록 좋음)")
    ax.set_xlabel("K")
    ax.set_ylabel("Index")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "search_k.png")
    plt.savefig(out_path, dpi=150)
    print(f"\n[결과] 그래프 저장: {out_path}")
    print(f"[결과] Silhouette 최적 K={best_k_sil},  Davies-Bouldin 최적 K={best_k_db}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default=FEATURES_PATH)
    parser.add_argument("--k-values", type=int, nargs="+", default=DEFAULT_K_VALUES)
    parser.add_argument("--output-dir", default="output/analysis/search_k")
    args = parser.parse_args()

    features = load_features(args.features)
    results = run_search(features, sorted(args.k_values))
    plot_results(results, args.output_dir)
