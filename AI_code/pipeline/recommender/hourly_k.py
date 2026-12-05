"""1시간 단위 K 탐색: hourly_eval.py와 같은 720개 시각·같은 평가 유저로 K마다 연락 모델(k_search/k{K}, seed 42)을 채점

K=100·K=1000·최신순은 hourly_eval.py 결과(hourly/rows/)를 그대로 씀 (같은 시각은 같은 유저라 짝 비교 가능)
결과: output/recommender/hourly/k/rows/k{K}/{시각}.json, output/recommender/hourly/k/result.json

반응 모델: --reaction-k 10 → reaction/k10/{no_contact, behavior_only}를 같은 시각·유저로 채점 (rows/react_a_k10/, rows/react_b_k10/)
실행: PYTHONPATH=. python pipeline/recommender/hourly_k.py [--ks 4,6,...] [--reaction-k 10] [--workers 10] [--summarize]
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import dataclasses
import json
import multiprocessing as mp
import time
from datetime import datetime

import numpy as np

from pipeline.recommender import hourly_eval as he
from pipeline.recommender.data import OUT_DIR, load_dataset, load_raw, log

KS = [4, 6, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]
REUSED = {100: "k100_contact", 1000: "k1000_adopted"}   # hourly_eval 결과에서 가져오는 K
K_DIR = os.path.join(he.RESULT_DIR, "k")
_shared = {}


REACTION_VERSIONS = {"a": "no_contact", "b": "behavior_only"}


def row_path(k, h):
    """k: 정수 = K별 연락 모델, 문자열 = 반응 모델 (react_a_k10 등)"""
    return os.path.join(K_DIR, "rows", k if isinstance(k, str) else f"k{k}", he.kst_key(h).replace(" ", "_") + ".json")


def model_of(key):
    """채점할 모델 → (K, 모델 폴더)"""
    if isinstance(key, str):
        ver, k = key.split("_")[1], int(key.rsplit("_k", 1)[1])
        return k, f"reaction/k{k}/{REACTION_VERSIONS[ver]}"
    return key, f"k_search/k{key}"


def dataset_for(ds, k):
    c = np.load(os.path.join(OUT_DIR, "k_search", f"k{k}", "centroids.npy")).astype(np.float32)
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    labels = {}
    for i in range(0, len(ds.feed_ids), 50000):
        part = np.argmax(ds.embeddings[i:i + 50000] @ c.T, axis=1)
        labels.update(zip(ds.feed_ids[i:i + 50000].tolist(), part.tolist()))
    return dataclasses.replace(ds, cluster_of={int(f): int(x) for f, x in labels.items()})


def run_task(task):
    key, h = task
    path = row_path(key, h)
    if os.path.exists(path):
        return task, None
    from pipeline.recommender.search_k import recommender_for
    start = time.time()
    k, model_dir = model_of(key)
    ds = _shared["dsk"][k]
    c_users, sent, r_users, every, direct = he.cases_for(_shared["base"], _shared["msgs"], h)
    rec = recommender_for(ds, k, model_dir, as_of=h)
    lists = {u: [f["feedId"] for f in rec.recommend(u, he.LIST_N, 50)["feeds"]] for u in sorted(set(c_users) | set(r_users))}
    out = he.score(ds.owner_of, lists, c_users, sent, r_users, every, direct)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"k": k, "model": model_dir, "hour": he.kst_key(h), "seconds": round(time.time() - start, 1), "rows": out}, f)
    return task, round(time.time() - start, 1)


def record(row):
    os.makedirs(K_DIR, exist_ok=True)
    with open(os.path.join(K_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")


def summarize():
    base = {}
    for name in sorted(os.listdir(he.ROWS_DIR)):
        with open(os.path.join(he.ROWS_DIR, name), encoding="utf-8") as f:
            r = json.load(f)
        base[r["hour"]] = r["methods"]
    hours = sorted(base)
    rows = {"latest": {h: base[h]["latest"] for h in hours}}
    for k, m in REUSED.items():
        rows[k] = {h: base[h][m] for h in hours}
    for k in KS:
        d = os.path.join(K_DIR, "rows", f"k{k}")
        if not os.path.isdir(d):
            continue
        got = {}
        for name in os.listdir(d):
            with open(os.path.join(d, name), encoding="utf-8") as f:
                r = json.load(f)
            got[r["hour"]] = r["rows"]
        if len(got) == len(hours):   # 720시간이 다 끝난 K만
            rows[k] = got
    metrics = list(base[hours[0]]["latest"])
    days = sorted({h[:10] for h in hours})
    di = {d: i for i, d in enumerate(days)}
    idx = np.random.default_rng(42).integers(0, len(days), size=(2000, len(days)))

    def sums(r, key):
        s, n = np.zeros(len(days)), np.zeros(len(days))
        for h in hours:
            v = r[h][key]
            s[di[h[:10]]] += sum(v)
            n[di[h[:10]]] += len(v)
        return s, n

    agg = {name: {key: sums(r, key) for key in metrics} for name, r in rows.items()}
    mean = {name: {key: float(a[key][0].sum() / max(a[key][1].sum(), 1)) for key in metrics} for name, a in agg.items()}
    ks = sorted(k for k in rows if k != "latest")
    search = [k for k in ks if k != 1000]
    depths = he.DEPTHS
    best = {key: max(search, key=lambda k: mean[k][key]) for key in metrics}
    # 지표별 종합 최고: 상위 20~100 각 깊이에서 최고 대비 비율의 평균
    best_all = {fam: max(search, key=lambda k: np.mean([mean[k][f"{fam}@{d}"] / max(mean[best[f"{fam}@{d}"]][f"{fam}@{d}"], 1e-9) for d in depths]))
                for fam in ("contact", "react", "direct")}

    def ci(a, b, key):
        s = agg[a][key][0] - agg[b][key][0]
        n = agg[a][key][1]
        bs = s[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
        return [round(float(s.sum() / max(n.sum(), 1)), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

    out_rows = []
    for k in ks:
        row = {"k": k, **{key: round(mean[k][key], 4) for key in metrics}}
        for key in metrics:
            row[f"vsLatest:{key}"] = ci(k, "latest", key)
            if k != 1000:
                row[f"vsK1000:{key}"] = ci(k, 1000, key)
            fam = key.split("@")[0]
            if k != best_all[fam] and k != 1000:
                row[f"vsBestAll:{key}"] = ci(k, best_all[fam], key)
        out_rows.append(row)
    out = {"settings": {"hours": len(hours), "ks": ks, "pending": [k for k in KS if k not in rows], "depths": depths, "cap": he.CAP,
                        "reused": {str(k): m for k, m in REUSED.items()}},
           "latest": {key: round(mean["latest"][key], 4) for key in metrics},
           "cases": {"contact": int(agg["latest"]["contact@20"][1].sum()), "react": int(agg["latest"]["react@20"][1].sum())},
           "best": best, "bestAll": best_all, "ks": out_rows, "updatedAt": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(K_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    record({"event": "summary", "ks": ks, "bestAll": best_all})
    log(f"요약: K {ks} · 종합 최고 연락 K={best_all['contact']}, 반응 K={best_all['react']}, 직접 반응 K={best_all['direct']}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default=",".join(map(str, KS)))
    parser.add_argument("--reaction-k", default=None, help="이 K(쉼표로 여러 개)의 반응 모델만 채점 (--ks 무시)")
    parser.add_argument("--reaction-versions", default="a,b", help="반응 모델 버전 a(no_contact)·b(behavior_only)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    keys = ([f"react_{v}_k{k}" for k in map(int, args.reaction_k.split(",")) for v in args.reaction_versions.split(",")]
            if args.reaction_k else [int(x) for x in args.ks.split(",") if x])
    ks = sorted({model_of(key)[0] for key in keys})
    raw = load_raw(cache=he.LIVE_CACHE)
    ds1000 = load_dataset(1000, raw=raw)
    dsk = {k: dataset_for(ds1000, k) for k in ks}
    log(f"K {len(ks)}개 클러스터 할당 완료")
    _shared.update(base=ds1000, dsk=dsk, msgs=he.hour_messages())
    tasks = [(key, h) for key in keys for h in he.HOURS if not os.path.exists(row_path(key, h))]
    record({"event": "start", "ks": keys, "tasks": len(tasks), "workers": args.workers})
    start, done = time.time(), 0
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=50) as pool:
        for (k, h), sec in pool.imap(run_task, tasks, chunksize=4):
            done += 1
            if he.kst_key(h).endswith("30 23"):
                log(f"  {k if isinstance(k, str) else f'K={k}'} 720시간 완료 · 전체 {done}/{len(tasks)} ({(time.time() - start) / 60:.0f}분)")
                summarize()
    summarize()


if __name__ == "__main__":
    main()
