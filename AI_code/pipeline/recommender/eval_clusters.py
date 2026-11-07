"""
유저별 클러스터 예측률 평가 (개별 피드가 아니라 클러스터 기준)

10/1 시점 데이터로 유저별 상위 N개 클러스터를 예측 → 10/1~10/30 실제 연락의 클러스터와 비교
    예측률@N  유저의 실제 연락 중 예측한 상위 N개 클러스터에 속한 비율 (유저마다 하나의 값)
    적중@N    실제 연락 클러스터가 상위 N개에 하나라도 있는지
비교: v2(사람 조건 포함), v1, 행동 횟수, 유저 유형별 인기

결과: output/recommender/mix_k1000_v2/cluster_eval.json, user_prediction_rates.csv (유저별 값),
      user_eval.json (유저별 실제 연락 클러스터와 예측 순위, 뷰어 /prediction 페이지용)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import csv
import json

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import FEATURES, build_cluster_table
from pipeline.recommender.train import TEST_END, TEST_SNAPSHOT, baseline_dists, build_groups, softmax

K = 1000
TOP_NS = [3, 7, 20, 50]
BOOTSTRAP = 1000
V1_FEATURES = FEATURES.index("user_type") + 1  # v1은 앞쪽 특징만 사용


def main():
    ds = load_dataset(K)
    table = build_cluster_table(ds)
    groups = build_groups(ds, table, TEST_SNAPSHOT, TEST_END)
    v2 = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_v2", "model.txt"))
    v1 = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}", "model.txt"))

    methods = ["v2", "v1", "count", "type_popular"]
    rate = {m: {n: [] for n in TOP_NS} for m in methods}
    hit = {m: {n: [] for n in TOP_NS} for m in methods}
    rows, details = [], {}
    for r, target, _ in groups:
        dists = baseline_dists(r)
        dists["v2"] = softmax(v2.predict(r.X))
        dists["v1"] = softmax(v1.predict(r.X[:, :V1_FEATURES]))
        for m in methods:
            order = np.argsort(-dists[m])
            for n in TOP_NS:
                top = target[order[:n]]
                rate[m][n].append(float(top.sum()))
                hit[m][n].append(float(top.sum() > 0))
        rows.append({"userId": r.user, "type": ds.type_of.get(r.user), "contactClusters": int((target > 0).sum()),
                     **{f"rate@{n}": round(rate["v2"][n][-1], 4) for n in TOP_NS}})
        order = np.argsort(-dists["v2"])
        rank_of = {int(i): pos + 1 for pos, i in enumerate(order)}
        details[str(r.user)] = {
            **rows[-1],
            "baselineRate@20": round(rate["count"][20][-1], 4),
            "actual": sorted(({"clusterId": r.clusters[i], "share": round(float(target[i]), 4), "rank": rank_of[int(i)]}
                              for i in np.flatnonzero(target > 0)), key=lambda x: x["rank"]),
            "predicted": [{"clusterId": r.clusters[i], "ratio": round(float(dists["v2"][i] / dists["v2"][order[:20]].sum()), 4),
                           "hit": bool(target[i] > 0)} for i in order[:20]],
        }

    n_users = len(groups)
    idx = np.random.default_rng(42).integers(0, n_users, size=(BOOTSTRAP, n_users))
    out = {"users": n_users, "k": K, "summary": {}, "v2Vs": {}, "byType": {}}
    for m in methods:
        out["summary"][m] = {}
        for n in TOP_NS:
            a = np.array(rate[m][n])
            out["summary"][m][n] = {"rateMean": round(float(a.mean()), 4), "rateMedian": round(float(np.median(a)), 4),
                                    "hitUsers": round(float(np.mean(hit[m][n])), 4)}
    for ref in methods[1:]:
        out["v2Vs"][ref] = {}
        for n in TOP_NS:
            d = np.array(rate["v2"][n]) - np.array(rate[ref][n])
            b = d[idx].mean(axis=1)
            out["v2Vs"][ref][n] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    types = np.array([str(x["type"]) for x in rows])
    for t in sorted(set(types)):
        mask = types == t
        out["byType"][t] = {"users": int(mask.sum()), **{m: {n: round(float(np.array(rate[m][n])[mask].mean()), 4) for n in (7, 20)} for m in ("v2", "count")}}
    a = np.array(rate["v2"][20])
    out["v2Rate20Distribution"] = {"0%": round(float((a == 0).mean()), 4), "0-25%": round(float(((a > 0) & (a < .25)).mean()), 4),
                                   "25-50%": round(float(((a >= .25) & (a < .5)).mean()), 4), "50-100%": round(float((a >= .5).mean()), 4)}
    model_dir = os.path.join(OUT_DIR, f"mix_k{K}_v2")
    with open(os.path.join(model_dir, "cluster_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(model_dir, "user_eval.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False)
    with open(os.path.join(model_dir, "user_prediction_rates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: out[k] for k in ("users", "summary", "v2Vs", "byType", "v2Rate20Distribution")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
