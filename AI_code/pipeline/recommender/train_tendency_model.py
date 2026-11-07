"""
AI 모델 3: 성향을 입력으로 넣고, 성향별로 고르는 클러스터 수를 다르게 하는 LightGBM (K=1000)

두 버전
    message   입력 34개(행동 + 연락 + 프로필) + 성향, 목표는 연락
    behavior  입력 14개(행동만) + 성향, 목표는 활동. 클러스터 수 결정까지 연락을 쓰지 않음

학습은 train.py와 같은 스냅샷 (7/1~8/15 학습, 9/1 조기 종료, 이후 합쳐서 재학습 → 9/15까지 사용)
클러스터 수: 9/15~10/1 예측률로 결정. 유저 평균 BUDGETS개 안에서 5개씩 늘리며 이득이 가장 큰 성향에 배정
평가: 10/1 시점 예측 → 10/30까지. 같은 평균 개수를 모두에게 똑같이 고르는 기존 모델(v2, v3 · 행동만)과 유저별 차이 비교

결과: output/recommender/mix_k1000_v4_{message,behavior}/model.txt, mix_k1000_v4/tendency_models.json (뷰어 /prediction)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import pickle
from collections import defaultdict
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import CACHE, OUT_DIR, load_dataset, log
from pipeline.recommender.eval_metrics import action_labels, contact_labels
from pipeline.recommender.features import FEATURES, SnapshotStats, build_cluster_table, user_rows
from pipeline.recommender.tendency import K, TENDENCY_POLICY, TendencyRecommender
from pipeline.recommender.train import (BEHAVIOR_FEATURES, BOOTSTRAP, CATEGORICAL, HORIZON, MAX_ROUNDS, PARAMS, TEST_END, TEST_SNAPSHOT,
                                        TRAIN_SNAPSHOTS, VAL_SNAPSHOT, build_groups, ce_metric, softmax_objective)

LABELS = list(TENDENCY_POLICY)
CODE = {l: i for i, l in enumerate(LABELS)}
NAMES = [*FEATURES, "user_tendency"]
HOLDOUT = (datetime(2026, 9, 15), datetime(2026, 10, 1))
BUDGETS = [20, 50]
STEP, MIN_N, MAX_N = 5, 5, 300
VERSIONS = {
    "message": {"drop": [], "target": "contact", "flat": "v2"},
    "behavior": {"drop": [f for f in FEATURES if f not in BEHAVIOR_FEATURES], "target": "behavior", "flat": "v3_behavior_only"},
}


def with_tendency(r, label):
    return np.column_stack([r.X, np.full(len(r.X), CODE[label], dtype=np.float32)])


def add_tendency(groups, rec):
    for r, _, _ in groups:
        r.X = with_tendency(r, rec.tendency(r.user)["label"])
    return groups


def snapshot_groups(ds, table, s, until, cfg):
    groups = build_groups(ds, table, s, until, cfg["drop"], cfg["target"])
    return add_tendency(groups, TendencyRecommender(K, as_of=s, ds=ds))


def to_lgb(groups, reference=None):
    usable = [g for g in groups if g[1].sum() > 0]
    sizes = [len(g[0].clusters) for g in usable]
    data = lgb.Dataset(np.vstack([g[0].X for g in usable]), label=np.concatenate([g[1] / g[1].sum() for g in usable]), group=sizes,
                       feature_name=NAMES, categorical_feature=[*CATEGORICAL, "user_tendency"], reference=reference, free_raw_data=False)
    return data, np.cumsum([0, *sizes])


def train(ds, table, cfg, out_dir):
    train_groups = []
    for s in TRAIN_SNAPSHOTS:
        train_groups += snapshot_groups(ds, table, s, s + HORIZON, cfg)
    val_groups = snapshot_groups(ds, table, VAL_SNAPSHOT, VAL_SNAPSHOT + HORIZON, cfg)
    train_data, train_off = to_lgb(train_groups)
    val_data, val_off = to_lgb(val_groups, reference=train_data)
    train_ce, val_ce = ce_metric(train_off), ce_metric(val_off)

    def feval(preds, data):
        return (val_ce if data is val_data else train_ce)(preds, data)

    model = lgb.train({**PARAMS, "objective": softmax_objective(train_off), "metric": "None"}, train_data, num_boost_round=MAX_ROUNDS,
                      valid_sets=[val_data], valid_names=["val"], feval=feval, callbacks=[lgb.early_stopping(50, verbose=False)])
    log(f"  - 최적 반복 {model.best_iteration}")
    all_data, all_off = to_lgb(train_groups + val_groups)
    final = lgb.train({**PARAMS, "objective": softmax_objective(all_off), "metric": "None"}, all_data, num_boost_round=model.best_iteration)
    final.save_model(os.path.join(out_dir, "model.txt"))
    return final, model.best_iteration


def choose_counts(model, groups):
    """성향별 평균 예측률 곡선으로 평균 개수(BUDGETS) 안에서 성향별 클러스터 수 배분"""
    sums, n = defaultdict(lambda: np.zeros(MAX_N + 1)), defaultdict(int)
    for r, t, _ in groups:
        if t.sum() <= 0:
            continue
        label = LABELS[int(r.X[0, -1])]
        hit = np.cumsum(t[np.argsort(-model.predict(r.X))]) / t.sum()
        sums[label][1:] += hit[:MAX_N]
        n[label] += 1
    curves = {l: sums[l] / n[l] for l in n}
    total = sum(n.values())
    out = {}
    for budget in BUDGETS:
        counts = {l: MIN_N for l in curves}
        while True:
            options = [(curves[l][counts[l] + STEP] - curves[l][counts[l]], l) for l in curves
                       if counts[l] + STEP <= MAX_N and sum(n[x] * counts[x] for x in curves) + n[l] * STEP <= budget * total]
            if not options:
                break
            counts[max(options)[1]] += STEP
        out[budget] = counts
    return out, {l: {"users": n[l], "rate": {str(v): round(float(curves[l][v]), 4) for v in (5, 20, 50, 100, 200, 300)}} for l in curves}


def evaluate(ds, table, models, counts):
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)
    labels = {
        "contact_10m": contact_labels(raw, ds, timedelta(minutes=10)),
        "contact_1h": contact_labels(raw, ds, timedelta(hours=1)),
        "contact_1d": contact_labels(raw, ds, timedelta(days=1)),
        "scrap": action_labels(raw, ds, "scraps"),
        "like": action_labels(raw, ds, "likes"),
    }
    stats = SnapshotStats(ds, TEST_SNAPSHOT)
    rec = TendencyRecommender(K, as_of=TEST_SNAPSHOT, ds=ds)
    flat = {v: lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_{VERSIONS[v]['flat']}", "model.txt")) for v in VERSIONS}
    users = set().union(*[set(v) for v in labels.values()])
    log(f"예측할 유저 {len(users):,}명")
    orders, tendency, index = {}, {}, None
    for u in users:
        r = user_rows(ds, table, stats, u)
        tendency[u] = rec.tendency(u)["label"]
        X = with_tendency(r, tendency[u])
        index = index or {c: i for i, c in enumerate(r.clusters)}
        orders[u] = {**{v: np.argsort(-models[v].predict(X))[:MAX_N] for v in VERSIONS},
                     **{f"flat_{v}": np.argsort(-flat[v].predict(r.X))[:MAX_N] for v in VERSIONS}}

    results, rng = {}, np.random.default_rng(42)
    for name, lab in labels.items():
        us = [u for u in lab if sum(lab[u].values()) > 0]
        per = defaultdict(list)
        for u in us:
            total = sum(lab[u].values())
            target = np.zeros(len(index), dtype=np.float32)
            for c, v in lab[u].items():
                if c in index:
                    target[index[c]] = v / total
            for v in VERSIONS:
                for budget in BUDGETS:
                    top = target[orders[u][v][:counts[v][budget][tendency[u]]]].sum()
                    base = target[orders[u][f"flat_{v}"][:budget]].sum()
                    per[(v, budget, "recall")].append(float(top))
                    per[(v, budget, "hit")].append(float(top > 0))
                    per[(v, budget, "flatRecall")].append(float(base))
                    per[(v, budget, "flatHit")].append(float(base > 0))
                    per[(v, budget, "clusters")].append(counts[v][budget][tendency[u]])
        idx = rng.integers(0, len(us), size=(BOOTSTRAP, len(us)))
        tags = np.array([tendency[u] for u in us])
        out = {"users": len(us), "mean": {}, "versus": {}, "meanClusters": {}, "byTendency": {}}
        for v in VERSIONS:
            out["mean"][v] = {f"{m}@{b}": round(float(np.mean(per[(v, b, m)])), 4) for b in BUDGETS for m in ("recall", "hit")}
            out["versus"][v], out["meanClusters"][v], out["byTendency"][v] = {}, {}, {}
            for b in BUDGETS:
                d = np.array(per[(v, b, "recall")]) - np.array(per[(v, b, "flatRecall")])
                boots = d[idx].mean(axis=1)
                out["versus"][v][str(b)] = [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
                out["meanClusters"][v][str(b)] = round(float(np.mean(per[(v, b, "clusters")])), 1)
                out["byTendency"][v][str(b)] = {
                    l: {"users": int((tags == l).sum()), "clusters": counts[v][b][l],
                        "recall": round(float(np.array(per[(v, b, "recall")])[tags == l].mean()), 4),
                        "flatRecall": round(float(np.array(per[(v, b, "flatRecall")])[tags == l].mean()), 4)}
                    for l in LABELS if (tags == l).any()}
        results[name] = out
    return results


def main():
    ds = load_dataset(K)
    table = build_cluster_table(ds)
    models, counts, holdout, iters = {}, {}, {}, {}
    for v, cfg in VERSIONS.items():
        log(f"[{v}] 학습")
        out_dir = os.path.join(OUT_DIR, f"mix_k{K}_v4_{v}")
        os.makedirs(out_dir, exist_ok=True)
        models[v], iters[v] = train(ds, table, cfg, out_dir)
        log(f"[{v}] 클러스터 수 결정")
        groups = snapshot_groups(ds, table, *HOLDOUT, cfg)
        counts[v], holdout[v] = choose_counts(models[v], groups)
        log(f"  - {counts[v]}")
    log("평가")
    out = {"k": K, "period": [TEST_SNAPSHOT.isoformat(), TEST_END.isoformat()], "holdout": [str(x) for x in HOLDOUT], "budgets": BUDGETS,
           "iterations": iters, "counts": counts, "holdoutCurves": holdout, "labels": evaluate(ds, table, models, counts)}
    out_dir = os.path.join(OUT_DIR, f"mix_k{K}_v4")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tendency_models.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log("저장 완료")
    c = out["labels"]["contact_10m"]
    print(json.dumps({"counts": counts, "mean": c["mean"], "versus": c["versus"], "meanClusters": c["meanClusters"], "byTendency": c["byTendency"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
