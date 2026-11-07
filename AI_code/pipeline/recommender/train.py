"""
유저별 클러스터 배분 비율 모델 학습·평가 (LightGBM + 유저 단위 softmax 교차 엔트로피)

스냅샷 시점 s 이전 데이터로 특징을 만들고, 이후 horizon 동안 연락의 클러스터 비율을 맞히도록 학습.
    학습 스냅샷: 7/1, 7/15, 8/1, 8/15   검증: 9/1 (반복 수·온도 결정)   테스트: 10/1 (10/30까지, 마지막에 한 번만)

평가 (테스트 유저 평균, 상위 N개로 잘라 다시 합 1로 만든 비율 기준):
    mass@N    비율대로 추천했을 때 실제 연락 클러스터에 배정된 비중 = Σ 비율(c) × 실제 비율(c)
    recall@N  실제 연락 중 상위 N개 클러스터에 포함된 비율
    ce        교차 엔트로피 (낮을수록 좋음)
    top1      가장 큰 비율 (쏠림 정도)

--no-contact-stats: 클러스터 단위 연락 통계(전환율 배수, 연락 수, 연락 비중, 유형별 연락 비중)를 입력에서 제외
    → mix_k{K}_v2_nocontact/ 에 저장. 값을 상수로 두므로 트리가 사용하지 않음
--behavior-input: 입력을 유저 행동에서 나온 값으로 제한 (연락·프로필·유저 유형 제외, 목표는 연락) → mix_k{K}_v3_behavior_input/
--behavior-only: 위와 같은 입력 + 목표도 미래 행동 비율 (연락을 전혀 쓰지 않음) → mix_k{K}_v3_behavior_only/

실행: python pipeline/recommender/train.py --k 500
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import FEATURES, SnapshotStats, build_cluster_table, future_behavior_labels, future_labels, user_rows

HORIZON = timedelta(days=14)
TRAIN_SNAPSHOTS = [datetime(2026, 7, 1), datetime(2026, 7, 15), datetime(2026, 8, 1), datetime(2026, 8, 15)]
VAL_SNAPSHOT = datetime(2026, 9, 1)
TEST_SNAPSHOT = datetime(2026, 10, 1)
TEST_END = datetime(2026, 10, 31)
TOP_NS = [3, 7, 20]
BOOTSTRAP = 1000
CATEGORICAL = ["user_type", "user_sex", "user_pay"]
MODEL_VERSION = "v2"  # v2: 사람 조건(지역·분야·페이·성별·유형) 추가. v1 결과는 mix_k{K}/ 에 보관
PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbosity": -1, "num_threads": 16, "seed": 42}
MAX_ROUNDS = 1000
BEHAVIOR_FEATURES = ["log_view", "log_like", "log_comment", "log_scrap", "share", "rank_pct", "log_recent14", "log_recent30",
                     "log_days_since_last", "cos_user", "cos_recent", "log_cluster_views", "log_user_actions", "log_user_clusters"]
BEHAVIOR_TRAIN_USERS = 3000  # 행동 목표는 유저가 많아 스냅샷당 표본만 사용
CONTACT_STAT_FEATURES = ["conversion_multiplier", "log_cluster_contacts", "global_contact_share", "type_contact_share"]


def softmax(x):
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def build_groups(ds, table, s, until, drop_features=(), target="contact"):
    """(UserRows, 정답 벡터, 정답 중 후보 밖 비율) 목록"""
    stats = SnapshotStats(ds, s)
    labels = future_labels(ds, s, until) if target == "contact" else future_behavior_labels(ds, s, until)
    if target == "behavior" and len(labels) > BEHAVIOR_TRAIN_USERS:
        picked = np.random.default_rng(42).choice(sorted(labels), BEHAVIOR_TRAIN_USERS, replace=False)
        labels = {int(u): labels[int(u)] for u in picked}
    groups = []
    for user, y in labels.items():
        r = user_rows(ds, table, stats, user)
        if r is None:
            continue
        for name in drop_features:
            r.X[:, FEATURES.index(name)] = 0.0
        target = np.array([y.get(c, 0.0) for c in r.clusters], dtype=np.float32)
        groups.append((r, target, 1.0 - float(target.sum())))
    log(f"  - 스냅샷 {s:%m-%d}: 유저 {len(groups):,}명, 행 {sum(len(g[0].clusters) for g in groups):,}")
    return groups


def to_lgb(groups, reference=None):
    usable = [g for g in groups if g[1].sum() > 0]
    X = np.vstack([g[0].X for g in usable])
    y = np.concatenate([g[1] / g[1].sum() for g in usable])
    sizes = [len(g[0].clusters) for g in usable]
    data = lgb.Dataset(X, label=y, group=sizes, feature_name=FEATURES, categorical_feature=CATEGORICAL,
                       reference=reference, free_raw_data=False)
    return data, np.cumsum([0, *sizes])


def softmax_objective(offsets):
    def fn(preds, data):
        y = data.get_label()
        grad, hess = np.zeros_like(preds), np.zeros_like(preds)
        for a, b in zip(offsets[:-1], offsets[1:]):
            p = softmax(preds[a:b])
            grad[a:b] = p - y[a:b]
            hess[a:b] = np.maximum(p * (1 - p), 1e-3)
        return grad, hess
    return fn


def ce_metric(offsets):
    def fn(preds, data):
        y = data.get_label()
        loss = sum(-(y[a:b] * np.log(softmax(preds[a:b]) + 1e-9)).sum() for a, b in zip(offsets[:-1], offsets[1:]))
        return "softmax_ce", loss / (len(offsets) - 1), False
    return fn


def baseline_dists(r):
    def norm(v, fallback):
        return v / v.sum() if v.sum() > 0 else fallback
    pop = norm(r.popular + 1e-3, np.full(len(r.popular), 1 / len(r.popular)))
    return {
        "popular": pop,
        "type_popular": norm(r.type_popular, pop),
        "count": norm(r.counts, pop),
        "count_x_conversion": norm(r.counts * r.multiplier, pop),
    }


def metrics_for(p, target, outside):
    out = {}
    order = np.argsort(-p)
    for n in TOP_NS:
        top = order[:n]
        ratio = p[top] / p[top].sum()
        out[f"mass@{n}"] = float((ratio * target[top]).sum())
        out[f"recall@{n}"] = float(target[top].sum())
    smooth = 0.99 * p + 0.01 / len(p)
    out["ce"] = float(-(target * np.log(smooth)).sum() - outside * np.log(0.01 / len(p)))
    out["top1"] = float(p.max())
    return out


def evaluate(groups, model, temperature):
    per_method = {}
    for r, target, outside in groups:
        dists = baseline_dists(r)
        if model is not None:
            dists["model"] = softmax(model.predict(r.X) / temperature)
        for m, p in dists.items():
            per_method.setdefault(m, []).append(metrics_for(p, target, outside))
    return per_method


def summarize(per_method, groups):
    keys = list(next(iter(per_method.values()))[0])
    arr = {m: {k: np.array([x[k] for x in v]) for k in keys} for m, v in per_method.items()}
    n = len(groups)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(BOOTSTRAP, n))
    types = np.array([str(r.X[0, FEATURES.index("user_type")]) for r, _, _ in groups])
    out = {"users": n, "outsideCandidates": round(float(np.mean([g[2] for g in groups])), 4),
           "mean": {m: {k: round(float(a.mean()), 4) for k, a in v.items()} for m, v in arr.items()}, "modelVs": {}}
    if "model" in arr:
        for ref in ("count", "count_x_conversion", "type_popular"):
            out["modelVs"][ref] = {}
            for k in ("mass@7", "mass@20", "recall@7", "recall@20", "ce"):
                d = arr["model"][k] - arr[ref][k]
                boots = d[idx].mean(axis=1)
                out["modelVs"][ref][k] = [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    return out


def choose_temperature(groups, model):
    best = (None, np.inf)
    for t in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
        ce = np.mean([metrics_for(softmax(model.predict(r.X) / t), target, outside)["ce"] for r, target, outside in groups])
        if ce < best[1]:
            best = (t, float(ce))
    return best[0]


def main(k, no_contact_stats=False, behavior_input=False, behavior_only=False):
    drop = CONTACT_STAT_FEATURES if no_contact_stats else []
    name = f"mix_k{k}_{MODEL_VERSION}" + ("_nocontact" if no_contact_stats else "")
    if behavior_input or behavior_only:
        drop = [f for f in FEATURES if f not in BEHAVIOR_FEATURES]
        name = f"mix_k{k}_v3_behavior_" + ("only" if behavior_only else "input")
    target = "behavior" if behavior_only else "contact"
    out_dir = os.path.join(OUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    ds = load_dataset(k)
    table = build_cluster_table(ds)
    log("특징 만들기")
    train_groups = []
    for s in TRAIN_SNAPSHOTS:
        train_groups += build_groups(ds, table, s, s + HORIZON, drop, target)
    val_groups = build_groups(ds, table, VAL_SNAPSHOT, VAL_SNAPSHOT + HORIZON, drop, target)
    test_groups = build_groups(ds, table, TEST_SNAPSHOT, TEST_END, drop)

    log("학습")
    train_data, train_off = to_lgb(train_groups)
    val_data, val_off = to_lgb(val_groups, reference=train_data)
    train_ce, val_ce = ce_metric(train_off), ce_metric(val_off)

    def feval(preds, data):
        return (val_ce if data is val_data else train_ce)(preds, data)

    params = {**PARAMS, "objective": softmax_objective(train_off), "metric": "None"}
    model = lgb.train(params, train_data, num_boost_round=MAX_ROUNDS, valid_sets=[val_data], valid_names=["val"], feval=feval,
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)])
    model.save_model(os.path.join(out_dir, "model_train.txt"))  # 학습 스냅샷만 사용 (검증 시점 평가용)
    temperature = choose_temperature(val_groups, model)
    log(f"  - 최적 반복 {model.best_iteration}, 온도 {temperature}")

    log("평가 (검증 / 테스트)")
    results = {"k": k, "bestIteration": model.best_iteration, "temperature": temperature,
               "val": summarize(evaluate(val_groups, model, temperature), val_groups),
               "test": summarize(evaluate(test_groups, model, temperature), test_groups),
               "importance": sorted(zip(FEATURES, model.feature_importance("gain").round(1).tolist()), key=lambda x: -x[1])}

    log("최종 모델 저장 (학습+검증 데이터, 같은 반복 수)")
    all_data, all_off = to_lgb(train_groups + val_groups)
    final = lgb.train({**PARAMS, "objective": softmax_objective(all_off), "metric": "None"}, all_data, num_boost_round=model.best_iteration)
    final.save_model(os.path.join(out_dir, "model.txt"))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    t = results["test"]
    log(f"테스트 유저 {t['users']:,}명, 후보 밖 연락 비율 {t['outsideCandidates']:.1%}")
    for m, v in t["mean"].items():
        log(f"  {m:20s} " + " ".join(f"{k2} {v[k2]:.4f}" for k2 in ("mass@7", "mass@20", "recall@7", "recall@20", "ce", "top1")))
    log(f"  모델 차이: {json.dumps(t['modelVs'], ensure_ascii=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--no-contact-stats", action="store_true")
    parser.add_argument("--behavior-input", action="store_true")
    parser.add_argument("--behavior-only", action="store_true")
    args = parser.parse_args()
    main(args.k, args.no_contact_stats, args.behavior_input, args.behavior_only)
