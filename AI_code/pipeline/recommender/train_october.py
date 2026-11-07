"""
10/1~10/30 데이터를 학습에 넣고, 그 뒤 기간(10/31~데이터 끝)으로 평가 (K=1000)

1. AI 모델 재학습 (v2, v3 행동만)
    학습 스냅샷: 7/1 ~ 10/1 (보름 간격)   검증: 10/15 (반복 수 결정)   최종 모델: 학습+검증을 같은 반복 수로 다시 학습
    → 기존 모델(9/15까지 데이터로 학습)과 같은 테스트 유저로 비교
2. 룰 탐색 비중 보정
    10/1 시점 룰이 고른 개인 몫(40개)과 탐색 몫(50개)에 10/1~10/30 연락이 들어간 비율로
    (보낸 사람 유형 × 행동 수 구간)별 탐색 비중 = 탐색 몫 연락 / (개인 몫 + 탐색 몫 연락) (기존: 성향별 고정값)
    표본(유저)이 MIN_GROUP 미만인 칸은 같은 행동 수 구간 전체 값으로 대체
    처음엔 "상위 40개 밖 연락 비율"로 정했으나, 그 연락은 960개 클러스터에 흩어져 탐색 50개로 못 맞혀 몫만 커지고 성능이 떨어짐 (폐기)
    평가는 배분 기준 교차 엔트로피 (part_rule 설명)

공통 평가: 10/31 시점 데이터로 예측 → 10/31~데이터 끝 실제 연락 (첫 연락 10분 전 본 피드의 클러스터)
결과: output/recommender/october/result.json, 모델은 mix_k1000_{v2,v3_behavior_only}_oct/
실행: python pipeline/recommender/train_october.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
from collections import Counter, defaultdict
from datetime import datetime

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import FEATURES, build_cluster_table, future_labels
from pipeline.recommender.tendency import TendencyRecommender
from pipeline.recommender.train import (BEHAVIOR_FEATURES, BOOTSTRAP, HORIZON, MAX_ROUNDS, PARAMS, baseline_dists, build_groups,
                                        ce_metric, softmax, softmax_objective, to_lgb)

K = 1000
TRAIN_SNAPSHOTS = [datetime(2026, 7, 1), datetime(2026, 7, 15), datetime(2026, 8, 1), datetime(2026, 8, 15),
                   datetime(2026, 9, 1), datetime(2026, 9, 15), datetime(2026, 10, 1)]
VAL_SNAPSHOT = datetime(2026, 10, 15)   # 10/15~10/29
CALIB = (datetime(2026, 10, 1), datetime(2026, 10, 31))
TEST_SNAPSHOT = datetime(2026, 10, 31)
TOP_NS = [20, 50]
MIN_GROUP = 30
ACTIVITY = [(0, 10, "10회 미만"), (10, 30, "10~29회"), (30, 100, "30~99회"), (100, 300, "100~299회"), (300, 10**9, "300회+")]
RESULT_DIR = os.path.join(OUT_DIR, "october")
VERSIONS = {"v2": [], "v3_behavior_only": [f for f in FEATURES if f not in BEHAVIOR_FEATURES]}


def tier_of(total):
    return next(n for lo, hi, n in ACTIVITY if lo <= total < hi)


def rank_metrics(p, target):
    order = np.argsort(-p)
    out = {}
    for n in TOP_NS:
        top = target[order[:n]]
        out[f"recall@{n}"] = float(top.sum())
        out[f"hit@{n}"] = float(top.sum() > 0)
    return out


def paired(a, b, idx):
    d = np.asarray(a) - np.asarray(b)
    bs = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def train_model(ds, table, drop, target):
    groups = []
    for s in TRAIN_SNAPSHOTS:
        groups += build_groups(ds, table, s, s + HORIZON, drop, target)
    val = build_groups(ds, table, VAL_SNAPSHOT, VAL_SNAPSHOT + HORIZON, drop, target)
    train_data, train_off = to_lgb(groups)
    val_data, val_off = to_lgb(val, reference=train_data)
    val_ce = ce_metric(val_off)
    model = lgb.train({**PARAMS, "objective": softmax_objective(train_off), "metric": "None"}, train_data, num_boost_round=MAX_ROUNDS,
                      valid_sets=[val_data], valid_names=["val"], feval=lambda p, d: val_ce(p, d),
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    log(f"  - 최적 반복 {model.best_iteration}")
    all_data, all_off = to_lgb(groups + val)
    final = lgb.train({**PARAMS, "objective": softmax_objective(all_off), "metric": "None"}, all_data, num_boost_round=model.best_iteration)
    return final, model.best_iteration


def part_models(ds, table, test_groups):
    models, iters = {}, {}
    for name, drop in VERSIONS.items():
        log(f"[{name}] 10월 포함 재학습")
        target = "behavior" if name.startswith("v3_behavior_only") else "contact"
        model, iters[name] = train_model(ds, table, drop, target)
        out_dir = os.path.join(OUT_DIR, f"mix_k{K}_{name}_oct")
        os.makedirs(out_dir, exist_ok=True)
        model.save_model(os.path.join(out_dir, "model.txt"))
        models[f"{name}_oct"] = (model, drop)
        models[f"{name}_old"] = (lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_{name}", "model.txt")), drop)

    log("모델 평가")
    per = defaultdict(lambda: defaultdict(list))
    for r, target, _ in test_groups:
        dists = baseline_dists(r)
        for name, (model, drop) in models.items():
            X = r.X.copy()
            for f in drop:
                X[:, FEATURES.index(f)] = 0.0
            dists[name] = softmax(model.predict(X))
        for m in [*models, "count", "type_popular"]:
            for k, v in rank_metrics(dists[m], target).items():
                per[m][k].append(v)
    idx = np.random.default_rng(42).integers(0, len(test_groups), size=(BOOTSTRAP, len(test_groups)))
    keys = [f"{a}@{n}" for n in TOP_NS for a in ("recall", "hit")]
    return {"iterations": iters,
            "mean": {m: {k: round(float(np.mean(v[k])), 4) for k in keys} for m, v in per.items()},
            "octVsOld": {name: {k: paired(per[f"{name}_oct"][k], per[f"{name}_old"][k], idx) for k in keys} for name in VERSIONS}}


def set_shares(ds, start, end):
    """start 시점 룰의 개인 몫(상위 40개)과 탐색 몫(50개)에, start~end 연락이 각각 얼마나 들어갔나 → (유형, 행동 구간)별
    탐색 비중 = 탐색 몫에 든 연락 / (개인 몫 + 탐색 몫에 든 연락). 둘 다 아닌 연락은 어느 비중으로도 못 맞히므로 제외"""
    rec = TendencyRecommender(K, as_of=start, ds=ds)
    labels = future_labels(ds, start, end)
    cells, tiers = defaultdict(lambda: [0.0, 0.0, 0]), defaultdict(lambda: [0.0, 0.0, 0])
    for u, y in labels.items():
        mix = rec.mix(u)
        personal = {m["clusterId"] for m in mix if m["source"] == "personal"}
        explore = {m["clusterId"] for m in mix if m["source"] == "explore"}
        p = sum(v for c, v in y.items() if c in personal)
        e = sum(v for c, v in y.items() if c in explore)
        tier = tier_of(rec.tendency(u)["totalActions"])
        for d in (cells[(ds.type_of.get(u) or "기타", tier)], tiers[tier]):
            d[0] += p
            d[1] += e
            d[2] += 1
    table = {}
    for key, (p, e, n) in cells.items():
        bp, be, _ = tiers[key[1]]
        use_cell = n >= MIN_GROUP and p + e > 0
        table[key] = {"users": n, "personal": round(p / n, 4), "explore": round(e / n, 4),
                      "share": (e / (p + e)) if use_cell else (be / (bp + be) if bp + be else None), "fallback": not use_cell}
    tier_share = {t: (v[1] / (v[0] + v[1]) if v[0] + v[1] else None) for t, v in tiers.items()}
    return table, tier_share


class CalibratedTendency(TendencyRecommender):
    """탐색 비중만 (유형 × 행동 수 구간) 표로 바꾼 룰. 클러스터 선택과 나머지 배분은 그대로"""

    def __init__(self, *args, explore_table=None, tier_share=None, **kwargs):
        self.explore_table, self.tier_share = explore_table, tier_share
        super().__init__(*args, **kwargs)

    def tendency(self, user_id):
        t = super().tendency(user_id)
        tier = tier_of(t["totalActions"])
        cell = self.explore_table.get((self.ds.type_of.get(user_id) or "기타", tier))
        share = cell["share"] if cell else self.tier_share.get(tier)
        if share is not None:
            t["explore"] = share
        return t


def part_rule(ds, labels):
    """배분 평가. ce = 교차 엔트로피(배분 비율에 균등 1%를 섞어 계산, 낮을수록 좋음, 비율이 실제와 맞을수록 낮아짐)
    mass = Σ 배분 × 실제 (집중할수록 유리해 비중 결정에는 ce를 주 지표로 씀)"""
    log("룰 탐색 비중 보정 (10/1 시점 룰, 10/1~10/30 연락)")
    table, tier_share = set_shares(ds, *CALIB)
    rules = {"current": TendencyRecommender(K, as_of=TEST_SNAPSHOT, ds=ds),
             "calibrated": CalibratedTendency(K, as_of=TEST_SNAPSHOT, ds=ds, explore_table=table, tier_share=tier_share)}
    per = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(lambda: defaultdict(list))
    for u, y in labels.items():
        for name, rec in rules.items():
            mix = rec.mix(u)
            ratio = {m["clusterId"]: m["ratio"] for m in mix}
            src = {m["clusterId"]: m["source"] for m in mix}
            per[name]["mass"].append(sum(ratio.get(c, 0.0) * v for c, v in y.items()))
            per[name]["ce"].append(-sum(v * np.log(0.99 * ratio.get(c, 0.0) + 0.01 / K) for c, v in y.items()))
            per[name]["explore"].append(sum(m["ratio"] for m in mix if m["source"] == "explore"))
            if name == "current":
                for part in ("personal", "explore"):
                    per["answer"][part].append(sum(v for c, v in y.items() if src.get(c) == part))
            groups[rec.tendency(u)["label"]][name].append(per[name]["ce"][-1])
    n = len(labels)
    idx = np.random.default_rng(42).integers(0, n, size=(BOOTSTRAP, n))
    return {
        "users": n,
        "table": [{"type": k[0], "tier": k[1], **{a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}} for k, v in sorted(table.items())],
        "tierShare": {k: (round(v, 4) if v is not None else None) for k, v in tier_share.items()},
        "mean": {m: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for m, d in per.items()},
        "calibratedVsCurrent": {k: paired(per["calibrated"][k], per["current"][k], idx) for k in ("ce", "mass")},
        "byTendencyCe": {g: {"users": len(v["current"]), **{m: round(float(np.mean(x)), 4) for m, x in v.items()}} for g, v in groups.items()},
    }


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    ds = load_dataset(K)
    end = max(ts for acts in ds.actions.values() for ts, _, _ in acts[-1:])
    table = build_cluster_table(ds)
    log(f"테스트 {TEST_SNAPSHOT:%m-%d} ~ {end:%m-%d %H:%M}")
    test_groups = build_groups(ds, table, TEST_SNAPSHOT, end)
    labels = future_labels(ds, TEST_SNAPSHOT, end)
    labels = {u: y for u, y in labels.items() if y}
    out = {"k": K, "test": [TEST_SNAPSHOT.isoformat(), end.isoformat()], "calibration": [d.isoformat() for d in CALIB],
           "trainSnapshots": [d.isoformat() for d in TRAIN_SNAPSHOTS], "valSnapshot": VAL_SNAPSHOT.isoformat(),
           "testUsers": len(test_groups), "rule": part_rule(ds, labels)}
    with open(os.path.join(RESULT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["rule"], ensure_ascii=False))
    out["models"] = part_models(ds, table, test_groups)
    with open(os.path.join(RESULT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["models"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
