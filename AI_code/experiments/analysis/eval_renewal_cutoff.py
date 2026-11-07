"""
리뉴얼 이전 행동을 입력에서 빼면 예측률이 나아지는지 확인 (10/1을 리뉴얼 경계로 가정)

같은 시점(10/13)에 같은 유저(10/31까지 연락한 유저)를 두 입력으로 추천해 비교, 개인 상위 N개 + 탐색 50개
    all    10/13 이전 전체 행동
    after  10/1 ~ 10/13 행동만 (유저 취향, 성향, 유형별 인기 모두)

결과: output/analysis/renewal_cutoff/result.json
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import bisect
import dataclasses
import json
from collections import defaultdict
from datetime import datetime

import numpy as np

from pipeline import paths
from pipeline.recommender.data import load_dataset, log
from pipeline.recommender.eval_tendency_sim import user_curves
from pipeline.recommender.features import future_labels
from pipeline.recommender.tendency import K, TendencyRecommender

CUTOFF = datetime(2026, 10, 1)
AS_OF = datetime(2026, 10, 13)
UNTIL = datetime(2026, 10, 31)
NS = [20, 40, 60, 100]
BOOTSTRAP = 1000
OUT_DIR = os.path.join(paths.OUTPUT, "analysis", "renewal_cutoff")


def main():
    ds = load_dataset(K)
    after = {u: lst[bisect.bisect_left(lst, CUTOFF, key=lambda r: r[0]):] for u, lst in ds.actions.items()}
    ds_after = dataclasses.replace(ds, actions={u: lst for u, lst in after.items() if lst})
    labels = future_labels(ds, AS_OF, UNTIL)
    rec_all = TendencyRecommender(K, as_of=AS_OF, ds=ds)
    rec_after = TendencyRecommender(K, as_of=AS_OF, ds=ds_after)
    rows = []
    for user, y in labels.items():
        rows.append((rec_all.tendency(user)["label"], user_curves(rec_all, user, y), user_curves(rec_after, user, y),
                     bool(rec_after._counts(user))))
    idx = np.random.default_rng(42).integers(0, len(rows), size=(BOOTSTRAP, len(rows)))
    tags = np.array([r[0] for r in rows])
    has_after = np.array([r[3] for r in rows])
    out = {"users": len(rows), "usersWithActionsAfterCutoff": int(has_after.sum()), "byN": {}}
    for n in NS:
        a = np.array([r[1][0][n] for r in rows])
        b = np.array([r[2][0][n] for r in rows])
        boots = (b - a)[idx].mean(axis=1)
        out["byN"][n] = {"all": round(float(a.mean()), 4), "after": round(float(b.mean()), 4),
                         "diff": [round(float((b - a).mean()), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                         "byLabel": {l: {"users": int((tags == l).sum()), "all": round(float(a[tags == l].mean()), 4), "after": round(float(b[tags == l].mean()), 4)}
                                     for l in sorted(set(tags))},
                         "withActionsOnly": {"all": round(float(a[has_after].mean()), 4), "after": round(float(b[has_after].mean()), 4)}}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
