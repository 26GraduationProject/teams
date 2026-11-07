"""
탐색 몫 방식 비교 (popular / nearest / hybrid), 500개 추천, K=1000

검증 기간(10/1 → 10/13, 리뉴얼 경계 이후)으로 nearest·hybrid 중 하나를 고르고, 시험 기간(10/13 → 10/31)에서 popular과 비교
지표 (유저 평균):
    rate       실제 연락 중 추천 클러스터에 속한 비율
    firstSeen  추천 시점까지 반응한 적 없는 클러스터로 간 연락 중 추천 클러스터에 속한 비율 (그런 연락이 있는 유저만)
    owner      연락한 상대의 피드가 500개 안에 있는 비율
쏠림: uniqueExplore 탐색에 한 번이라도 쓰인 클러스터 수, top10pct 상위 10% 클러스터의 탐색 칸 점유
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import future_labels
from pipeline.recommender.tendency import K, TendencyRecommender

FEEDS = 500
BOOTSTRAP = 1000
MODES = ["popular", "nearest", "hybrid"]
VAL = (datetime(2026, 10, 1), datetime(2026, 10, 13))
TEST = (datetime(2026, 10, 13), datetime(2026, 10, 31))


def run_window(ds, as_of, until, modes):
    labels = future_labels(ds, as_of, until)
    receivers = defaultdict(set)
    for u, _, ts, t in ds.events:
        if as_of <= ts < until:
            receivers[u].add(t)
    per = {}
    for mode in modes:
        rec = TendencyRecommender(K, as_of=as_of, ds=ds, explore_mode=mode)
        rows, explore_slots = {}, Counter()
        for u, y in labels.items():
            result = rec.recommend(u, FEEDS)
            slots = {m["clusterId"] for m in result["mix"] if m["slots"] > 0}
            for m in result["mix"]:
                if m["source"] == "explore":
                    explore_slots[m["clusterId"]] += m["slots"]
            seen = rec._counts(u)
            unseen_total = sum(v for c, v in y.items() if c not in seen)
            owners = {ds.owner_of.get(f["feedId"]) for f in result["feeds"]}
            rows[u] = {
                "rate": sum(v for c, v in y.items() if c in slots),
                "firstSeen": sum(v for c, v in y.items() if c in slots and c not in seen) / unseen_total if unseen_total else None,
                "owner": len(receivers[u] & owners) / max(1, len(receivers[u])),
                "label": rec.tendency(u)["label"], "feeds": len(result["feeds"]),
            }
        n_clusters = len(rec.table.ids)
        total = sum(explore_slots.values()) or 1
        per[mode] = {"rows": rows, "uniqueExplore": len(explore_slots),
                     "top10pct": round(sum(v for _, v in explore_slots.most_common(n_clusters // 10)) / total, 4)}
        log(f"  {as_of:%m-%d} {mode}: 완료")
    return per


def summarize(per, ref="popular"):
    out = {}
    users = list(next(iter(per.values()))["rows"])
    idx = np.random.default_rng(42).integers(0, len(users), size=(BOOTSTRAP, len(users)))
    for mode, d in per.items():
        rows = d["rows"]
        fs = [rows[u]["firstSeen"] for u in users if rows[u]["firstSeen"] is not None]
        out[mode] = {"users": len(users), "rate": round(float(np.mean([rows[u]["rate"] for u in users])), 4),
                     "firstSeen": round(float(np.mean(fs)), 4), "firstSeenUsers": len(fs),
                     "owner": round(float(np.mean([rows[u]["owner"] for u in users])), 4),
                     "meanFeeds": round(float(np.mean([rows[u]["feeds"] for u in users])), 1),
                     "uniqueExplore": d["uniqueExplore"], "top10pct": d["top10pct"]}
        if mode != ref:
            for key in ("rate", "owner"):
                diff = np.array([rows[u][key] - per[ref]["rows"][u][key] for u in users])
                b = diff[idx].mean(axis=1)
                out[mode][f"{key}Diff"] = [round(float(diff.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
            labs = sorted({per[ref]["rows"][u]["label"] for u in users})
            out[mode]["byLabel"] = {l: {"users": sum(per[ref]["rows"][u]["label"] == l for u in users),
                                        "rate": round(float(np.mean([rows[u]["rate"] for u in users if per[ref]["rows"][u]["label"] == l])), 4),
                                        "ref": round(float(np.mean([per[ref]["rows"][u]["rate"] for u in users if per[ref]["rows"][u]["label"] == l])), 4)} for l in labs}
    return out


def main():
    ds = load_dataset(K)
    log("[검증 기간]")
    val = summarize(run_window(ds, *VAL, MODES))
    best = max(("nearest", "hybrid"), key=lambda m: val[m]["rate"])
    log(f"검증에서 선택: {best}")
    log("[시험 기간]")
    test = summarize(run_window(ds, *TEST, ["popular", best]))
    out = {"validation": val, "selected": best, "test": test, "periods": {"val": [str(x) for x in VAL], "test": [str(x) for x in TEST]}}
    with open(os.path.join(OUT_DIR, f"explore_k{K}_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
