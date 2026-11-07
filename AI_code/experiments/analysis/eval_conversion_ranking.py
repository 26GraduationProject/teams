"""
선호 클러스터 순위에 "10분 기준 연락 전환율"을 반영하면 추천이 나아지는지 시간 분할로 검증

학습(split 이전): 유저 행동(조회/좋아요/댓글/스크랩) 횟수, 클러스터별 전환율
검증(split 이후): 첫 연락 10분 전 안에 본 상대 피드 = "연락으로 이어진 피드"
지표: 연락으로 이어진 피드의 클러스터가 유저 상위 N개 선호 클러스터에 들어 있는 비율 (Hit@N, 유저 평균)

비교할 순위:
    base       행동 횟수 합 (현재 방식)
    conv       행동 횟수 × 전환율 배수 (배수 = 축소한 전환율 ÷ 전체 전환율, 0.5~2로 제한) ← 미리 정한 주 비교 대상
    conv_sqrt  행동 횟수 × 배수의 제곱근
    popular    전체 공통 인기순 (학습 기간 연락 수, 개인화 없는 기준선)

- 전환율 축소: (연락 + a × 전체 전환율) / (조회 + a), a = 1000 (조회가 적은 클러스터의 우연한 고전환 방지)
- 메시지·댓글 내용은 읽지 않음. DB 원본은 raw_cache.pkl에 저장해 재실행 시 다시 받지 않음

결과: output/analysis/conversion_ranking_eval/result.json

실행:
    python experiments/analysis/eval_conversion_ranking.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import bisect
import json
import pickle
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np
from dotenv import load_dotenv

from experiments.analysis.contact_attribution import CONTACT_TYPES, fetch, log
from pipeline import paths
from utils.Mysql import Mysql

load_dotenv()

OUT_DIR = os.path.join(paths.OUTPUT, "analysis", "conversion_ranking_eval")
CACHE = os.path.join(OUT_DIR, "raw_cache.pkl")
SPLIT = datetime(2026, 9, 1)
WINDOW = timedelta(minutes=10)
SHRINK = 1000
CLIP = (0.5, 2.0)
TOP_NS = [3, 7, 20]
BOOTSTRAP = 1000
MIN_TRAIN_ACTIONS = 1
ACTIVE_ACTIONS = 30  # 활동 많은 유저 기준


def load_raw():
    if os.path.exists(CACHE):
        log(f"[1] 캐시 사용: {CACHE}")
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    log("[1] DB에서 필요한 컬럼만 조회")
    mysql = Mysql()
    try:
        placeholders = ",".join(["%s"] * len(CONTACT_TYPES))
        raw = {
            "views": fetch(mysql, "SELECT userId, feedId, createdAt FROM userFeedLog", label="조회"),
            "likes": fetch(mysql, "SELECT userId, feedId, createdAt FROM feedRecommend", label="좋아요"),
            "comments": fetch(mysql, "SELECT userId, feedId, createdAt FROM feedComment WHERE isDelete='false'", label="댓글"),
            "scraps": fetch(mysql, """SELECT sb.userId, sbl.targetId, sbl.createdAt FROM scrapBookList sbl
                                      JOIN scrapBook sb ON sb.scrapBookId = sbl.scrapBookId WHERE sbl.type='feed'""", label="스크랩"),
            "pairs": fetch(mysql, f"""SELECT userId, targetId, MIN(createdAt) FROM message
                                      WHERE type IN ({placeholders}) GROUP BY userId, targetId""", CONTACT_TYPES, label="방향별 첫 메시지"),
            "owners": fetch(mysql, "SELECT feedId, userId FROM feed", label="피드 작성자"),
        }
    finally:
        mysql.conn.close()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(raw, f)
    return raw


def attributed_events(raw):
    """10분 안에 본 상대 피드로 연결된 첫 연락 → [(연락한 사람, feedId, 시각)]"""
    owner_of = dict(raw["owners"])
    first = {(u, t): ts for u, t, ts in raw["pairs"]}
    log_start = min(r[2] for r in raw["views"])
    log_end = max(r[2] for r in raw["views"])
    views_by_user = defaultdict(list)
    for user_id, feed_id, ts in raw["views"]:
        views_by_user[user_id].append((ts, feed_id))
    for lst in views_by_user.values():
        lst.sort()
    out = []
    for (u, t), ts in first.items():
        if u == t or not (log_start <= ts <= log_end):
            continue
        reverse = first.get((t, u))
        if reverse is not None and reverse <= ts:
            continue
        lst = views_by_user.get(u, [])
        lo = bisect.bisect_left(lst, (ts - WINDOW,))
        hi = bisect.bisect_right(lst, (ts, float("inf")))
        for fid in {fid for _, fid in lst[lo:hi] if owner_of.get(fid) == t}:
            out.append((u, fid, ts))
    return out


def conversion_multiplier(cluster_of, train_views, train_events):
    views, contacts = Counter(), Counter()
    for _, fid, _ in train_views:
        c = cluster_of.get(fid)
        if c is not None:
            views[c] += 1
    for _, fid, _ in train_events:
        c = cluster_of.get(fid)
        if c is not None:
            contacts[c] += 1
    total_v, total_c = sum(views.values()), sum(contacts.values())
    glob = total_c / total_v
    mult = {}
    for c in set(views) | set(contacts):
        rate = (contacts[c] + SHRINK * glob) / (views[c] + SHRINK)
        mult[c] = rate / glob
    return mult, contacts


def evaluate(cluster_of, raw, train_actions, train_views, train_events, test_by_user):
    mult, train_contacts = conversion_multiplier(cluster_of, train_views, train_events)
    clipped = {c: min(CLIP[1], max(CLIP[0], m)) for c, m in mult.items()}
    popular_rank = [c for c, _ in train_contacts.most_common()]
    popular_pos = {c: i for i, c in enumerate(popular_rank)}

    methods = ["base", "conv", "conv_sqrt", "popular"]
    per_user = {m: {n: [] for n in TOP_NS} for m in methods}
    activity, top3_sets = [], {m: Counter() for m in methods}
    for user, test_feeds in test_by_user.items():
        counts = Counter()
        for fid in train_actions.get(user, []):
            c = cluster_of.get(fid)
            if c is not None:
                counts[c] += 1
        n_actions = sum(counts.values())
        if n_actions < MIN_TRAIN_ACTIONS:
            continue
        targets = [cluster_of[f] for f in test_feeds if f in cluster_of]
        if not targets:
            continue
        activity.append(n_actions)
        ranks = {
            "base": sorted(counts, key=lambda c: (-counts[c], c)),
            "conv": sorted(counts, key=lambda c: (-counts[c] * clipped.get(c, 1.0), c)),
            "conv_sqrt": sorted(counts, key=lambda c: (-counts[c] * clipped.get(c, 1.0) ** 0.5, c)),
            "popular": popular_rank,
        }
        for m, rank in ranks.items():
            for c in rank[:3]:
                top3_sets[m][c] += 1
            for n in TOP_NS:
                top = set(rank[:n])
                per_user[m][n].append(sum(t in top for t in targets) / len(targets))

    activity = np.array(activity)
    rng = np.random.default_rng(42)
    result = {"users": len(activity), "hit": {}, "diffConvBase": {}, "byActivity": {}, "top3": {}}
    arr = {m: {n: np.array(per_user[m][n]) for n in TOP_NS} for m in methods}
    for m in methods:
        result["hit"][m] = {str(n): round(float(arr[m][n].mean()), 4) for n in TOP_NS}
        total = sum(top3_sets[m].values())
        top_share = sum(v for _, v in top3_sets[m].most_common(max(1, len(cluster_of and set(cluster_of.values())) // 10)))
        result["top3"][m] = {"uniqueClusters": len(top3_sets[m]), "top10pctShare": round(top_share / total, 4) if total else 0}
    for n in TOP_NS:
        d = arr["conv"][n] - arr["base"][n]
        idx = rng.integers(0, len(d), size=(BOOTSTRAP, len(d)))
        boots = d[idx].mean(axis=1)
        result["diffConvBase"][str(n)] = {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
    for name, mask in [("적음(<%d)" % ACTIVE_ACTIONS, activity < ACTIVE_ACTIONS), ("많음(≥%d)" % ACTIVE_ACTIONS, activity >= ACTIVE_ACTIONS)]:
        result["byActivity"][name] = {"users": int(mask.sum()), **{
            m: {str(n): round(float(arr[m][n][mask].mean()), 4) if mask.any() else None for n in TOP_NS} for m in ("base", "conv")}}
    return result


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = load_raw()
    log("[2] 연락으로 이어진 피드 찾기")
    events = attributed_events(raw)
    train_events = [e for e in events if e[2] < SPLIT]
    test_events = [e for e in events if e[2] >= SPLIT]
    log(f"  - 연결된 (연락, 피드): 학습 {len(train_events):,} / 검증 {len(test_events):,}")

    train_views = [r for r in raw["views"] if r[2] < SPLIT]
    train_actions = defaultdict(list)
    for key in ("views", "likes", "comments", "scraps"):
        for user, fid, ts in raw[key]:
            if ts is not None and ts < SPLIT:
                train_actions[user].append(fid)
    test_by_user = defaultdict(set)
    for user, fid, _ in test_events:
        test_by_user[user].add(fid)
    log(f"  - 검증 유저 {len(test_by_user):,}명")

    results = {"split": SPLIT.isoformat(), "window": "10분", "shrink": SHRINK, "clip": CLIP, "models": {}}
    for model_id, cfg in paths.MODELS.items():
        for k in (100, 500, 1000):
            path = paths.result_json(model_id, k)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                cluster_of = {r["feedId"]: r["clusterId"] for r in json.load(f)["results"] if r.get("feedId") is not None}
            key = f"{model_id}_k{k}"
            log(f"[3] 평가: {cfg['label']} K={k}")
            results["models"][key] = {"label": cfg["label"], "k": k,
                                      **evaluate(cluster_of, raw, train_actions, train_views, train_events, test_by_user)}
            r = results["models"][key]
            log(f"    유저 {r['users']:,} | Hit@7 base {r['hit']['base']['7']:.3f} conv {r['hit']['conv']['7']:.3f} "
                f"sqrt {r['hit']['conv_sqrt']['7']:.3f} popular {r['hit']['popular']['7']:.3f} | "
                f"차이 {r['diffConvBase']['7']['mean']:+.4f} {r['diffConvBase']['7']['ci95']}")
    path = os.path.join(OUT_DIR, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    log(f"저장: {path}")


if __name__ == "__main__":
    main()
