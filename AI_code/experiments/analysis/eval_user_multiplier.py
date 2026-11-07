"""
전환율 배수를 유저별로 만들면 추천이 나아지는지 시간 분할로 검증 (eval_conversion_ranking.py의 캐시 사용, DB 조회 없음)

비교할 순위 (모두 학습 기간 데이터만 사용):
    base           행동 횟수 합
    cluster        행동 횟수 × 클러스터 공통 배수 (현재 방식)
    user           행동 횟수 × 유저 개인 배수 — 유저의 클러스터별 전환율 ÷ 유저 전체 전환율
                   (연락 + a × 유저 전체 전환율) / (조회 + a), 연락 기록이 없으면 배수 1
    user_cluster   행동 횟수 × 개인+공통 배수 — 유저의 클러스터별 전환율을 클러스터 공통 전환율 쪽으로 축소
                   (연락 + a × 클러스터 전환율) / (조회 + a) ÷ 전체 전환율
    contact_action 행동 횟수 + w × 그 클러스터로 이어진 유저의 연락 수 (연락을 강한 행동으로 취급, w=10)

a = 20 (조회 20회 분량만큼 평균 쪽으로 축소), 배수는 0.5~2로 제한
결과: output/analysis/conversion_ranking_eval/user_multiplier.json
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
from collections import Counter, defaultdict

import numpy as np

from experiments.analysis.eval_conversion_ranking import (
    BOOTSTRAP, CLIP, OUT_DIR, SHRINK, SPLIT, TOP_NS, attributed_events, load_raw,
)
from pipeline import paths

A = 20
W = 10
METHODS = ["base", "cluster", "user", "user_cluster", "contact_action"]


def clip(x):
    return min(CLIP[1], max(CLIP[0], x))


def evaluate(cluster_of, train_actions, train_views_by_user, train_events_by_user, train_views, train_events, test_by_user):
    views, contacts = Counter(), Counter()
    for _, fid, _ in train_views:
        c = cluster_of.get(fid)
        if c is not None:
            views[c] += 1
    for _, fid, _ in train_events:
        c = cluster_of.get(fid)
        if c is not None:
            contacts[c] += 1
    glob = sum(contacts.values()) / sum(views.values())
    cluster_rate = {c: (contacts[c] + SHRINK * glob) / (views[c] + SHRINK) for c in set(views) | set(contacts)}

    per_user = {m: {n: [] for n in TOP_NS} for m in METHODS}
    has_contact, top3 = [], {m: Counter() for m in METHODS}
    for user, test_feeds in test_by_user.items():
        counts = Counter(cluster_of[f] for f in train_actions.get(user, []) if f in cluster_of)
        targets = [cluster_of[f] for f in test_feeds if f in cluster_of]
        if not counts or not targets:
            continue
        uv = Counter(cluster_of[f] for f in train_views_by_user.get(user, []) if f in cluster_of)
        uc = Counter(cluster_of[f] for f in train_events_by_user.get(user, []) if f in cluster_of)
        has_contact.append(sum(uc.values()) > 0)
        total_v, total_c = sum(uv.values()), sum(uc.values())
        r_u = total_c / total_v if total_v and total_c else None

        def user_mult(c):
            if r_u is None:
                return 1.0
            return clip(((uc[c] + A * r_u) / (uv[c] + A)) / r_u)

        def user_cluster_mult(c):
            prior = cluster_rate.get(c, glob)
            return clip(((uc[c] + A * prior) / (uv[c] + A)) / glob)

        scores = {
            "base": lambda c: counts[c],
            "cluster": lambda c: counts[c] * clip(cluster_rate.get(c, glob) / glob),
            "user": lambda c: counts[c] * user_mult(c),
            "user_cluster": lambda c: counts[c] * user_cluster_mult(c),
            "contact_action": lambda c: counts[c] + W * uc[c],
        }
        for m, fn in scores.items():
            rank = sorted(counts, key=lambda c: (-fn(c), c))
            top3[m].update(rank[:3])
            for n in TOP_NS:
                top = set(rank[:n])
                per_user[m][n].append(sum(t in top for t in targets) / len(targets))

    has_contact = np.array(has_contact)
    arr = {m: {n: np.array(per_user[m][n]) for n in TOP_NS} for m in METHODS}
    rng = np.random.default_rng(42)
    n_users = len(has_contact)
    idx = rng.integers(0, n_users, size=(BOOTSTRAP, n_users))
    out = {"users": n_users, "usersWithTrainContact": int(has_contact.sum()), "hit": {}, "vsBase": {}, "vsCluster": {}, "withContactOnly": {}, "top3Share": {}}
    n_clusters = len(set(cluster_of.values()))
    for m in METHODS:
        out["hit"][m] = {str(n): round(float(arr[m][n].mean()), 4) for n in TOP_NS}
        out["withContactOnly"][m] = {str(n): round(float(arr[m][n][has_contact].mean()), 4) for n in TOP_NS}
        total = sum(top3[m].values())
        out["top3Share"][m] = round(sum(v for _, v in top3[m].most_common(max(1, n_clusters // 10))) / total, 4)
        for ref, key in (("base", "vsBase"), ("cluster", "vsCluster")):
            out[key][m] = {}
            for n in TOP_NS:
                boots = (arr[m][n] - arr[ref][n])[idx].mean(axis=1)
                out[key][m][str(n)] = [round(float((arr[m][n] - arr[ref][n]).mean()), 4),
                                       round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    return out


def main():
    raw = load_raw()
    events = attributed_events(raw)
    train_events = [e for e in events if e[2] < SPLIT]
    train_views = [r for r in raw["views"] if r[2] < SPLIT]
    train_actions, train_views_by_user, train_events_by_user, test_by_user = (defaultdict(list) for _ in range(4))
    for key in ("views", "likes", "comments", "scraps"):
        for user, fid, ts in raw[key]:
            if ts is not None and ts < SPLIT:
                train_actions[user].append(fid)
    for user, fid, _ in train_views:
        train_views_by_user[user].append(fid)
    for user, fid, _ in train_events:
        train_events_by_user[user].append(fid)
    for user, fid, ts in events:
        if ts >= SPLIT:
            test_by_user[user].append(fid)
    results = {"a": A, "w": W, "split": SPLIT.isoformat(), "models": {}}
    for model_id, cfg in paths.MODELS.items():
        for k in (100, 500, 1000):
            with open(paths.result_json(model_id, k), encoding="utf-8") as f:
                cluster_of = {r["feedId"]: r["clusterId"] for r in json.load(f)["results"] if r.get("feedId") is not None}
            r = evaluate(cluster_of, train_actions, train_views_by_user, train_events_by_user, train_views, train_events, test_by_user)
            r.update(label=cfg["label"], k=k)
            results["models"][f"{model_id}_k{k}"] = r
            h = r["hit"]
            print(f"{cfg['label'][:18]:18s} K={k:<4d} 유저 {r['users']} (연락이력 {r['usersWithTrainContact']}) | Hit@7 " +
                  " ".join(f"{m} {h[m]['7']:.3f}" for m in METHODS), flush=True)
    with open(os.path.join(OUT_DIR, "user_multiplier.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
