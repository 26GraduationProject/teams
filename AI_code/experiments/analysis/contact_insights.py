"""
연락 분석: 추천 판단에 쓸 지표 (저장된 DB 원본 사용, DB 조회 없음, 메시지 내용 미사용)
집계 기간은 리뉴얼 경계로 잡은 10/1부터. 그 이전 행동은 순위와 조회 횟수를 계산하는 이력으로만 사용

1. 행동 → 연락: 어떤 행동 뒤 7일 안에 그 작성자에게 첫 연락을 보내는 비율 (조회 1/2/3회+, 좋아요, 댓글, 스크랩)
   조회는 다음 조회 전에 연락한 경우만 그 단계의 연락으로 셈
2. 취향 안의 연락: 연락 직전 본 피드의 클러스터가, 그 직전까지 유저 행동에서 몇 위였나 (K=1000, 직전 10분 행동 제외)
3. 성향별 연락: 기준일의 성향별 이후 연락률과 연락 비중
4. 방향별 규모, 주간 추세
모든 지표는 연락 방향(보낸 사람 유형 → 받는 사람 유형)별로도 따로 집계 (scopes)
    "전체→전체", "photo→전체"(보낸 쪽만), "전체→model"(받는 쪽만), "photo→model"(첫 연락 MIN_DIRECTION_CONTACTS건 이상인 방향)
    유저 수 기준 지표(행동 유저, 성향별 유저)는 보낸 쪽 유형으로만 거름

결과: output/analysis/contact_insights/result.json (뷰어 /contact)
실행: python experiments/analysis/contact_insights.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import bisect
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np

from pipeline import paths
from pipeline.recommender.data import WINDOW, load_dataset, load_raw, log
from pipeline.recommender.tendency import K, TendencyRecommender

OUT_DIR = os.path.join(paths.OUTPUT, "analysis", "contact_insights")
FOLLOW = timedelta(days=7)
PERIOD_START = datetime(2026, 10, 1)
SEGMENT_AS_OF = PERIOD_START
SENDER_TYPES = ["photo", "beauty", "company", "model"]
ACTION_ORDER = ["view_1", "view_2", "view_3+", "like", "comment", "scrap"]
# 100위 간격 (K=1000). 501위 이후는 전체 연락의 1.3%라 하나로 묶음
RANK_BUCKETS = [(1, 100, "1~100위"), (101, 200, "101~200위"), (201, 300, "201~300위"), (301, 400, "301~400위"), (401, 500, "401~500위"), (501, 10**9, "501위 밖")]
MIN_DIRECTION_CONTACTS = 100
DIRECTION_PREFIX = "pair:"
ALL = "전체"
ACTIVITY = [(0, 10, "10회 미만"), (10, 30, "10~29회"), (30, 100, "30~99회"), (100, 300, "100~299회"), (300, 10**9, "300회+")]


def first_contacts(raw):
    """(보낸 사람, 받는 사람) → 첫 메시지 시각, 먼저 보낸 쪽만"""
    first = {(u, t): ts for u, t, ts in raw["pairs"] if u != t}
    return {p: ts for p, ts in first.items() if first.get((p[1], p[0])) is None or first[(p[1], p[0])] > ts}


def scope_key(sender, recipient):
    return f"{sender}→{recipient}"


class Scopes:
    """연락 방향별 집계 범위. match(보낸 유형, 받는 유형) → 해당하는 범위 키 목록"""

    def __init__(self, direction_counts):
        senders = sorted({s for s, _ in direction_counts})
        recipients = sorted({t for _, t in direction_counts})
        pairs = [p for p, n in sorted(direction_counts.items(), key=lambda x: -x[1]) if n >= MIN_DIRECTION_CONTACTS]
        self.keys = [(ALL, ALL)] + [(s, ALL) for s in senders] + [(ALL, t) for t in recipients] + pairs
        self._memo = {}

    def match(self, sender, recipient):
        key = (sender, recipient)
        if key not in self._memo:
            self._memo[key] = [scope_key(s, t) for s, t in self.keys if s in (ALL, sender) and t in (ALL, recipient)]
        return self._memo[key]

    def of_sender(self, sender):
        """보낸 쪽 유형만으로 정해지는 범위 (받는 쪽은 아무나)"""
        return [scope_key(s, t) for s, t in self.keys if s in (ALL, sender)]

    def names(self):
        return [scope_key(s, t) for s, t in self.keys]


def action_to_contact(ds, type_of, scopes, initiators, all_contact, start, end):
    """행동 뒤 7일 내 첫 연락 비율. 이미 연락한 사이의 행동과 본인 피드는 제외. 범위는 (행동한 유저 유형, 작성자 유형)
    조회는 단계별로 나눠, 연락은 연락 직전 마지막 조회 단계에만 셈 (3번째 조회 뒤 연락이면 1·2번째 조회에서는 연락 안 함)
    3번째 이후 조회는 3번째 조회 시점 한 건으로만 집계"""
    stats = defaultdict(lambda: {a: [0, 0] for a in ACTION_ORDER})
    last = end - FOLLOW

    def add(user, owner, kind, ts, hit):
        if start <= ts < last:
            for key in scopes.match(type_of(user), type_of(owner)):
                stats[key][kind][0] += 1
                stats[key][kind][1] += int(hit)

    for user, acts in ds.actions.items():
        views, seen_kinds = defaultdict(list), set()
        for ts, fid, action in acts:
            owner = ds.owner_of.get(fid)
            if owner is None or owner == user:
                continue
            contacted = all_contact.get((user, owner))
            if contacted is not None and contacted <= ts:
                continue
            if action == "view":
                if len(views[owner]) < 3:
                    views[owner].append(ts)
                continue
            if (owner, action) in seen_kinds:
                continue
            seen_kinds.add((owner, action))
            t0 = initiators.get((user, owner))
            add(user, owner, action, ts, t0 is not None and ts < t0 <= ts + FOLLOW)
        for owner, times in views.items():
            t0 = initiators.get((user, owner))
            for n, ts in enumerate(times):
                nxt = times[n + 1] if n + 1 < len(times) else None
                hit = t0 is not None and ts < t0 <= ts + FOLLOW and (nxt is None or t0 < nxt)
                add(user, owner, ACTION_ORDER[n], ts, hit)
    return {k: {a: {"events": v[0], "contacted": v[1], "rate": round(v[1] / v[0], 5) if v[0] else None} for a, v in d.items()} for k, d in stats.items()}


def rank_of_contacts(ds, type_of, scopes, start):
    """start 이후 연락으로 이어진 피드의 클러스터가 직전까지 행동에서 몇 위였나 (연락당 가장 좋은 순위)"""
    per_user = defaultdict(lambda: defaultdict(list))
    for u, fid, ts, t in ds.events:
        c = ds.cluster_of.get(fid)
        if c is not None and ts >= start:
            per_user[u][(t, ts)].append(c)
    buckets = defaultdict(Counter)
    by_activity = defaultdict(lambda: defaultdict(Counter))
    for u, contacts in per_user.items():
        acts = ds.actions.get(u, [])
        times = [a[0] for a in acts]
        for (t, ts), clusters in contacts.items():
            end = bisect.bisect_left(times, ts - WINDOW)
            cnt = Counter(ds.cluster_of[f] for _, f, _ in acts[:end] if f in ds.cluster_of)
            total = sum(cnt.values())
            order = {c: i + 1 for i, (c, _) in enumerate(cnt.most_common())}
            ranks = [order[c] for c in clusters if c in order]
            if ranks:
                best = min(ranks)
                label = next(n for lo, hi, n in RANK_BUCKETS if lo <= best <= hi)
            else:
                label = "처음 본 클러스터"
            tier = next(n for lo, hi, n in ACTIVITY if lo <= total < hi)
            pair = DIRECTION_PREFIX + scope_key(type_of(u), type_of(t))  # 건수와 상관없이 모든 방향
            for key in scopes.match(type_of(u), type_of(t)) + [pair]:
                buckets[key][label] += 1
                by_activity[key][tier][label] += 1
    return {k: {"all": dict(buckets[k]), "byActivity": {t: dict(v) for t, v in by_activity[k].items()}} for k in buckets}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = load_raw()
    ds = load_dataset(K)
    type_of = lambda u: ds.type_of.get(u) or "기타"
    initiators = first_contacts(raw)
    start = PERIOD_START
    end = max(r[2] for r in raw["views"])
    in_period = {p: ts for p, ts in initiators.items() if start <= ts <= end}
    linked = {(u, t) for u, _, _, t in ds.events}
    log(f"기간 {start:%Y-%m-%d} ~ {end:%Y-%m-%d}, 첫 연락 {len(in_period):,}건, 직전 조회 연결 {len(linked):,}건")

    direction_counts = Counter((type_of(u), type_of(t)) for u, t in in_period)
    scopes = Scopes(direction_counts)
    names = scopes.names()

    # 요약 지표와 주간 추세
    view_times = defaultdict(list)
    for u, fid, ts in raw["views"]:
        view_times[u].append((ts, ds.owner_of.get(fid)))
    summary = defaultdict(lambda: {"contacts": 0, "linked": 0, "within1m": 0, "contactUsers": set(), "activeUsers": 0, "activeContactUsers": 0})
    weekly = defaultdict(lambda: defaultdict(lambda: {"contacts": 0, "linked": 0}))
    for (u, t), ts0 in in_period.items():
        is_linked = (u, t) in linked
        quick = False
        if is_linked:
            last = max((ts for ts, o in view_times[u] if o == t and ts <= ts0), default=None)
            quick = last is not None and (ts0 - last).total_seconds() <= 60
        week = (ts0 - timedelta(days=ts0.weekday())).strftime("%Y-%m-%d")
        for key in scopes.match(type_of(u), type_of(t)):
            s = summary[key]
            s["contacts"] += 1
            s["linked"] += int(is_linked)
            s["within1m"] += int(quick)
            s["contactUsers"].add(u)
            weekly[key][week]["contacts"] += 1
            weekly[key][week]["linked"] += int(is_linked)
    active = {u for u, acts in ds.actions.items() if acts[-1][0] >= start}
    for u in active:
        for key in scopes.of_sender(type_of(u)):
            summary[key]["activeUsers"] += 1
            summary[key]["activeContactUsers"] += int(u in summary[key]["contactUsers"])

    log("행동 → 연락")
    actions = action_to_contact(ds, type_of, scopes, initiators, ds.first_contact, start, end)
    log("취향 안의 연락")
    ranks = rank_of_contacts(ds, type_of, scopes, start)
    log("성향별 연락")
    rec = TendencyRecommender(K, as_of=SEGMENT_AS_OF, ds=ds)
    contacts_after = defaultdict(Counter)  # 유저 → 받는 유형별 첫 연락 수
    linked_after = defaultdict(Counter)
    for (u, t), ts in initiators.items():
        if SEGMENT_AS_OF <= ts <= end:
            contacts_after[u][type_of(t)] += 1
            if (u, t) in linked:
                linked_after[u][type_of(t)] += 1
    seg = defaultdict(lambda: defaultdict(lambda: {"users": 0, "contactUsers": 0, "contacts": 0, "linked": 0}))
    for u in set(ds.actions) | set(contacts_after):
        label = rec.tendency(u)["label"]
        if not ds.actions.get(u) or not rec._counts(u):
            label = "기록 없음"
        utype = type_of(u)
        for key in scopes.of_sender(utype):
            recipient = key.split("→")[1]
            n = sum(v for t, v in contacts_after[u].items() if recipient in (ALL, t))
            s = seg[key][label]
            s["users"] += 1
            s["contactUsers"] += int(n > 0)
            s["contacts"] += n
            s["linked"] += sum(v for t, v in linked_after[u].items() if recipient in (ALL, t))

    direction = defaultdict(lambda: {"contacts": 0, "linked": 0})
    for (u, t) in in_period:
        key = f"{type_of(u)} → {type_of(t)}"
        direction[key]["contacts"] += 1
        direction[key]["linked"] += int((u, t) in linked)

    empty_ranks = {"all": {}, "byActivity": {}}
    out_scopes = {}
    for key in names:
        s = summary[key]
        out_scopes[key] = {
            "summary": {**{k: v for k, v in s.items() if k != "contactUsers"}, "contactUsers": len(s["contactUsers"]), "followDays": FOLLOW.days},
            "actionToContact": actions.get(key, {a: {"events": 0, "contacted": 0, "rate": None} for a in ACTION_ORDER}),
            "contactRanks": ranks.get(key, empty_ranks),
            "segments": {k: dict(v) for k, v in seg[key].items()},
            "weekly": sorted(({"key": k, **v} for k, v in weekly[key].items()), key=lambda r: r["key"]),
        }
    out = {
        "generatedAt": datetime.now().isoformat(timespec="seconds"), "period": [start.isoformat(), end.isoformat()], "k": K,
        "segmentAsOf": SEGMENT_AS_OF.isoformat(), "minDirectionContacts": MIN_DIRECTION_CONTACTS,
        "scopeOrder": names, "scopes": out_scopes,
        "rankByDirection": {k[len(DIRECTION_PREFIX):]: v for k, v in ranks.items() if k.startswith(DIRECTION_PREFIX)},
        "directions": sorted(({"key": k, **v} for k, v in direction.items()), key=lambda r: -r["contacts"]),
    }
    with open(os.path.join(OUT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for key in names:
        s = out_scopes[key]["summary"]
        print(key, s["contacts"], s["linked"], s["activeUsers"], s["activeContactUsers"])
    print(json.dumps(out_scopes[scope_key(ALL, ALL)]["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
