"""
채팅(첫 연락) 직전에 본 피드 추정 — "어떤 피드를 보고 연락했나"

DB에는 채팅과 피드의 연결이 저장되지 않으므로 조회 기록으로 추정:
    A가 B에게 처음 메시지를 보낸 시각 t0 직전 [t0 - window, t0] 에 A가 본 B의 피드
    → "A가 이 피드를 보고 연락했다"로 간주 (window = 10분 / 1시간 / 1일)

- 첫 연락: 두 사람 사이 가장 이른 메시지의 보낸 사람 = 연락한 사람 (계약·통화 등 시스템 메시지 제외)
- 조회 기록(userFeedLog)이 있는 기간의 첫 연락만 분석
- 메시지 내용은 읽지 않음 (보낸 사람, 받는 사람, 시각만 사용)
- DB에서는 필요한 컬럼만 한 번 받아오고 계산은 로컬에서 (운영 DB 부하·전송량 최소화)

결과: output/analysis/contact_attribution/result.json (뷰어 /contact 페이지에서 시각화)

실행:
    python experiments/analysis/contact_attribution.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
import bisect
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from dotenv import load_dotenv

from pipeline import paths
from utils.Mysql import Mysql

load_dotenv()

OUT_DIR = os.path.join(paths.OUTPUT, "analysis", "contact_attribution")
WINDOWS = [("10분", timedelta(minutes=10)), ("1시간", timedelta(hours=1)), ("1일", timedelta(days=1))]

# 사람이 직접 보낸 메시지 유형만 첫 연락 판단에 사용 (계약·통화·공지 등 시스템 메시지 제외)
CONTACT_TYPES = ["normal", "image", "emoji", "video", "recruit", "feedDetail", "userDetail", "recruitDetail",
                 "scrapBookList", "studioDetail", "communityDetail", "campaignDetail", "jobPostingDetail"]

# 클러스터 단위 분석에 쓸 모델 (paths.MODELS 번호, K)
CLUSTER_MODELS = [(m, k) for m in paths.MODELS for k in (100, 500, 1000)]

# 연락까지 걸린 시간 구간 (분)
GAP_BUCKETS = [(0, 1), (1, 3), (3, 10), (10, 30), (30, 60), (60, 180), (180, 360), (360, 720), (720, 1440)]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def fetch(mysql, query, params=None, label=""):
    t = time.time()
    mysql.ensure_connection()
    mysql.cursor.execute(query, params or ())
    rows = mysql.cursor.fetchall()
    log(f"  - {label}: {len(rows):,}행 ({time.time() - t:.1f}s)")
    return rows


def load_data():
    mysql = Mysql()
    try:
        log("[1] DB에서 필요한 컬럼만 조회")
        log_start, log_end = fetch(mysql, "SELECT MIN(createdAt), MAX(createdAt) FROM userFeedLog", label="조회 기록 기간")[0]
        views = fetch(mysql, "SELECT userId, feedId, createdAt FROM userFeedLog", label="조회 기록")
        placeholders = ",".join(["%s"] * len(CONTACT_TYPES))
        # 방향별(보낸 사람→받는 사람) 첫 메시지 시각 — 서버에서 집계해 행 수 최소화 (userId,targetId,createdAt 인덱스 사용)
        pairs = fetch(mysql, f"""
            SELECT userId, targetId, MIN(createdAt) FROM message
            WHERE type IN ({placeholders}) GROUP BY userId, targetId""", CONTACT_TYPES, label="방향별 첫 메시지")
        first_type = fetch(mysql, f"""
            SELECT m.userId, m.targetId, m.type FROM message m
            JOIN (SELECT userId, targetId, MIN(messageId) AS mid FROM message
                  WHERE type IN ({placeholders}) AND createdAt >= %s GROUP BY userId, targetId) f
              ON f.mid = m.messageId""", [*CONTACT_TYPES, log_start], label="첫 메시지 유형 (기간 내)")
        owners = fetch(mysql, "SELECT feedId, userId FROM feed", label="피드 작성자")
        user_types = fetch(mysql, "SELECT userId, type FROM user", label="유저 유형")
    finally:
        mysql.conn.close()
    return log_start, log_end, views, pairs, first_type, owners, user_types


def load_clusters():
    """로컬 결과 파일에서 feedId → clusterId (모델별)"""
    out = {}
    for model_id, k in CLUSTER_MODELS:
        path = paths.result_json(model_id, k)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        out[f"{model_id}_k{k}"] = {r["feedId"]: r["clusterId"] for r in data["results"] if r.get("feedId") is not None}
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_start, log_end, views, pairs, first_type, owners, user_types = load_data()
    owner_of = dict(owners)
    type_of = dict(user_types)
    first_type_of = {(u, t): ty for u, t, ty in first_type}

    log("[2] 첫 연락 이벤트 만들기")
    first = {(u, t): ts for u, t, ts in pairs}
    events = []  # (연락한 사람, 받은 사람, 시각)
    for (u, t), ts in first.items():
        if u == t:
            continue
        reverse = first.get((t, u))
        if reverse is not None and reverse <= ts:
            continue  # 상대가 먼저 보냄 → 이건 답장
        if log_start <= ts <= log_end:
            events.append((u, t, ts))
    log(f"  - 조회 기록 기간({log_start:%Y-%m-%d} ~ {log_end:%Y-%m-%d}) 첫 연락: {len(events):,}건")

    log("[3] 연락 직전에 본 상대 피드 찾기")
    views_by_user = defaultdict(list)
    for user_id, feed_id, ts in views:
        views_by_user[user_id].append((ts, feed_id))
    for lst in views_by_user.values():
        lst.sort()

    max_window = max(w for _, w in WINDOWS)
    per_window = {name: {"events": 0, "feeds": 0, "feedCountDist": Counter()} for name, _ in WINDOWS}
    gap_counter = Counter()
    by_pair_type = defaultdict(lambda: {"events": 0, **{name: 0 for name, _ in WINDOWS}})
    by_first_type = defaultdict(lambda: {"events": 0, **{name: 0 for name, _ in WINDOWS}})
    by_day = defaultdict(lambda: {"events": 0, **{name: 0 for name, _ in WINDOWS}})
    attributed = {name: [] for name, _ in WINDOWS}  # (feedId) 목록 — 클러스터 집계용
    viewed_before_ever = 0

    for sender, receiver, t0 in events:
        lst = views_by_user.get(sender, [])
        lo = bisect.bisect_left(lst, (t0 - max_window,))
        hi = bisect.bisect_right(lst, (t0, float("inf")))
        recent = [(ts, fid) for ts, fid in lst[lo:hi] if owner_of.get(fid) == receiver]
        if any(owner_of.get(fid) == receiver for ts, fid in lst[:hi]):
            viewed_before_ever += 1

        pair_key = f"{type_of.get(sender) or '기타'} → {type_of.get(receiver) or '기타'}"
        ftype = first_type_of.get((sender, receiver), "기타")
        day = t0.strftime("%Y-%m-%d")
        for bucket in (by_pair_type[pair_key], by_first_type[ftype], by_day[day]):
            bucket["events"] += 1

        if recent:
            gap_min = (t0 - recent[-1][0]).total_seconds() / 60
            for lo_m, hi_m in GAP_BUCKETS:
                if lo_m <= gap_min < hi_m:
                    gap_counter[f"{lo_m}-{hi_m}"] += 1
                    break

        for name, window in WINDOWS:
            feeds = {fid for ts, fid in recent if ts >= t0 - window}
            if not feeds:
                continue
            stats = per_window[name]
            stats["events"] += 1
            stats["feeds"] += len(feeds)
            stats["feedCountDist"][min(len(feeds), 10)] += 1
            attributed[name].extend(feeds)
            for bucket in (by_pair_type[pair_key], by_first_type[ftype], by_day[day]):
                bucket[name] += 1

    log("[4] 클러스터별 집계 (조회 대비 연락 전환)")
    clusters = load_clusters()
    view_counts_by_feed = Counter(fid for _, fid, _ in views)
    cluster_out = {}
    for key, cluster_of in clusters.items():
        views_by_cluster = Counter()
        for fid, n in view_counts_by_feed.items():
            cid = cluster_of.get(fid)
            if cid is not None:
                views_by_cluster[cid] += n
        rows = []
        contacts_by_cluster = {name: Counter(cluster_of[f] for f in attributed[name] if f in cluster_of) for name, _ in WINDOWS}
        for cid, v in views_by_cluster.items():
            row = {"clusterId": cid, "views": v}
            for name, _ in WINDOWS:
                c = contacts_by_cluster[name][cid]
                row[name] = c
                row[f"{name}_rate"] = round(c / v, 5) if v else 0
            rows.append(row)
        cluster_out[key] = rows

    result = {
        "generatedAt": datetime.now().isoformat(timespec="seconds"),
        "logPeriod": [log_start.isoformat(), log_end.isoformat()],
        "windows": [name for name, _ in WINDOWS],
        "totals": {
            "events": len(events),
            "viewRows": len(views),
            "viewedReceiverFeedEverBefore": viewed_before_ever,
            **{name: {"events": s["events"], "feeds": s["feeds"],
                      "feedCountDist": {str(k): v for k, v in sorted(s["feedCountDist"].items())}}
               for name, s in per_window.items()},
        },
        "gapMinutes": [{"bucket": f"{lo}-{hi}", "count": gap_counter.get(f"{lo}-{hi}", 0)} for lo, hi in GAP_BUCKETS],
        "byPairType": sorted(({"key": k, **v} for k, v in by_pair_type.items()), key=lambda r: -r["events"]),
        "byFirstType": sorted(({"key": k, **v} for k, v in by_first_type.items()), key=lambda r: -r["events"]),
        "byDay": sorted(({"key": k, **v} for k, v in by_day.items()), key=lambda r: r["key"]),
        "clusters": cluster_out,
    }
    path = os.path.join(OUT_DIR, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    log(f"저장: {path}")
    for name, _ in WINDOWS:
        s = per_window[name]
        log(f"  - {name}: 연락 {len(events):,}건 중 {s['events']:,}건({s['events'] / max(1, len(events)):.1%})이 "
            f"직전에 상대 피드를 봄, 연결된 피드 {s['feeds']:,}개")


if __name__ == "__main__":
    main()
