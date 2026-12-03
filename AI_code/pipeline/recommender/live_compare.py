"""
실서비스 비교: 앱 피드탭에서 AI 추천으로 노출된 피드(exposureType='aiRecommend')와 최신순 피드(exposureType 없음)의
실제 클릭 이후 결과를 라이브 DB 데이터로 비교

    클릭      userActionLog feedDetail/main/view, origin='feedTab', START_LOG_ID 이후 (출시 시점)
    연락      클릭 후 10분 안에 그 피드 작성자에게 보낸 첫 메시지 (상대가 먼저 연락한 사이는 제외, 내용은 읽지 않음)
    좋아요·스크랩  클릭 이후 그 피드에 남긴 것
노출(화면에 뜬 것) 로그가 없어서 클릭률은 못 구함 → 클릭 1건당 결과로 비교
DB 원본은 raw_cache_live.pkl에 따로 저장 (기존 분석 캐시는 그대로). 시각은 DB 기준(UTC), 화면에는 한국 시각으로 표시
"""

import math
import os
from collections import Counter, defaultdict
from datetime import timedelta

from pipeline.extract_embeddings import first_image_url
from pipeline.recommender.data import OUT_DIR, load_raw, log

LIVE_CACHE = os.path.join(OUT_DIR, "raw_cache_live.pkl")
START_LOG_ID = 17772875          # 피드탭 AI 추천 출시 이후 (2026-12-01 18:38 KST)
WINDOW = timedelta(minutes=10)
KST = timedelta(hours=9)
SOURCES = ("ai", "latest")


def _kst(ts):
    return (ts + KST).strftime("%Y-%m-%d %H:%M")


def _z_test(a, n, b, m):
    """두 비율 차이 양측 p값"""
    if not n or not m:
        return None
    p = (a + b) / (n + m)
    se = math.sqrt(p * (1 - p) * (1 / n + 1 / m))
    return round(math.erfc(abs(a / n - b / m) / se / math.sqrt(2)), 4) if se else None


class LiveState:
    def __init__(self, refresh=False, start_id=START_LOG_ID):
        from utils.Mysql import Mysql
        raw = load_raw(refresh, cache=LIVE_CACHE)
        mysql = Mysql()
        try:
            c = mysql.cursor
            c.execute("""SELECT userId, targetId, createdAt, exposureType FROM userActionLog WHERE userActionLogId > %s
                AND location='feedDetail' AND target='main' AND action='view' AND origin='feedTab'
                AND userId IS NOT NULL AND targetId IS NOT NULL ORDER BY userActionLogId""", (start_id,))
            views = c.fetchall()
            feed_ids = sorted({f for _, f, _, _ in views})
            info = {}
            for i in range(0, len(feed_ids), 2000):
                part = feed_ids[i:i + 2000]
                c.execute(f"SELECT feedId, userId, createdAt, image FROM feed WHERE feedId IN ({','.join(['%s'] * len(part))})", part)
                info.update({f: (u, t, first_image_url(img)) for f, u, t, img in c.fetchall()})
        finally:
            mysql.conn.close()
        log(f"실서비스 피드탭 클릭 {len(views):,}건, 피드 {len(info):,}개")
        self.type_of = dict(raw["users"])
        first = {(u, t): ts for u, t, ts in raw["pairs"] if u != t}
        liked = defaultdict(list)
        for key in ("likes", "scraps"):
            for u, f, ts in raw[key]:
                if ts is not None:
                    liked[(key, u, f)].append(ts)
        self.clicks = []
        for u, f, ts, exp in views:
            owner, created, url = info.get(f, (None, None, None))
            sent, rev = first.get((u, owner)), first.get((owner, u))
            self.clicks.append({
                "userId": int(u), "feedId": int(f), "ts": ts, "source": "ai" if exp == "aiRecommend" else "latest",
                "owner": owner, "ownerType": self.type_of.get(owner), "url": url,
                "ageDays": round((ts - created).total_seconds() / 86400, 1) if created else None,
                "contact": bool(owner and owner != u and sent and ts <= sent <= ts + WINDOW and not (rev and rev < sent)),
                "like": any(t >= ts for t in liked.get(("likes", u, f), ())),
                "scrap": any(t >= ts for t in liked.get(("scraps", u, f), ())),
            })
        self.urls = {c["url"] for c in self.clicks if c["url"]}
        self.start = min((c["ts"] for c in self.clicks), default=None)
        self.end = max((ts for *_, ts in raw["pairs"]), default=None)
        self.by_user = defaultdict(list)
        for c in self.clicks:
            self.by_user[c["userId"]].append(c)
        self.overview = self._overview()

    def _summary(self, rows):
        out = {}
        for s in SOURCES:
            part = [c for c in rows if c["source"] == s]
            ages = sorted(c["ageDays"] for c in part if c["ageDays"] is not None)
            out[s] = {"clicks": len(part), "users": len({c["userId"] for c in part}),
                      "owners": len({c["owner"] for c in part}),
                      "contacts": sum(c["contact"] for c in part),
                      "contactPairs": len({(c["userId"], c["owner"]) for c in part if c["contact"]}),
                      "likes": sum(c["like"] for c in part), "scraps": sum(c["scrap"] for c in part),
                      "medianAgeDays": ages[len(ages) // 2] if ages else None}
        a, b = out["ai"], out["latest"]
        out["pValue"] = {k: _z_test(a[k], a["clicks"], b[k], b["clicks"]) for k in ("contacts", "likes", "scraps")}
        return out

    def _overview(self):
        days = defaultdict(list)
        types = defaultdict(list)
        for c in self.clicks:
            days[(c["ts"] + KST).strftime("%m-%d")].append(c)
            types[self.type_of.get(c["userId"])].append(c)
        users = Counter()
        for u, rows in self.by_user.items():
            has = {c["source"] for c in rows}
            users["both" if len(has) == 2 else next(iter(has))] += 1
        return {"total": self._summary(self.clicks),
                "byDay": [{"day": d, **self._summary(v)} for d, v in sorted(days.items())],
                "byType": [{"type": t, **self._summary(v)} for t, v in sorted(types.items(), key=lambda x: -len(x[1]))],
                "userMix": dict(users)}

    def meta(self):
        return {"start": _kst(self.start) if self.start else None, "end": _kst(self.end) if self.end else None,
                "startLogId": START_LOG_ID, "overview": self.overview}

    def users_payload(self, type="all", limit=300):
        rows = []
        for u, cs in self.by_user.items():
            t = self.type_of.get(u)
            if type != "all" and t != type:
                continue
            n = Counter(c["source"] for c in cs)
            rows.append({"userId": u, "type": t, "ai": n["ai"], "latest": n["latest"], "contacts": sum(c["contact"] for c in cs)})
        rows.sort(key=lambda r: (-(r["ai"] > 0 and r["latest"] > 0), -r["contacts"], -(r["ai"] + r["latest"]), r["userId"]))
        return {"count": len(rows), "items": rows[:limit]}

    def user_payload(self, user):
        cs = sorted(self.by_user.get(user, []), key=lambda c: c["ts"], reverse=True)
        items = {s: [{**{k: v for k, v in c.items() if k != "ts"}, "time": _kst(c["ts"])} for c in cs if c["source"] == s]
                 for s in SOURCES}
        return {"userId": user, "type": self.type_of.get(user), "summary": self._summary(cs), "items": items}
