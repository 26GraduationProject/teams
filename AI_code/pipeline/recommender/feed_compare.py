"""
모의 피드 비교: 같은 유저에게 같은 시점(AS_OF) 데이터로 만든 최신순 / 채택 AI 모델 / 성향 규칙 피드와, 그 뒤 실제 연락·조회

분석 뷰어(experiments/viewer, /compare)와 발표 데모 서버(demo/app.py)가 함께 씀
    최신순   시점 직전에 올라온 추천 가능 피드(같은 언어, 본인 제외)를 최신 순으로 (본 피드도 빼지 않음 = 지금 앱)
    model    adopted_recommender (AI 모델 비율 상위 50개 클러스터, 클러스터 안 최신순)
    rule     성향 규칙 (클러스터 안 취향순)
    실제     contacted = 시점 이후 이 유저가 먼저 첫 메시지를 보낸 상대 (메시지 내용은 안 씀)
             linked = 그중 피드를 보고 10분 안에 보낸 연락의 상대, viewed = 시점 이후 본 피드
"""

import bisect
import threading
from collections import defaultdict
from datetime import datetime

AS_OF = datetime(2026, 10, 31)   # 이 시점까지 데이터로 목록을 만들고, 이후 실제 행동·연락으로 결과를 확인
PAGE = 20                        # 앱처럼 스크롤 한 번에 20개
FEEDS = 500
DEPTHS = [20, 100, 500]
METHODS = ("latest", "model", "rule")


class CompareState:
    """as_of·raw·recs를 넘기면 다른 시점/데이터로 비교 (실서비스 비교: live_compare.py)"""

    def __init__(self, ds, url_of, as_of=AS_OF, raw=None, recs=None, users=None):
        from experiments.analysis.contact_insights import first_contacts
        from pipeline.recommender.data import load_raw
        self.ds, self.url_of, self.as_of = ds, url_of, as_of
        if recs is None:
            from pipeline.recommender.recommend import adopted_recommender
            from pipeline.recommender.tendency import K, TendencyRecommender
            recs = {"model": adopted_recommender(as_of=as_of, ds=ds), "rule": TendencyRecommender(K, as_of=as_of, ds=ds)}
        self.recs = recs
        self.end = max(acts[-1][0] for acts in ds.actions.values() if acts)
        latest = defaultdict(list)
        for f, lang in ds.eligible_lang.items():
            t = ds.created_of.get(f)
            if t is not None and t < as_of:
                latest[lang].append((t, f))
        self.latest = {lang: [f for _, f in sorted(v, reverse=True)] for lang, v in latest.items()}
        self.contacted_after = defaultdict(set)
        self.contacted_before = defaultdict(int)   # 시점 전에 먼저 연락한 상대 수 (유저 소개용)
        for (u, t), ts in first_contacts(raw if raw is not None else load_raw()).items():
            if as_of <= ts <= self.end:
                self.contacted_after[u].add(t)
            elif ts < as_of:
                self.contacted_before[u] += 1
        self.linked_after = defaultdict(set)
        for u, _, ts, t in ds.events:
            if ts >= as_of:
                self.linked_after[u].add(t)
        self.users = sorted(((u, len(v)) for u, v in self.linked_after.items() if users is None or u in users), key=lambda x: (-x[1], x[0]))
        self._cache, self._lock = {}, threading.Lock()

    def viewed_after(self, user):
        lst = self.ds.actions.get(user, [])
        i = bisect.bisect_left(lst, self.as_of, key=lambda r: r[0])
        return {f for _, f, _ in lst[i:]}

    def latest_for(self, user, n):
        ds = self.ds
        out = []
        for f in self.latest.get(ds.language_of.get(user)) or [f for v in self.latest.values() for f in v]:
            if ds.owner_of.get(f) != user:
                out.append({"feedId": int(f), "clusterId": ds.cluster_of.get(f)})
                if len(out) >= n:
                    break
        return out

    def feed_list(self, user, method):
        """{"feeds": [...], "summary": {상위 N: 개수}} (유저·방식별로 캐시)"""
        key = (user, method)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        if method == "latest":
            feeds = self.latest_for(user, FEEDS)
        else:
            feeds = [{"feedId": f["feedId"], "clusterId": f["clusterId"]} for f in self.recs[method].recommend(user, FEEDS)["feeds"]]
        ds = self.ds
        contacted, linked, viewed = self.contacted_after.get(user, set()), self.linked_after.get(user, set()), self.viewed_after(user)
        for f in feeds:
            o = ds.owner_of.get(f["feedId"])
            f["ownerType"] = ds.type_of.get(o)
            f["owner"] = int(o) if o is not None else None  # 발표 모드의 "연락한 상대 수" 집계용
            f["contacted"] = o in contacted
            f["linked"] = o in linked
            f["viewed"] = f["feedId"] in viewed
            f["url"] = self.url_of(f["feedId"])
        summary = {}
        for d in DEPTHS:
            part = feeds[:d]
            summary[d] = {"contactedOwners": len({ds.owner_of.get(f["feedId"]) for f in part if f["contacted"]}),
                          "contactedFeeds": sum(f["contacted"] for f in part), "viewed": sum(f["viewed"] for f in part),
                          "owners": len({ds.owner_of.get(f["feedId"]) for f in part}), "clusters": len({f["clusterId"] for f in part})}
        out = {"feeds": feeds, "summary": summary}
        with self._lock:
            if len(self._cache) > 300:
                self._cache.clear()
            self._cache[key] = out
        return out

    def users_payload(self, type="all", limit=300):
        ds = self.ds
        rows = [{"userId": u, "contacts": n, "type": ds.type_of.get(u), "actions": len(ds.actions.get(u, []))}
                for u, n in self.users if type == "all" or ds.type_of.get(u) == type]
        return {"asOf": self.as_of.isoformat(), "end": self.end.isoformat(), "count": len(rows), "items": rows[:limit]}

    def page_payload(self, user, method, offset, limit):
        data = self.feed_list(user, method)
        ds = self.ds
        return {"userId": user, "method": method, "asOf": self.as_of.isoformat(), "end": self.end.isoformat(),
                "userType": ds.type_of.get(user), "contactedAfter": len(self.contacted_after.get(user, ())),
                "linkedAfter": len(self.linked_after.get(user, ())),
                "total": len(data["feeds"]), "summary": data["summary"], "items": data["feeds"][offset:offset + limit]}
