"""
시연 유저 고르기: 비교 페이지와 같은 조건(10/31 시점 목록, 이후 실제 연락)으로 모든 대상 유저를 계산해
AI 목록 앞 3화면(60개)에 실제 연락 상대가 2명 이상, 최신순은 0명인 유저를 차이 큰 순으로 출력

실행: python demo/pick_demo_user.py demo/candidates.json
결과: 유저별 m60/l60(AI/최신순 앞 60개 안 연락 상대 수), m100/l100, m500/l500, 첫 등장 순위
      (2026-12 실행 결과 시연 유저 = 175713, 뷰티)
유저별로 세면 상위 500개 기준 AI 187명 / 최신순 107명 / 같음 354명 (작성자 단위) → 시연 유저는 잘 보이는 사례이고, 발표에서는 전체 평균과 함께 보여 줄 것
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict, Counter
from datetime import datetime
import json
from experiments.analysis.contact_insights import first_contacts
from pipeline.recommender.data import load_raw
from pipeline.recommender.recommend import AdoptedRecommender
AS_OF = datetime(2026, 10, 31)
rec = AdoptedRecommender(as_of=AS_OF); ds = rec.ds
end = max(a[-1][0] for a in ds.actions.values() if a)
sent = defaultdict(set)
for (u, t), ts in first_contacts(load_raw()).items():
    if AS_OF <= ts <= end: sent[u].add(t)
latest = defaultdict(list)
for f, lang in ds.eligible_lang.items():
    t = ds.created_of.get(f)
    if t is not None and t < AS_OF: latest[lang].append((t, f))
latest = {k: [f for _, f in sorted(v, reverse=True)] for k, v in latest.items()}
users = sorted({u for u, _, ts, _ in ds.events if ts >= AS_OF})
rows = []
for u in users:
    m = [f["feedId"] for f in rec.recommend(u)["feeds"]]
    l = [f for f in latest.get(ds.language_of.get(u), []) if ds.owner_of.get(f) != u][:500]
    # 상대(작성자) 단위: 같은 사람 사진이 여러 장이면 처음 나온 순위 하나만
    def pos(lst):
        first = {}
        for i, f in enumerate(lst):
            o = ds.owner_of.get(f)
            if o in sent[u] and o not in first:
                first[o] = i + 1
        return sorted(first.values())
    pm, pl = pos(m), pos(l)
    hit = lambda p, n: sum(1 for x in p if x <= n)
    mix = rec.mix(u)
    rows.append({"user": u, "type": ds.type_of.get(u), "actions": len(ds.actions.get(u, [])), "sent": len(sent[u]),
                 "m60": hit(pm, 60), "l60": hit(pl, 60), "m100": hit(pm, 100), "l100": hit(pl, 100), "m500": len(pm), "l500": len(pl),
                 "firstM": pm[0] if pm else None, "firstL": pl[0] if pl else None, "top10share": round(sum(x["ratio"] for x in mix[:10]), 3)})
json.dump(rows, open(sys.argv[1], "w"))
# 후보: AI가 앞 3화면(60개) 안에 연락 상대를 2명 이상, 최신순은 0명, 상대를 너무 많이 연락하지 않은 유저(우연 줄이기)
cand = [r for r in rows if r["m60"] >= 2 and r["l60"] == 0 and r["sent"] <= 30]
cand.sort(key=lambda r: (-(r["m60"] - r["l60"]), r["firstM"], -r["top10share"]))
print("전체", len(rows), "후보", len(cand))
for k in ("60", "100", "500"):
    a_ = sum(r["m" + k] > r["l" + k] for r in rows); b_ = sum(r["m" + k] < r["l" + k] for r in rows)
    print(f"상위 {k}개: AI가 더 많이 맞힌 유저 {a_}, 최신순 {b_}, 같음 {len(rows) - a_ - b_}")
for r in cand[:15]: print(r)
