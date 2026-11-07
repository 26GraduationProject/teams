"""
채택 추천(AI 모델 배분 + 클러스터 안 최신순)의 변형을 피드 목록 단위로 비교

평가: 10/31 시점 데이터로 유저별 피드 500개 → 10/31~데이터 끝에 그 유저가 먼저 연락한 상대가 목록 상위 N개에 몇 명 들었나
      대상 = 그 기간 피드를 보고 10분 안에 첫 연락을 보낸 유저 (train_october.py 테스트와 같은 유저)
      지금 앱 화면이 최신순이었으므로 최신 피드가 많은 목록에 유리한 비교 (변형끼리는 모두 클러스터 안 최신순 기반이라 영향이 비슷)

변형
    base           채택안: 비율 상위 50개, 클러스터 안 최신순
    bonus_area_D   클러스터 안 순서 = 작성 후 일수 - D × (지역 일치) → 지역이 맞으면 D일 더 최근 피드처럼 취급
    bonus_both_D   위 + D × (내 유형이 그 작성자 유형에 보낸 연락 비중, 0~1)
    explore_E      50개 중 E 비율을 반응한 적 없는 클러스터(모델 점수 순)로 채우고, 피드도 E 비율만큼 배정
    top_N          비율 상위 N개 클러스터 (30, 100)

결과: output/recommender/october/feed_variants.json
실행: python pipeline/recommender/eval_feed_variants.py
      값 고르기는 다른 기간으로: --as-of 2026-10-15 --until 2026-10-31 --days 7,14,21,30 --no-extra --out .../feed_variants_1015.json
      (10/31 평가 유저로 D를 고르면 그 유저에 맞춘 값이 되어 성능이 부풀려짐)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from collections import defaultdict
from datetime import datetime

import numpy as np

from experiments.analysis.contact_insights import first_contacts
from pipeline.recommender.data import OUT_DIR, load_raw, log
from pipeline.recommender.features import user_rows
from pipeline.recommender.recommend import ADOPTED_CLUSTERS, AdoptedRecommender
from pipeline.recommender.train import BOOTSTRAP

AS_OF = datetime(2026, 10, 31)
DEPTHS = [20, 100, 500]
RESULT = os.path.join(OUT_DIR, "october", "feed_variants.json")


class Variant(AdoptedRecommender):
    def __init__(self, *args, area_days=0.0, type_days=0.0, explore=0.0, clusters=ADOPTED_CLUSTERS, **kwargs):
        super().__init__(*args, **kwargs)
        self.area_days, self.type_days, self.explore, self.clusters = area_days, type_days, explore, clusters

    def mix(self, user_id, top=None):
        top = self.clusters
        key = (user_id, top, self.explore)
        if key in self._mix_memo:
            return [dict(m) for m in self._mix_memo[key]]
        r = user_rows(self.ds, self.table, self.stats, user_id)
        s = self.model.predict(r.X) / self.temperature
        p = np.exp(s - s.max())
        order = np.argsort(-p)
        seen = r.counts > 0
        n_new = int(round(top * self.explore))
        new = [i for i in order if not seen[i]][:n_new]
        rest = [i for i in order if i not in set(new)][:top - len(new)]
        out = []
        for group, share in ((rest, 1.0 - (self.explore if new else 0.0)), (new, self.explore if new else 0.0)):
            total = p[group].sum() if group else 1.0
            out += [{"clusterId": r.clusters[i], "ratio": float(p[i] / total * share), "source": "personal" if seen[i] else "explore"} for i in group]
        out.sort(key=lambda m: -m["ratio"])
        self._mix_memo[key] = out
        return [dict(m) for m in out]

    def _ranked_in_cluster(self, cid, uvec, allowed, user_id=None):
        fids = [f for f in self.members.get(cid, []) if allowed(f)]
        if not (self.area_days or self.type_days):
            return [(f, 0.0) for f in fids]
        ds = self.ds
        my_areas = ds.area_of.get(user_id, set())
        pref = self.stats.type_pref.get(ds.type_of.get(user_id), {})

        def key(f):
            o = ds.owner_of.get(f)
            days = (self.as_of - ds.created_of[f]).total_seconds() / 86400
            return days - self.area_days * bool(my_areas & ds.area_of.get(o, set())) - self.type_days * pref.get(ds.type_of.get(o), 0.0)

        return [(f, 0.0) for f in sorted(fids, key=key)]


def main(as_of=AS_OF, until=None, days=(3, 7, 14), extra=True, result=RESULT):
    base = Variant(as_of=as_of)
    ds = base.ds
    end = until or max(a[-1][0] for a in ds.actions.values() if a)
    sent = defaultdict(set)
    for (u, t), ts in first_contacts(load_raw()).items():
        if as_of <= ts <= end:
            sent[u].add(t)
    users = sorted({u for u, _, ts, _ in ds.events if as_of <= ts <= end})
    log(f"유저 {len(users):,}명, {as_of:%m-%d} ~ {end:%m-%d %H:%M}")

    variants = {"base": base}
    make = lambda **kw: Variant(as_of=as_of, ds=ds, **kw)
    for d in days:
        variants[f"bonus_area_{d}"] = make(area_days=d)
        variants[f"bonus_both_{d}"] = make(area_days=d, type_days=d)
    if extra:
        for e in (0.2, 0.4):
            variants[f"explore_{e}"] = make(explore=e)
        for n in (30, 100):
            variants[f"top_{n}"] = make(clusters=n)

    per = {}
    for name, rec in variants.items():
        log(f"  {name}")
        rows = {d: [] for d in DEPTHS}
        age, owners = [], []
        for u in users:
            feeds = [f["feedId"] for f in rec.recommend(u)["feeds"]]
            for d in DEPTHS:
                rows[d].append(len({ds.owner_of[f] for f in feeds[:d]} & sent[u]))
            age.append(np.median([(as_of - ds.created_of[f]).days for f in feeds]) if feeds else np.nan)
            owners.append(len({ds.owner_of[f] for f in feeds}))
        per[name] = {"rows": rows, "age": float(np.nanmedian(age)), "owners": float(np.mean(owners))}

    idx = np.random.default_rng(42).integers(0, len(users), size=(BOOTSTRAP, len(users)))
    out = {"asOf": as_of.isoformat(), "end": end.isoformat(), "users": len(users), "variants": {}}
    for name, v in per.items():
        row = {"feedAgeMedian": v["age"], "owners": round(v["owners"], 1)}
        for d in DEPTHS:
            a = np.array(v["rows"][d], dtype=float)
            diff = a - np.array(per["base"]["rows"][d], dtype=float)
            bs = diff[idx].mean(axis=1)
            row[f"owners@{d}"] = round(float(a.mean()), 4)
            row[f"users@{d}"] = round(float((a > 0).mean()), 4)
            row[f"vsBase@{d}"] = [round(float(diff.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        out["variants"][name] = row
    with open(result, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for name, r in out["variants"].items():
        print(f"{name:16s} " + "  ".join(f"@{d} {r[f'owners@{d}']:.3f} ({r[f'vsBase@{d}'][0]:+.3f} [{r[f'vsBase@{d}'][1]:+.3f},{r[f'vsBase@{d}'][2]:+.3f}])" for d in (100, 500))
              + f"  나이 {r['feedAgeMedian']:.0f}일 작성자 {r['owners']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", help="YYYY-MM-DD (기본 10/31)")
    parser.add_argument("--until", help="YYYY-MM-DD (기본 데이터 끝)")
    parser.add_argument("--days", default="3,7,14", help="가산점 일수 목록")
    parser.add_argument("--no-extra", action="store_true", help="탐색 칸·클러스터 수 변형 생략")
    parser.add_argument("--out", default=RESULT)
    a = parser.parse_args()
    main(datetime.fromisoformat(a.as_of) if a.as_of else AS_OF, datetime.fromisoformat(a.until) if a.until else None,
         [float(x) if "." in x else int(x) for x in a.days.split(",")], not a.no_extra, a.out)
