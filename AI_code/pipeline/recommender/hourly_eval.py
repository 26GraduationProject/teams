"""1시간 단위 평가: 11월 매 시각(한국시간 정각, 30일 × 24 = 720개) 그 시점 목록 → 그 1시간 행동으로 채점

방식 (모두 그 시각까지 데이터로 목록 100개):
  latest          앱 최신순 (같은 언어, 본인 제외)
  k1000_adopted   지금 채택된 AI 추천 (K=1000, mix_k1000_v2_oct)
  k100_contact    K=100 연락 모델 (k_search/k100)
  k100_reaction   K=100 반응성 모델 A (reaction/k100/no_contact, 연락 입력 8개 제외)
지표 (상위 20/40/60/80/100개):
  contact  그 1시간에 연락(메시지)을 보낸 상대가 몇 명 들었나 — 그 시간 연락을 보냈고 피드 활동도 있는 유저, 시간당 최대 100명
  react    그 1시간에 반응(조회·좋아요·댓글·스크랩)한 피드가 몇 개 들었나 — 그 시간 반응 1회 이상 유저, 시간당 최대 100명
  direct   그중 좋아요·댓글·스크랩만
구간: 날짜(한국) 단위 부트스트랩 — 같은 날의 시간끼리 묶어서 다시 뽑음, 방식끼리 같은 케이스로 짝

실행: PYTHONPATH=. python pipeline/recommender/hourly_eval.py [--workers 10] [--summarize]
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import bisect
import json
import multiprocessing as mp
import pickle
import time
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from pipeline.recommender.data import CONTACT_TYPES, OUT_DIR, _fetch, load_dataset, load_raw, log
from pipeline.recommender.live_compare import LIVE_CACHE

KST = timedelta(hours=9)
FIRST = datetime(2026, 11, 1) - KST          # 한국시간 11/1 00:00 (UTC)
HOURS = [FIRST + timedelta(hours=i) for i in range(30 * 24)]
CAP = 100                                     # 시간당 지표별 평가 유저 상한
DEPTHS = [20, 40, 60, 80, 100]
LIST_N = max(DEPTHS)
METHODS = ["latest", "k1000_adopted", "k100_contact", "k100_reaction"]
LABELS = {"latest": "앱 최신순", "k1000_adopted": "AI 추천 (지금 채택, K=1000)",
          "k100_contact": "AI 연락 모델 (K=100)", "k100_reaction": "AI 반응성 모델 A (K=100)"}
DIRECT = {"like", "comment", "scrap"}
RESULT_DIR = os.path.join(OUT_DIR, "hourly")
ROWS_DIR = os.path.join(RESULT_DIR, "rows")
MSG_CACHE = os.path.join(OUT_DIR, "raw_cache_hourmsg.pkl")
_shared = {}


def kst_key(h):
    return (h + KST).strftime("%Y-%m-%d %H")


def hour_messages(refresh=False):
    """{UTC 정각: {보낸 사람: {받은 사람}}} — 그 1시간에 보낸 연락 메시지 전부"""
    if os.path.exists(MSG_CACHE) and not refresh:
        with open(MSG_CACHE, "rb") as f:
            return pickle.load(f)
    from utils.Mysql import Mysql
    marks = ",".join(["%s"] * len(CONTACT_TYPES))
    mysql = Mysql()
    try:
        rows = _fetch(mysql, "시간별 연락", f"""SELECT userId, targetId, DATE_FORMAT(createdAt, '%%Y-%%m-%%d %%H') FROM message
            WHERE type IN ({marks}) AND createdAt >= %s AND createdAt < %s
            GROUP BY userId, targetId, DATE_FORMAT(createdAt, '%%Y-%%m-%%d %%H')""",
                      [*CONTACT_TYPES, HOURS[0], HOURS[-1] + timedelta(hours=1)])
    finally:
        mysql.conn.close()
    out = defaultdict(lambda: defaultdict(set))
    for u, t, h in rows:
        if u != t:
            out[datetime.strptime(h, "%Y-%m-%d %H")][u].add(t)
    out = {h: dict(v) for h, v in out.items()}
    with open(MSG_CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


def _window(lst, start, end):
    return lst[bisect.bisect_left(lst, start, key=lambda r: r[0]):bisect.bisect_left(lst, end, key=lambda r: r[0])]


def cases_for(ds, msgs, h):
    """한 시각의 평가 대상: (연락 유저, {유저: 연락 상대}, 반응 유저, {유저: 반응 피드}, {유저: 직접 반응 피드})"""
    end = h + timedelta(hours=1)
    rng = np.random.default_rng(int(h.timestamp()))
    sent = msgs.get(h, {})
    c_users = sorted(u for u in sent if u in ds.language_of and _window(ds.actions.get(u, []), h, end))
    every, direct = {}, {}
    for u, lst in ds.actions.items():
        w = _window(lst, h, end)
        if w and u in ds.language_of:
            every[u] = {f for _, f, _ in w}
            direct[u] = {f for _, f, a in w if a in DIRECT}
    r_users = sorted(every)
    if len(c_users) > CAP:
        c_users = sorted(rng.choice(c_users, CAP, replace=False).tolist())
    if len(r_users) > CAP:
        r_users = sorted(rng.choice(r_users, CAP, replace=False).tolist())
    return c_users, sent, r_users, every, direct


def score(owner_of, lists, c_users, sent, r_users, every, direct):
    out = {f"{m}@{d}": [] for m in ("contact", "react", "direct") for d in DEPTHS}
    for u in c_users:
        for d in DEPTHS:
            out[f"contact@{d}"].append(len({owner_of[f] for f in lists[u][:d]} & sent[u]))
    for u in r_users:
        for d in DEPTHS:
            top = set(lists[u][:d])
            out[f"react@{d}"].append(len(top & every[u]))
            out[f"direct@{d}"].append(len(top & direct[u]))
    return out


def run_hour(h):
    path = os.path.join(ROWS_DIR, kst_key(h).replace(" ", "_") + ".json")
    if os.path.exists(path):
        return h, None
    from pipeline.recommender.search_k import latest_lister, recommender_for
    ds1000, ds100, msgs = _shared["ds1000"], _shared["ds100"], _shared["msgs"]
    start = time.time()
    c_users, sent, r_users, every, direct = cases_for(ds100, msgs, h)
    users = sorted(set(c_users) | set(r_users))
    out = {"hour": kst_key(h), "contactUsers": len(c_users), "reactUsers": len(r_users), "methods": {}}
    for m in METHODS:
        if m == "latest":
            make, ds = latest_lister(ds100, h), ds100
        else:
            ds, k, model = {"k1000_adopted": (ds1000, 1000, "mix_k1000_v2_oct"),
                            "k100_contact": (ds100, 100, "k_search/k100"),
                            "k100_reaction": (ds100, 100, "reaction/k100/no_contact")}[m]
            rec = recommender_for(ds, k, model, as_of=h)
            make = lambda u, rec=rec: [f["feedId"] for f in rec.recommend(u, LIST_N, 50)["feeds"]]
        lists = {u: make(u) for u in users}
        out["methods"][m] = score(ds.owner_of, lists, c_users, sent, r_users, every, direct)
    out["seconds"] = round(time.time() - start, 1)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return h, out


def record(row):
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")


def _ci(num, den, idx):
    """케이스 합/수를 날짜별로 모아 둔 값으로 비율의 부트스트랩 구간"""
    bs = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)
    return [round(float(num.sum() / max(den.sum(), 1)), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summarize():
    hours = []
    for name in sorted(os.listdir(ROWS_DIR)):
        with open(os.path.join(ROWS_DIR, name), encoding="utf-8") as f:
            hours.append(json.load(f))
    metrics = list(hours[0]["methods"]["latest"])
    days = sorted({h["hour"][:10] for h in hours})
    di = {d: i for i, d in enumerate(days)}
    idx = np.random.default_rng(42).integers(0, len(days), size=(2000, len(days)))

    def agg(select):
        """select(hour) → 포함 여부. {방식: {지표: (날짜별 합, 날짜별 수)}}"""
        out = {m: {k: [np.zeros(len(days)), np.zeros(len(days))] for k in metrics} for m in METHODS}
        for h in hours:
            if not select(h):
                continue
            i = di[h["hour"][:10]]
            for m in METHODS:
                for k in metrics:
                    v = h["methods"][m][k]
                    out[m][k][0][i] += sum(v)
                    out[m][k][1][i] += len(v)
        return out

    def block(select):
        a = agg(select)
        res = {}
        for m in METHODS:
            row = {}
            for k in metrics:
                s, n = a[m][k]
                row[k] = round(float(s.sum() / max(n.sum(), 1)), 4)
                if m != "latest":
                    row[f"vsLatest:{k}"] = _ci(s - a["latest"][k][0], n, idx)
                    if m != "k1000_adopted":
                        row[f"vsK1000:{k}"] = _ci(s - a["k1000_adopted"][k][0], n, idx)
            res[m] = row
        res["cases"] = {"contact": int(a["latest"]["contact@20"][1].sum()), "react": int(a["latest"]["react@20"][1].sum())}
        return res

    by_hour = {f"{hh:02d}": block(lambda h, hh=hh: h["hour"][11:13] == f"{hh:02d}") for hh in range(24)}
    out = {"settings": {"hours": len(hours), "days": days, "cap": CAP, "depths": DEPTHS, "listN": LIST_N, "methods": METHODS, "labels": LABELS,
                        "data": os.path.basename(LIVE_CACHE)},
           "overall": block(lambda h: True), "byHour": by_hour,
           "seconds": round(sum(h["seconds"] for h in hours)), "updatedAt": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(RESULT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    o = out["overall"]
    record({"event": "summary", "hours": len(hours), **{f"{m}:{k}": o[m][k] for m in METHODS for k in ("contact@20", "contact@100", "react@20", "react@100")}})
    for m in METHODS:
        log(f"{m}: " + "  ".join(f"{k} {o[m][k]:.4f}" for k in ("contact@20", "contact@100", "react@20", "react@100", "direct@100")))
    log(f"요약: {len(hours)}시간, 연락 케이스 {o['cases']['contact']:,}, 반응 케이스 {o['cases']['react']:,}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    os.makedirs(ROWS_DIR, exist_ok=True)
    if args.summarize:
        summarize()
        return
    from pipeline.recommender import train_reaction as tr
    tr.configure(100)
    raw = load_raw(cache=LIVE_CACHE)
    ds1000 = load_dataset(1000, raw=raw)
    ds100 = tr.k80_dataset(ds1000)
    msgs = hour_messages()
    log(f"시간별 연락: {len(msgs)}시간, 유저·시간 {sum(len(v) for v in msgs.values()):,}")
    _shared.update(ds1000=ds1000, ds100=ds100, msgs=msgs)
    todo = [h for h in HOURS if not os.path.exists(os.path.join(ROWS_DIR, kst_key(h).replace(" ", "_") + ".json"))]
    record({"event": "start", "hours": len(HOURS), "todo": len(todo), "workers": args.workers, "cap": CAP, "methods": METHODS})
    start, done = time.time(), 0
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=24) as pool:
        for h, out in pool.imap_unordered(run_hour, todo):
            done += 1
            if out and done % 24 == 0:
                log(f"  {done}/{len(todo)}시간 ({(time.time() - start) / 60:.0f}분) · 마지막 {out['hour']}: 연락 {out['contactUsers']} · 반응 {out['reactUsers']}명 · {out['seconds']}초")
    summarize()


if __name__ == "__main__":
    main()
