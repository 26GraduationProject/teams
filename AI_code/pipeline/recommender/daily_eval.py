"""날짜별 평가 공통: 하루 = 한국시간 08:00 ~ 다음날 08:00, 정답 = 그날 보낸 모든 연락

DB 시각은 UTC. 한국시간 08:00 = UTC 전날 23:00.
"""
import os
import pickle
from collections import defaultdict
from datetime import datetime, timedelta

from pipeline.recommender.data import CONTACT_TYPES, OUT_DIR, _fetch, log
from utils.Mysql import Mysql

KST = timedelta(hours=9)
DAY_START_KST = 8                     # 하루 시작 (한국시간)
FIRST_DAY = datetime(2026, 11, 1)     # 한국 날짜
N_DAYS = 30
DAYS = [FIRST_DAY + timedelta(days=i, hours=DAY_START_KST) - KST for i in range(N_DAYS)]   # 각 날짜 시작 (UTC)
DAY_MSG_CACHE = os.path.join(OUT_DIR, "raw_cache_daymsg.pkl")


def day_key(day):
    """UTC 시작 시각 → 한국 날짜 문자열 (2026-11-01)"""
    return (day + KST).date().isoformat()


def day_messages(refresh=False):
    """{한국 날짜: {보낸 사람: {받은 사람}}} — 그날(08시~08시) 보낸 연락 메시지 전부 (첫 연락·먼저 보낸 쪽 여부 무관)"""
    if os.path.exists(DAY_MSG_CACHE) and not refresh:
        with open(DAY_MSG_CACHE, "rb") as f:
            return pickle.load(f)
    shift = 9 - DAY_START_KST   # UTC에 더하면 "08시에 시작하는 한국 날짜"가 되는 시간 (= 1)
    marks = ",".join(["%s"] * len(CONTACT_TYPES))
    mysql = Mysql()
    try:
        rows = _fetch(mysql, "날짜별 연락", f"""SELECT userId, targetId, DATE(createdAt + INTERVAL {shift} HOUR) FROM message
            WHERE type IN ({marks}) AND createdAt >= %s AND createdAt < %s
            GROUP BY userId, targetId, DATE(createdAt + INTERVAL {shift} HOUR)""",
                      [*CONTACT_TYPES, DAYS[0], DAYS[-1] + timedelta(days=1)])
    finally:
        mysql.conn.close()
    out = defaultdict(lambda: defaultdict(set))
    for u, t, d in rows:
        if u != t:
            out[d.isoformat()][u].add(t)
    out = {d: dict(v) for d, v in out.items()}
    with open(DAY_MSG_CACHE, "wb") as f:
        pickle.dump(out, f)
    log(f"날짜별 연락: {len(out)}일, 유저·날짜 {sum(len(v) for v in out.values()):,}")
    return out
