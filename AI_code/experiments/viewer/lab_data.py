"""실험 비교 페이지(/lab)용 데이터: 저장된 실험 결과(케이스별 점수)를 평가·지표별로 모아 같은 형식으로 바꿈

평가(eval) × 지표(fam)마다 '데이터셋' 하나 = 같은 케이스(날짜·시각·유저)로 채점한 방식들의 묶음
  daily  : 하루 단위 30일 (연락 = k_search/daily, 반응·직접 반응 = reaction/k100/daily)
  hourly : 1시간 단위 720시각 (hourly/rows + hourly/k/rows)
  nov    : 11/1 목록 한 번 → 11월 한 달 (k_search/nov, 연락만)
방식마다 단위(날짜 또는 유저)별 점수 합 s·케이스 수 n을 깊이별로 들고, 두 방식의 차이 구간은 같은 단위끼리 짝지은 부트스트랩
"""
import glob
import json
import os
import re
import threading
from collections import defaultdict

import numpy as np

DEPTHS = [20, 40, 60, 80, 100]
BOOT = 2000

EVALS = {
    "daily": {"label": "하루 단위", "fams": ["contact", "react", "direct"]},
    "hourly": {"label": "1시간 단위", "fams": ["contact", "react", "direct"]},
    "nov": {"label": "11월 한 달", "fams": ["contact"]},
}
FAMS = {"contact": ("연락", "명"), "react": ("반응", "개"), "direct": ("직접 반응", "개")}
GROUPS = ["기준", "반응 모델", "K 탐색"]
# 채택 (2026-12-05): 연락 = K=100 연락 모델, 반응 = 반응으로만 학습한 모델 A의 K=30 (반응 모델 K 탐색: 하루·1시간 단위 절충)
ADOPTED = {"contact": "k100", "react": "react_a_k30", "direct": "react_a_k30"}


def _label(mid):
    if mid == "latest":
        return "앱 최신순", "기준"
    if mid == "k1000":
        return "지금 AI (K=1000)", "기준"
    m = re.fullmatch(r"react_([ab])(?:_k(\d+))?", mid)
    if m:
        return f"반응 모델 {m.group(1).upper()} (K={m.group(2) or 100})", "반응 모델"
    return f"K={mid[1:]}", "K 탐색"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Dataset:
    """methods: {id: {depth: (s, n)}} · 단위 축은 모든 방식이 같은 순서"""

    def __init__(self, units, methods, mode, info):
        self.units, self.methods, self.mode, self.info = units, methods, mode, info
        self.idx = np.random.default_rng(42).integers(0, len(units), size=(BOOT, len(units)))

    def value(self, mid, d):
        s, n = self.methods[mid][d]
        return float(np.mean(s / np.maximum(n, 1))) if self.mode == "unit_mean" else float(s.sum() / max(n.sum(), 1))

    def diff(self, a, b, d):
        """a − b와 95% 구간 (같은 단위끼리 짝지어 부트스트랩)"""
        sa, n = self.methods[a][d]
        sb, _ = self.methods[b][d]
        if self.mode == "unit_mean":
            per = (sa - sb) / np.maximum(n, 1)
            est, bs = per.mean(), per[self.idx].mean(axis=1)
        else:
            dd = sa - sb
            est, bs = dd.sum() / max(n.sum(), 1), dd[self.idx].sum(axis=1) / np.maximum(n[self.idx].sum(axis=1), 1)
        return [round(float(est), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def _seed_mean(files, key):
    """같은 K의 seed 여러 개 → 케이스별 평균 (요약 페이지와 같은 기준)"""
    out = None
    for p in files:
        arr = key(_load(p))
        out = arr if out is None else {u: {d: out[u][d] + arr[u][d] for d in out[u]} for u in out}
    return {u: {d: v / len(files) for d, v in r.items()} for u, r in out.items()}


def _k_files(base):
    by_k = defaultdict(list)
    for p in glob.glob(os.path.join(base, "result_k*.json")):
        m = re.fullmatch(r"result_k(\d+)(?:_s\d+)?\.json", os.path.basename(p))
        if m:
            by_k[int(m.group(1))].append(p)
    return dict(sorted(by_k.items()))


def _daily_contact(root):
    base = os.path.join(root, "k_search", "daily")
    bl = _load(os.path.join(base, "baselines.json"))
    days = sorted(bl["latest"])
    as_arr = lambda by_day: {day: {d: np.asarray(by_day[day][str(d)], float) for d in DEPTHS} for day in days}
    raw = {"latest": as_arr(bl["latest"]), "k1000": as_arr(bl["k1000_adopted"])}
    for k, files in _k_files(base).items():
        raw[f"k{k}"] = _seed_mean(files, lambda r: as_arr(r["daily"]))
    methods = {m: {d: (np.array([r[day][d].sum() for day in days]), np.array([len(r[day][d]) for day in days], float)) for d in DEPTHS}
               for m, r in raw.items()}
    n_cases = int(methods["latest"][20][1].sum())
    info = [("케이스", f"날짜 {len(days)}일 × 하루 최대 300명 = {n_cases:,}개"),
            ("목록 시점", "매일 08시 (한국), 그 시각까지 데이터로 목록 100개"),
            ("정답", "그날 08시 ~ 다음날 08시에 연락한 상대 전부"),
            ("평가 유저", "그날 연락을 보냈고 피드 활동도 있는 유저"),
            ("점수", "날짜별 유저 평균 → 30일 평균 · K는 seed 여러 개면 평균"),
            ("차이 구간", "날짜 단위로 짝지은 부트스트랩 2,000회")]
    return Dataset(days, methods, "unit_mean", info), os.path.getmtime(os.path.join(base, "summary.json"))


def _reaction_dirs(root):
    """반응 모델 결과 폴더: K=100이 기준, 다른 K는 평가 유저가 같을 때만 합침 (최신순 점수로 확인)"""
    out = [(100, os.path.join(root, "reaction", "k100", "daily"))]
    for d in sorted(glob.glob(os.path.join(root, "reaction", "k*", "daily"))):
        m = re.fullmatch(r"k(\d+)", os.path.basename(os.path.dirname(d)))
        if m and int(m.group(1)) != 100 and os.path.exists(os.path.join(d, "result.json")):
            out.append((int(m.group(1)), d))
    return out


def _daily_reaction(root, fam):
    base = os.path.join(root, "reaction", "k100", "daily")
    res = _load(os.path.join(base, "result.json"))
    days = list(res["days"])
    methods, ref_latest = {}, None
    for k, d_dir in _reaction_dirs(root):
        ids = {"latest": "latest", "contact_model": f"k{k}", "no_contact": "react_a" if k == 100 else f"react_a_k{k}",
               "behavior_only": "react_b" if k == 100 else f"react_b_k{k}"}
        latest_p = os.path.join(d_dir, "rows_latest.json")
        if not os.path.exists(latest_p):
            continue
        lat = _load(latest_p)["daily"]
        if ref_latest is None:
            ref_latest = lat
        elif any(lat.get(day) != ref_latest[day] for day in days):
            continue   # 평가 유저가 다르면 짝 비교가 안 되므로 뺌
        for src, mid in ids.items():
            p = os.path.join(d_dir, f"rows_{src}.json")
            if mid in methods or not os.path.exists(p):
                continue
            daily = _load(p)["daily"]
            methods[mid] = {d: (np.array([sum(daily[day][f"{fam}@{d}"]) for day in days], float),
                                np.array([len(daily[day][f"{fam}@{d}"]) for day in days], float)) for d in DEPTHS}
    n_cases = int(methods["latest"][20][1].sum())
    what = "조회·좋아요·댓글·스크랩" if fam == "react" else "좋아요·댓글·스크랩 (조회 제외)"
    info = [("케이스", f"날짜 {len(days)}일 × 하루 최대 {res.get('dayUsersCap', 300)}명 = {n_cases:,}개"),
            ("목록 시점", "매일 08시 (한국), 목록 100개"),
            ("정답", f"그날 08시 ~ 다음날 08시에 {what}한 피드"),
            ("평가 유저", "그날 반응이 있는 유저"),
            ("반응 모델", "A = 연락 입력 8개만 뺌 · B = 행동 입력만 · K=숫자는 연락 모델"),
            ("점수", "날짜별 유저 평균 → 30일 평균"),
            ("차이 구간", "날짜 단위로 짝지은 부트스트랩 2,000회")]
    return Dataset(days, methods, "unit_mean", info), os.path.getmtime(os.path.join(base, "result.json"))


def _hourly_all(root):
    """1시간 단위: 지표 3개를 한 번에 읽음 (파일이 많아서)"""
    base = os.path.join(root, "hourly")
    rows = {}
    for p in sorted(glob.glob(os.path.join(base, "rows", "*.json"))):
        r = _load(p)
        rows[r["hour"]] = {"latest": r["methods"]["latest"], "k1000": r["methods"]["k1000_adopted"],
                           "k100": r["methods"]["k100_contact"], "react_a": r["methods"]["k100_reaction"]}
    hours = sorted(rows)
    for d in sorted(glob.glob(os.path.join(base, "k", "rows", "k*")) + glob.glob(os.path.join(base, "k", "rows", "react_*"))):
        files = glob.glob(os.path.join(d, "*.json"))
        if len(files) != len(hours):
            continue   # 아직 덜 끝난 K
        mid = os.path.basename(d)
        for p in files:
            r = _load(p)
            rows[r["hour"]][mid] = r["rows"]
    days = sorted({h[:10] for h in hours})
    di = {day: i for i, day in enumerate(days)}
    out = {}
    for fam in ("contact", "react", "direct"):
        methods = {}
        for mid in rows[hours[0]]:
            per = {}
            for d in DEPTHS:
                s, n = np.zeros(len(days)), np.zeros(len(days))
                for h in hours:
                    v = rows[h][mid][f"{fam}@{d}"]
                    s[di[h[:10]]] += sum(v)
                    n[di[h[:10]]] += len(v)
                per[d] = (s, n)
            methods[mid] = per
        n_cases = int(methods["latest"][20][1].sum())
        target = {"contact": "그 1시간에 연락한 상대", "react": "그 1시간에 조회·좋아요·댓글·스크랩한 피드",
                  "direct": "그 1시간에 좋아요·댓글·스크랩한 피드 (조회 제외)"}[fam]
        users = "그 1시간에 연락을 보냈고 피드 활동도 있는 유저" if fam == "contact" else "그 1시간에 반응이 1번 이상 있는 유저"
        info = [("케이스", f"11월 매 정각 {len(hours)}개 × 시간당 최대 100명 = {n_cases:,}개"),
                ("목록 시점", "매 정각, 그 시각까지 데이터로 목록 100개"),
                ("정답", target),
                ("평가 유저", users),
                ("K 탐색", "K마다 연락 모델 (seed 42), 같은 시각·같은 유저"),
                ("점수", "전체 케이스 평균 (케이스 합 ÷ 수)"),
                ("차이 구간", "날짜 단위로 짝지은 부트스트랩 2,000회")]
        out[fam] = Dataset(days, methods, "ratio", info)
    k_res = os.path.join(base, "k", "result.json")
    mtime = max(os.path.getmtime(os.path.join(base, "result.json")), os.path.getmtime(k_res) if os.path.exists(k_res) else 0)
    return out, mtime


def _nov_contact(root):
    base = os.path.join(root, "k_search", "nov")
    bl = _load(os.path.join(base, "baselines.json"))
    as_arr = lambda r: {"all": {d: np.asarray(r[str(d)], float) for d in DEPTHS}}
    raw = {"latest": as_arr(bl["latest"]), "k1000": as_arr(bl["k1000_adopted"])}
    for k, files in _k_files(base).items():
        raw[f"k{k}"] = _seed_mean(files, lambda r: as_arr(r["rows"]))
    n_users = len(raw["latest"]["all"][20])
    methods = {m: {d: (r["all"][d], np.ones(n_users)) for d in DEPTHS} for m, r in raw.items()}
    info = [("케이스", f"유저 {n_users:,}명"),
            ("목록 시점", "11/1 09시 (한국) 한 번, 목록 100개"),
            ("정답", "11월 한 달 동안 연락한 상대 전부"),
            ("평가 유저", "11월에 연락을 보낸 유저"),
            ("점수", "유저 평균 · K는 seed 여러 개면 평균"),
            ("차이 구간", "유저 단위로 짝지은 부트스트랩 2,000회")]
    return Dataset(list(range(n_users)), methods, "ratio", info), os.path.getmtime(os.path.join(base, "summary.json"))


class LabData:
    def __init__(self, root):
        self.root = root
        self._cache, self._lock = {}, threading.Lock()

    def _stamp(self, ev):
        p = {"daily": ["k_search/daily/summary.json"] + [os.path.relpath(os.path.join(d, "result.json"), self.root) for _, d in _reaction_dirs(self.root)], "hourly": ["hourly/result.json", "hourly/k/result.json"],
             "nov": ["k_search/nov/summary.json"]}[ev]
        return max((os.path.getmtime(os.path.join(self.root, x)) for x in p if os.path.exists(os.path.join(self.root, x))), default=0)

    def get(self, ev, fam):
        if ev not in EVALS or fam not in EVALS[ev]["fams"]:
            raise KeyError(f"{ev}/{fam}")
        with self._lock:
            stamp = self._stamp(ev)
            hit = self._cache.get(ev)
            if not hit or hit[0] != stamp:
                if ev == "daily":
                    data = {"contact": _daily_contact(self.root)[0], "react": _daily_reaction(self.root, "react")[0],
                            "direct": _daily_reaction(self.root, "direct")[0]}
                elif ev == "hourly":
                    data = _hourly_all(self.root)[0]
                else:
                    data = {"contact": _nov_contact(self.root)[0]}
                hit = self._cache[ev] = (stamp, data)
            return hit[1][fam], stamp

    def table(self, ev, fam, ref):
        ds, stamp = self.get(ev, fam)
        if ref not in ds.methods:
            ref = next(m for m in ("k1000", "k100", "latest") if m in ds.methods)
        rows = []
        for mid in ds.methods:
            label, group = _label(mid)
            rows.append({"id": mid, "label": label, "group": group, "k": int(mid[1:]) if re.fullmatch(r"k\d+", mid) else None,
                         "values": {d: round(ds.value(mid, d), 4) for d in DEPTHS},
                         "vsRef": None if mid == ref else {d: ds.diff(mid, ref, d) for d in DEPTHS}})
        rows.sort(key=lambda r: (GROUPS.index(r["group"]), r["k"] or 0, r["id"]))
        best = {d: max((r for r in rows if r["id"] != "latest"), key=lambda r: r["values"][d])["id"] for d in DEPTHS}
        from datetime import datetime
        return {"eval": ev, "fam": fam, "ref": ref, "adopted": ADOPTED[fam] if ADOPTED[fam] in ds.methods else None, "depths": DEPTHS, "unit": FAMS[fam][1], "rows": rows, "bestAi": best,
                "info": [list(x) for x in ds.info], "updatedAt": datetime.fromtimestamp(stamp).isoformat(timespec="minutes")}

    def pair(self, ev, fam, a, b):
        ds, _ = self.get(ev, fam)
        if a not in ds.methods or b not in ds.methods:
            raise KeyError(f"{a} / {b}")
        return {"a": a, "b": b, "labelA": _label(a)[0], "labelB": _label(b)[0],
                "rows": [{"depth": d, "a": round(ds.value(a, d), 4), "b": round(ds.value(b, d), 4), "diff": ds.diff(a, b, d)} for d in DEPTHS]}


def meta():
    return {"evals": [{"id": k, "label": v["label"], "fams": v["fams"]} for k, v in EVALS.items()],
            "fams": {k: {"label": v[0], "unit": v[1]} for k, v in FAMS.items()}}
