"""
협업 필터링 실험: "비슷한 유저가 본 클러스터·작성자"를 점수로 쓰면 연락 예측이 나아지는지 (K=1000)

점수 (모두 시점 이전 데이터만 사용)
    cf_cluster  유저×클러스터 행동 행렬의 클러스터 간 코사인 유사도로 계산한 점수 (item-based)
    cf_owner    유저×작성자 행동 행렬의 SVD로 작성자 점수를 내고, 작성자의 피드 구성으로 클러스터에 분배
    cf_contact  유저×연락 상대 행렬로 같은 계산 (message 버전만)
모델 (train.py와 같은 스냅샷, 7/1~8/15 학습, 9/1 조기 종료, 합쳐서 재학습)
    message   기존 34개 + cf_cluster, cf_owner, cf_contact, 목표는 연락
    behavior  행동 14개 + cf_cluster, cf_owner, 목표는 활동. 연락을 쓰지 않음
평가: 10/1 시점 예측 → 10/30까지
    클러스터: 예측률·적중 @20, @50. firstSeen은 그 전까지 반응한 적 없는 클러스터로 간 연락 중 맞힌 비율
    상대: 실제 연락한 상대 중 상위 N명에 든 비율. 이미 연락한 상대, 본인, 다른 언어 작성자 제외

결과: output/recommender/mix_k1000_v5_{message,behavior}/model.txt, mix_k1000_v5/cf_eval.json (뷰어 /prediction)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import bisect
import json
import pickle
from collections import Counter, defaultdict
from datetime import timedelta

import lightgbm as lgb
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from pipeline.recommender.data import CACHE, OUT_DIR, load_dataset, log
from pipeline.recommender.eval_metrics import action_labels, contact_labels
from pipeline.recommender.features import FEATURES, SnapshotStats, build_cluster_table, user_rows
from pipeline.recommender.tendency import K, TendencyRecommender
from pipeline.recommender.train import (BEHAVIOR_FEATURES, BOOTSTRAP, CATEGORICAL, HORIZON, MAX_ROUNDS, PARAMS, TEST_END, TEST_SNAPSHOT,
                                        TRAIN_SNAPSHOTS, VAL_SNAPSHOT, baseline_dists, build_groups, ce_metric, softmax, softmax_objective)

CF_NAMES = ["cf_cluster", "cf_owner", "cf_contact"]
NAMES = [*FEATURES, *CF_NAMES]
SVD_DIM = 64
TOP_NS = [20, 50]
OWNER_NS = [50, 100, 250, 500]
FEEDS = 500
VERSIONS = {
    "message": {"drop": [], "target": "contact", "flat": "v2", "cols": 3},
    "behavior": {"drop": [f for f in FEATURES if f not in BEHAVIOR_FEATURES], "target": "behavior", "flat": "v3_behavior_only", "cols": 2},
}


def _scaled(values):
    top = values.max() if len(values) else 0
    return values / top if top > 0 else values


def _project(matrix, dim):
    """행 정규화 후 SVD. 오른쪽 특이벡터 (작성자 × dim)"""
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    norms[norms == 0] = 1
    scaled = sparse.diags(1 / norms) @ matrix
    _, _, vt = svds(scaled.astype(np.float64), k=min(dim, min(matrix.shape) - 1))
    return scaled, vt


class CFSnapshot:
    def __init__(self, ds, table, s):
        self.table = table
        users, owners = {}, {}
        rows, cols, cluster_rows, cluster_cols, cluster_vals, owner_vals = [], [], [], [], [], []
        for user, lst in ds.actions.items():
            end = bisect.bisect_left(lst, s, key=lambda r: r[0])
            by_owner, by_cluster = Counter(), Counter()
            for _, fid, _ in lst[:end]:
                owner = ds.owner_of.get(fid)
                if owner is not None and owner != user:
                    by_owner[owner] += 1
                c = ds.cluster_of.get(fid)
                if c is not None and c in table.index:
                    by_cluster[table.index[c]] += 1
            if not by_owner and not by_cluster:
                continue
            i = users.setdefault(user, len(users))
            for owner, n in by_owner.items():
                rows.append(i); cols.append(owners.setdefault(owner, len(owners))); owner_vals.append(np.log1p(n))
            for c, n in by_cluster.items():
                cluster_rows.append(i); cluster_cols.append(c); cluster_vals.append(np.log1p(n))
        self.users, self.owners = users, owners
        n_c = len(table.ids)
        self.user_owner = sparse.csr_matrix((owner_vals, (rows, cols)), shape=(len(users), len(owners)))
        self.user_cluster = sparse.csr_matrix((cluster_vals, (cluster_rows, cluster_cols)), shape=(len(users), n_c))
        col_norm = np.sqrt(self.user_cluster.multiply(self.user_cluster).sum(axis=0)).A1
        col_norm[col_norm == 0] = 1
        normalized = self.user_cluster @ sparse.diags(1 / col_norm)
        self.cluster_sim = (normalized.T @ normalized).toarray()
        np.fill_diagonal(self.cluster_sim, 0)
        self.scaled, self.vt = _project(self.user_owner, SVD_DIM)

        # 작성자별 피드의 클러스터 구성
        comp_rows, comp_cols = [], []
        for fid, c in ds.cluster_of.items():
            owner = ds.owner_of.get(fid)
            created = ds.created_of.get(fid)
            if owner in owners and c in table.index and fid in ds.eligible_lang and created is not None and created < s:
                comp_rows.append(owners[owner]); comp_cols.append(table.index[c])
        comp = sparse.csr_matrix((np.ones(len(comp_rows)), (comp_rows, comp_cols)), shape=(len(owners), n_c))
        totals = comp.sum(axis=1).A1
        totals[totals == 0] = 1
        self.owner_comp = sparse.diags(1 / totals) @ comp

        # 연락 상대 행렬 (message 버전)
        pair_rows, pair_cols = [], []
        for (u, t), ts in ds.first_contact.items():
            if ts < s and u in users and t in owners:
                pair_rows.append(users[u]); pair_cols.append(owners[t])
        self.user_contact = sparse.csr_matrix((np.ones(len(pair_rows)), (pair_rows, pair_cols)), shape=(len(users), len(owners)))
        self.contact_scaled, self.contact_vt = _project(self.user_contact, SVD_DIM) if len(pair_rows) > SVD_DIM * 2 else (None, None)

    def owner_scores(self, user):
        i = self.users.get(user)
        if i is None:
            return np.zeros(len(self.owners))
        row = self.scaled.getrow(i)
        return np.maximum((row @ self.vt.T) @ self.vt, 0).ravel()

    def features(self, user):
        """(n_clusters, 3) table.ids 순서. 유저별 최댓값으로 나눈 점수"""
        out = np.zeros((len(self.table.ids), 3), dtype=np.float32)
        i = self.users.get(user)
        if i is None:
            return out
        out[:, 0] = _scaled((self.user_cluster.getrow(i) @ self.cluster_sim).ravel())
        out[:, 1] = _scaled(self.owner_comp.T @ self.owner_scores(user))
        if self.contact_vt is not None:
            row = self.contact_scaled.getrow(i)
            if row.nnz:
                out[:, 2] = _scaled(self.owner_comp.T @ np.maximum((row @ self.contact_vt.T) @ self.contact_vt, 0).ravel())
        return out


_snapshots = {}


def snapshot_of(ds, table, s):
    if s not in _snapshots:
        log(f"  - CF 행렬 {s:%m-%d}")
        _snapshots[s] = CFSnapshot(ds, table, s)
    return _snapshots[s]


def with_cf(r, snap, table, cols):
    cf = snap.features(r.user)[[table.index[c] for c in r.clusters]]
    cf[:, cols:] = 0
    return np.column_stack([r.X, cf])


def snapshot_groups(ds, table, s, until, cfg):
    snap = snapshot_of(ds, table, s)
    groups = build_groups(ds, table, s, until, cfg["drop"], cfg["target"])
    for r, _, _ in groups:
        r.X = with_cf(r, snap, table, cfg["cols"])
    return groups


def to_lgb(groups, reference=None):
    usable = [g for g in groups if g[1].sum() > 0]
    sizes = [len(g[0].clusters) for g in usable]
    data = lgb.Dataset(np.vstack([g[0].X for g in usable]), label=np.concatenate([g[1] / g[1].sum() for g in usable]), group=sizes,
                       feature_name=NAMES, categorical_feature=CATEGORICAL, reference=reference, free_raw_data=False)
    return data, np.cumsum([0, *sizes])


def train(ds, table, cfg, out_dir):
    train_groups = []
    for s in TRAIN_SNAPSHOTS:
        train_groups += snapshot_groups(ds, table, s, s + HORIZON, cfg)
    val_groups = snapshot_groups(ds, table, VAL_SNAPSHOT, VAL_SNAPSHOT + HORIZON, cfg)
    train_data, train_off = to_lgb(train_groups)
    val_data, val_off = to_lgb(val_groups, reference=train_data)
    train_ce, val_ce = ce_metric(train_off), ce_metric(val_off)

    def feval(preds, data):
        return (val_ce if data is val_data else train_ce)(preds, data)

    model = lgb.train({**PARAMS, "objective": softmax_objective(train_off), "metric": "None"}, train_data, num_boost_round=MAX_ROUNDS,
                      valid_sets=[val_data], valid_names=["val"], feval=feval, callbacks=[lgb.early_stopping(50, verbose=False)])
    log(f"  - 최적 반복 {model.best_iteration}")
    all_data, all_off = to_lgb(train_groups + val_groups)
    final = lgb.train({**PARAMS, "objective": softmax_objective(all_off), "metric": "None"}, all_data, num_boost_round=model.best_iteration)
    final.save_model(os.path.join(out_dir, "model.txt"))
    gain = final.feature_importance("gain")
    return final, {n: round(float(v / gain.sum()), 4) for n, v in zip(NAMES, gain) if n in CF_NAMES}, model.best_iteration


def evaluate_clusters(ds, table, models, snap):
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)
    labels = {
        "contact_10m": contact_labels(raw, ds, timedelta(minutes=10)),
        "contact_1h": contact_labels(raw, ds, timedelta(hours=1)),
        "contact_1d": contact_labels(raw, ds, timedelta(days=1)),
        "scrap": action_labels(raw, ds, "scraps"),
        "like": action_labels(raw, ds, "likes"),
    }
    stats = SnapshotStats(ds, TEST_SNAPSHOT)
    flat = {f: lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_{f}", "model.txt")) for f in ("v2", "v3_behavior_only")}
    users = set().union(*[set(v) for v in labels.values()])
    log(f"예측할 유저 {len(users):,}명")
    orders, seen, index = {}, {}, None
    for u in users:
        r = user_rows(ds, table, stats, u)
        index = index or {c: i for i, c in enumerate(r.clusters)}
        cf = snap.features(u)[[table.index[c] for c in r.clusters]]
        base = baseline_dists(r)
        tie = base["popular"] * 1e-6  # 점수가 없으면 연락 인기순
        orders[u] = {
            "v5_message": np.argsort(-models["message"].predict(np.column_stack([r.X, cf]))),
            "v5_behavior": np.argsort(-models["behavior"].predict(np.column_stack([r.X, cf[:, :2], np.zeros(len(cf))]))),
            "v2": np.argsort(-flat["v2"].predict(r.X)), "v3_behavior_only": np.argsort(-flat["v3_behavior_only"].predict(r.X)),
            "cf_cluster": np.argsort(-(cf[:, 0] + tie)), "cf_owner": np.argsort(-(cf[:, 1] + tie)),
            "type_popular": np.argsort(-base["type_popular"]), "count": np.argsort(-base["count"]),
        }
        seen[u] = r.counts > 0
    methods = list(next(iter(orders.values())))
    rng = np.random.default_rng(42)
    results = {}
    for name, lab in labels.items():
        us = [u for u in lab if sum(lab[u].values()) > 0]
        per = defaultdict(list)
        first_seen = defaultdict(list)
        for u in us:
            total = sum(lab[u].values())
            target = np.zeros(len(index), dtype=np.float32)
            for c, v in lab[u].items():
                if c in index:
                    target[index[c]] = v / total
            unseen = target[~seen[u]].sum()
            for m in methods:
                t = target[orders[u][m]]
                for n in TOP_NS:
                    per[(m, f"recall@{n}")].append(float(t[:n].sum()))
                    per[(m, f"hit@{n}")].append(float(t[:n].sum() > 0))
                if unseen > 0:
                    mask = ~seen[u][orders[u][m]]
                    first_seen[m].append(float(t[:50][mask[:50]].sum() / unseen))
        idx = rng.integers(0, len(us), size=(BOOTSTRAP, len(us)))
        out = {"users": len(us), "mean": {m: {k: round(float(np.mean(per[(m, k)])), 4) for k in (*[f"recall@{n}" for n in TOP_NS], *[f"hit@{n}" for n in TOP_NS])} for m in methods},
               "firstSeenAt50": {m: round(float(np.mean(v)), 4) for m, v in first_seen.items()}, "firstSeenUsers": len(next(iter(first_seen.values()), [])), "versus": {}}
        for base, ref in (("v5_message", "v2"), ("v5_behavior", "v3_behavior_only"), ("cf_owner", "type_popular"), ("cf_cluster", "type_popular")):
            out["versus"][f"{base}_vs_{ref}"] = {}
            for n in TOP_NS:
                d = np.array(per[(base, f"recall@{n}")]) - np.array(per[(ref, f"recall@{n}")])
                b = d[idx].mean(axis=1)
                out["versus"][f"{base}_vs_{ref}"][str(n)] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
        results[name] = out
        log(f"{name}: {len(us):,}명")
    return results


def evaluate_owners(ds, snap):
    s, until = TEST_SNAPSHOT, TEST_END
    receivers = defaultdict(set)
    for u, _, ts, t in ds.events:
        if s <= ts < until:
            receivers[u].add(t)
    rec = TendencyRecommender(K, as_of=s, ds=ds)
    owner_ids = np.array(list(snap.owners))
    lang_owners = defaultdict(set)
    for fid, lang in ds.eligible_lang.items():
        created = ds.created_of.get(fid)
        if created is not None and created < s:
            owner = ds.owner_of.get(fid)
            if owner is not None:
                lang_owners[lang].add(owner)
    all_owners = set().union(*lang_owners.values())
    masks = {lang: np.isin(owner_ids, list(v)) for lang, v in lang_owners.items()}
    any_mask = np.isin(owner_ids, list(all_owners))
    views_by_type = defaultdict(Counter)
    for user, lst in ds.actions.items():
        end = bisect.bisect_left(lst, s, key=lambda r: r[0])
        utype = ds.type_of.get(user)
        for _, fid, _ in lst[:end]:
            owner = ds.owner_of.get(fid)
            if owner is not None and owner != user:
                views_by_type[utype][owner] += 1
    rows = defaultdict(list)
    feed_owner_counts = []
    position = {o: i for i, o in enumerate(owner_ids.tolist())}
    for u, targets in receivers.items():
        blocked = rec.contacted_by.get(u, set()) | {u}
        targets = targets - blocked
        if not targets:
            continue
        mask = masks.get(ds.language_of.get(u), any_mask).copy()
        for o in blocked:
            if o in position:
                mask[position[o]] = False
        scores = snap.owner_scores(u)
        popular = views_by_type[ds.type_of.get(u)]
        pop = np.array([popular[o] for o in owner_ids.tolist()], dtype=np.float64)
        pop_scaled = pop / (pop.max() or 1)
        mine = Counter()
        lst = ds.actions.get(u, [])
        for _, fid, _ in lst[:bisect.bisect_left(lst, s, key=lambda r: r[0])]:
            owner = ds.owner_of.get(fid)
            if owner in position:
                mine[owner] += 1
        mine_arr = np.zeros(len(owner_ids))
        for o, n in mine.items():
            mine_arr[position[o]] = n
        rank = {"cf": scores + pop_scaled * 1e-6, "popular": pop_scaled, "mine": mine_arr + pop_scaled * 1e-6}
        feeds = rec.recommend(u, FEEDS)["feeds"]
        rule_owners = {ds.owner_of.get(f["feedId"]) for f in feeds}
        feed_owner_counts.append(len(rule_owners))
        row = {"rule": len(targets & rule_owners) / len(targets)}
        for name, score in rank.items():
            score = np.where(mask, score, -1)
            order = np.argsort(-score)[:max(max(OWNER_NS), len(rule_owners))]
            ranked = owner_ids[order]
            for n in OWNER_NS:
                row[f"{name}@{n}"] = len(targets & set(ranked[:n].tolist())) / len(targets)
            row[f"{name}@rule"] = len(targets & set(ranked[:len(rule_owners)].tolist())) / len(targets)
        for k, v in row.items():
            rows[k].append(v)
    n = len(next(iter(rows.values())))
    idx = np.random.default_rng(42).integers(0, n, size=(BOOTSTRAP, n))
    out = {"users": n, "ruleOwnersMean": round(float(np.mean(feed_owner_counts)), 1), "mean": {k: round(float(np.mean(v)), 4) for k, v in rows.items()}, "versus": {}}
    for a, b in (("cf@rule", "rule"), ("cf@rule", "popular@rule"), ("cf@rule", "mine@rule")):
        d = np.array(rows[a]) - np.array(rows[b])
        boots = d[idx].mean(axis=1)
        out["versus"][f"{a}_vs_{b}"] = [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    return out


def main():
    ds = load_dataset(K)
    table = build_cluster_table(ds)
    models, importance, iters = {}, {}, {}
    for v, cfg in VERSIONS.items():
        log(f"[{v}] 학습")
        out_dir = os.path.join(OUT_DIR, f"mix_k{K}_v5_{v}")
        os.makedirs(out_dir, exist_ok=True)
        models[v], importance[v], iters[v] = train(ds, table, cfg, out_dir)
        log(f"  - CF 입력 비중 {importance[v]}")
    log("평가")
    snap = snapshot_of(ds, table, TEST_SNAPSHOT)
    out = {"k": K, "period": [TEST_SNAPSHOT.isoformat(), TEST_END.isoformat()], "iterations": iters, "importance": importance,
           "labels": evaluate_clusters(ds, table, models, snap), "owners": evaluate_owners(ds, snap)}
    out_dir = os.path.join(OUT_DIR, f"mix_k{K}_v5")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cf_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log("저장 완료")
    c = out["labels"]["contact_10m"]
    print(json.dumps({"importance": importance, "mean": c["mean"], "firstSeen": c["firstSeenAt50"], "firstSeenUsers": c["firstSeenUsers"], "versus": c["versus"], "owners": out["owners"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
