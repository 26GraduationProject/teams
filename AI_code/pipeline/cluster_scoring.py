"""
선호 클러스터 점수: 행동 횟수 × 전환율 배수

    전환율 = 직전 10분 조회로 연결된 첫 연락 수 ÷ 조회 수 (experiments/analysis/contact_attribution.py 결과)
    축소 전환율 = (연락 + SHRINK × 전체 전환율) / (조회 + SHRINK)   # 조회가 적은 클러스터의 우연한 고전환 방지
    배수 = 축소 전환율 ÷ 전체 전환율, CLIP 범위로 제한             # 행동 횟수 신호를 뒤엎지 않도록
    조회 기록이 없는 클러스터의 배수는 1

검증: experiments/analysis/eval_conversion_ranking.py (시간 분할, 같은 SHRINK/CLIP)
"""

import json
import os

from pipeline import paths

CONVERSION_FILE = os.path.join(paths.OUTPUT, "analysis", "contact_attribution", "result.json")
WINDOW = "10분"
SHRINK = 1000
CLIP = (0.5, 2.0)


def multipliers_from_rows(rows, window=WINDOW):
    """rows: [{"clusterId", "views", window: 연락 수}] → {clusterId: 배수}"""
    total_views = sum(r["views"] for r in rows)
    total_contacts = sum(r[window] for r in rows)
    if not total_views or not total_contacts:
        return {}
    overall = total_contacts / total_views
    out = {}
    for r in rows:
        rate = (r[window] + SHRINK * overall) / (r["views"] + SHRINK)
        out[r["clusterId"]] = min(CLIP[1], max(CLIP[0], rate / overall))
    return out


def load_multipliers(model_id, k, path=CONVERSION_FILE):
    """모델·K의 클러스터별 전환율 배수. 분석 결과가 없으면 FileNotFoundError, 해당 조합이 없으면 {}"""
    with open(path, encoding="utf-8") as f:
        clusters = json.load(f)["clusters"]
    return multipliers_from_rows(clusters.get(f"{model_id}_k{k}", []))
