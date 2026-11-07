"""
피드 유사 검색용 FAISS 인덱스 + 매핑 관리 (옛 studio-inpose_ai-server utils/FeedFaissHelper.py와 같은 파일 형식)

    feed.index        IndexFlatIP, L2 정규화된 CLIP 벡터 (피드 이미지 1장 = 1행)
    feedMapping.json  인덱스 행과 같은 순서의 메타데이터 [{feedId, index, userId, isDelete, type, ...}]

저장 시 기존 파일은 backup/ 으로 옮기고 .tmp에 쓴 뒤 교체 (중간에 실패해도 기존 파일이 남음)
"""

import json
import os

import faiss
import numpy as np


class FeedFaissIndex:
    def __init__(self, index_path, mapping_path, dimension=768):
        self.index_path = index_path
        self.mapping_path = mapping_path
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.mapping = []
        self.keys = set()

    @staticmethod
    def key(feed_id, image_index):
        return f"{feed_id}_{image_index}"

    def exists(self, feed_id, image_index):
        return self.key(feed_id, image_index) in self.keys

    def load(self):
        if os.path.exists(self.index_path):
            index = faiss.read_index(self.index_path)
            if index.d != self.dimension:
                raise ValueError(f"인덱스 차원 불일치: 파일={index.d}, 설정={self.dimension}")
            self.index = index
        if os.path.exists(self.mapping_path):
            with open(self.mapping_path, encoding="utf-8") as f:
                self.mapping = json.load(f)
        if len(self.mapping) != self.index.ntotal:
            raise ValueError(f"인덱스({self.index.ntotal})와 매핑({len(self.mapping)}) 개수 불일치")
        self.keys = {self.key(m["feedId"], m["index"]) for m in self.mapping}

    def add(self, vector, meta):
        """meta: feedId, index 포함한 메타데이터. 이미 있으면 False"""
        k = self.key(meta["feedId"], meta["index"])
        if k in self.keys:
            return False
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if v.shape[1] != self.dimension:
            raise ValueError(f"벡터 차원 오류: 기대 {self.dimension}, 실제 {v.shape[1]}")
        faiss.normalize_L2(v)
        self.index.add(v)
        self.mapping.append(meta)
        self.keys.add(k)
        return True

    def update_meta(self, feed_id, meta):
        """같은 피드의 모든 행 메타데이터 갱신 (feedId, index는 유지)"""
        updated = 0
        for m in self.mapping:
            if int(m.get("feedId", -1)) == int(feed_id):
                m.update({k: v for k, v in meta.items() if k not in ("feedId", "index")})
                updated += 1
        return updated

    def _compact_deleted(self):
        keep = [i for i, m in enumerate(self.mapping) if not m.get("isDeleted", m.get("isDelete", False))]
        if len(keep) == len(self.mapping):
            return 0
        vectors = np.stack([self.index.reconstruct(i) for i in keep]).astype(np.float32) if keep else None
        index = faiss.IndexFlatIP(self.dimension)
        if vectors is not None:
            index.add(vectors)  # 이미 정규화된 벡터
        removed = len(self.mapping) - len(keep)
        self.index, self.mapping = index, [self.mapping[i] for i in keep]
        self.keys = {self.key(m["feedId"], m["index"]) for m in self.mapping}
        return removed

    def save(self):
        if len(self.mapping) != self.index.ntotal:
            raise ValueError(f"저장 중단: 인덱스({self.index.ntotal})와 매핑({len(self.mapping)}) 개수 불일치")
        removed = self._compact_deleted()
        backup_dir = os.path.join(os.path.dirname(self.index_path), "backup")
        os.makedirs(backup_dir, exist_ok=True)
        for path in (self.index_path, self.mapping_path):
            if os.path.exists(path):
                os.replace(path, os.path.join(backup_dir, os.path.basename(path)))
        faiss.write_index(self.index, self.index_path + ".tmp")
        os.replace(self.index_path + ".tmp", self.index_path)
        with open(self.mapping_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.mapping, f, ensure_ascii=False)
        os.replace(self.mapping_path + ".tmp", self.mapping_path)
        return removed
