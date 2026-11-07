import cv2
import faiss
import numpy as np


def _select_best_face(faces, min_det_score: float):
    best_face = None
    best_score = -1.0

    for face in faces:
        det_score = float(getattr(face, "det_score", 1.0))
        if det_score < min_det_score:
            continue

        x1, y1, x2, y2 = face.bbox.astype(float)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = area * det_score
        if score > best_score:
            best_score = score
            best_face = face

    return best_face


def _detect_best(img_bgr: np.ndarray, face_app, min_det_score: float):
    faces = face_app.get(img_bgr, max_num=0)
    if not faces:
        return None

    face = _select_best_face(faces, min_det_score)
    if face is None:
        return None

    emb = face.embedding.astype(np.float32)
    return emb, face.bbox.astype(int), img_bgr


def _detect_with_scale_fallback(
    img_bgr: np.ndarray,
    face_app,
    detection_scales: tuple[float, ...],
    min_det_score: float,
):
    for scale in detection_scales:
        if scale <= 0:
            continue

        if scale == 1.0:
            scaled = img_bgr
        else:
            scaled = cv2.resize(
                img_bgr,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )

        detected = _detect_best(scaled, face_app, min_det_score)
        if detected is not None:
            return detected

    return None


def extract_face_embedding(
    img_bgr: np.ndarray,
    face_app,
    use_multi_crop: bool = False,
    crop_offsets: tuple[int, ...] = (0, -32, 32),
    detection_scales: tuple[float, ...] = (1.0,),
    min_det_score: float = 0.0,
) -> np.ndarray | None:
    base = _detect_with_scale_fallback(img_bgr, face_app, detection_scales, min_det_score)
    if base is None:
        return None

    base_emb, bbox, detected_img = base
    if not use_multi_crop:
        faiss.normalize_L2(base_emb.reshape(1, -1))
        return base_emb

    x1, _, x2, _ = bbox
    vecs = [base_emb]

    for dx in crop_offsets[1:]:
        sub_img = detected_img[:, max(0, x1 + dx):min(detected_img.shape[1], x2 + dx)]
        if sub_img.size == 0:
            continue

        detected = _detect_with_scale_fallback(sub_img, face_app, (1.0,), min_det_score)
        if detected is not None:
            vecs.append(detected[0])

    emb = np.mean(vecs, axis=0).astype(np.float32)
    faiss.normalize_L2(emb.reshape(1, -1))
    return emb
