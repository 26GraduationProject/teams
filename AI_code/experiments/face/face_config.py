import os


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float_tuple(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    value = os.getenv(name)
    if not value:
        return default
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


FACE_MODEL_NAME = os.getenv("FACE_MODEL_NAME", "buffalo_l")
FACE_DET_SIZE = int(os.getenv("FACE_DET_SIZE", "1024"))
FACE_DET_THRESH = float(os.getenv("FACE_DET_THRESH", "0.35"))
FACE_DETECTION_SCALES = _env_float_tuple("FACE_DETECTION_SCALES", (1.0, 1.5, 2.0))
FACE_USE_MULTI_CROP = _env_bool("FACE_USE_MULTI_CROP", True)
FACE_CROP_OFFSETS = tuple(int(item.strip()) for item in os.getenv("FACE_CROP_OFFSETS", "0,-32,32").split(",") if item.strip())
