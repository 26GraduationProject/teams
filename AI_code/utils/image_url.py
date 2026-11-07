"""
이미지 접근 주소 변환: S3 원본 주소(origin) → CloudFront 주소(replace)

이미지 주소는 프로그램에 들어오는 즉시(DB 조회 직후, 파일 로드 직후, API 요청 입구) cdn_url()로 변환해
변수에 담고, 이후 다운로드 코드는 받은 주소를 그대로 쓴다. (이미 CloudFront 주소면 그대로 반환)

    https://s3-inpose.s3.ap-northeast-2.amazonaws.com/app/feed/xxx.png
    → https://dh0a0n5mb7a83.cloudfront.net/kr/app/feed/xxx.png
"""

ORIGIN_REPLACEMENTS = [
    ("https://inpose.s3.ap-northeast-2.amazonaws.com/", "https://d1t66gkt6s8pss.cloudfront.net/kr/"),
    ("https://s3-inpose.s3.ap-northeast-2.amazonaws.com/", "https://dh0a0n5mb7a83.cloudfront.net/kr/"),
    ("https://s3-inpose-us-east-1.s3.amazonaws.com/", "https://dh0a0n5mb7a83.cloudfront.net/us/"),
    ("https://s3-inpose-us-east-1.s3.us-east-1.amazonaws.com/", "https://dh0a0n5mb7a83.cloudfront.net/us/"),
]


def cdn_url(url: str) -> str:
    """원본 S3 주소면 CloudFront 주소로 바꾸고, 해당 없으면(문자열이 아닌 값 포함) 그대로 반환"""
    if not isinstance(url, str):
        return url
    for origin, replace in ORIGIN_REPLACEMENTS:
        if url.startswith(origin):
            return replace + url[len(origin):]
    return url


def cdn_images(images):
    """feed.image(JSON 배열) 항목 전체를 CloudFront 주소로 변환
    항목 형태: "https://..." 문자열 또는 {"image": "https://...", "ratio": ...} (DB 대부분이 이 형태)"""
    out = []
    for item in images or []:
        if isinstance(item, dict) and isinstance(item.get("image"), str):
            item = {**item, "image": cdn_url(item["image"])}
        else:
            item = cdn_url(item)
        out.append(item)
    return out
