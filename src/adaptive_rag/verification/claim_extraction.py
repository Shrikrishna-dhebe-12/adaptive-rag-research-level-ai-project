import re


def extract_claims(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s+[•*-]\s+", normalized)
    claims = []
    for part in parts:
        claim = part.strip(" \t\r\n-•*")
        if len(claim.split()) >= 2:
            claims.append(claim)
    return claims
