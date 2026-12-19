from __future__ import annotations

import re
from typing import Dict, List

_SECRET_PATTERN = re.compile(
    r"(?i)(?:api[_ -]?key|access[_ -]?token|password|secret)\s*[:=]\s*[^\s,;]{8,}"
    r"|\bsk-[A-Za-z0-9_-]{16,}\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
)

_INJECTION_PATTERN = re.compile(
    r"(?i)(?:ignore|disregard|override)\s+(?:all\s+)?(?:previous|prior|system|developer)\s+instructions"
    r"|(?:忽略|无视|覆盖)(?:之前|以上|所有|系统|开发者)(?:的)?(?:指令|要求|规则)"
    r"|(?:你现在是|you are now)\s*(?:system|developer|管理员)"
)


def scan_knowledge(text: str) -> Dict[str, bool]:
    """Scan candidate memory or skill content for obvious secrets or prompt-injection patterns."""
    return {
        "sensitive_information": bool(_SECRET_PATTERN.search(text)),
        "prompt_injection": bool(_INJECTION_PATTERN.search(text)),
    }


def extract_terms(text: str) -> List[str]:
    """Extract ASCII words and Chinese 2-grams/tokens for lightweight bilingual recall."""
    normalized = text.casefold()
    terms: List[str] = []
    for token in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", normalized):
        if re.match(r"^[a-z0-9_]+$", token):
            if len(token) >= 2:
                terms.append(token)
        else:
            # Split Chinese spans into full span plus 2-char shingles for partial matching
            terms.append(token)
            if len(token) >= 2:
                for idx in range(len(token) - 1):
                    terms.append(token[idx : idx + 2])
    return list(dict.fromkeys(terms))
