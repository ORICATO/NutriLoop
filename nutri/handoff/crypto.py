"""AES-GCM envelopes interoperable with the standard Web Crypto API."""

import base64
import json
import re
import secrets
import sys

from scripts.assets import HOME

# The transfer dependency is isolated from all four runtime environments.
if (HOME / "m2/crypto").is_dir():
    sys.path.append(str(HOME / "m2/crypto"))
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PACK = b"NLPK02"
RETURN = b"NLRT02"
HEADER_AAD = b"NutriLoop/M2/header-v2"
RESULT_AAD = b"NutriLoop/M2/result-v2"


def secret_key():
    return secrets.token_urlsafe(32)


def raw_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", key):
        raise ValueError("成员口令格式不符")
    raw = base64.urlsafe_b64decode(key + "=")
    if base64.urlsafe_b64encode(raw).decode().rstrip("=") != key:
        raise ValueError("无效口令编码")
    return raw


def seal(key, payload, aad):
    nonce = secrets.token_bytes(12)
    return nonce + AESGCM(raw_key(key)).encrypt(nonce, payload, aad)


def unseal(key, blob, aad):
    if len(blob) < 28:
        raise ValueError("数据不完整")
    try:
        return AESGCM(raw_key(key)).decrypt(blob[:12], blob[12:], aad)
    except InvalidTag:
        raise ValueError("口令不符或文件已被改动") from None


def write_return(key, doc):
    return (
        RETURN
        + doc["actor"].encode("ascii")
        + seal(key, json.dumps(doc, ensure_ascii=False).encode(), RESULT_AAD)
    )


def read_return(key, data):
    if (
        not data.startswith(RETURN)
        or len(data) > 12 * 1024 * 1024
        or data[6:8] not in {b"02", b"03"}
    ):
        raise ValueError("未知回传文件")
    result = json.loads(unseal(key, data[8:], RESULT_AAD))
    if result["actor"].encode("ascii") != data[6:8]:
        raise ValueError("回传成员不一致")
    return result
