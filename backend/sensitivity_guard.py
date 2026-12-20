"""Sensitivity & Privacy Guard for Human-in-the-loop (HITL) memory governance.

Identifies candidate long-term memories containing PII, credentials, financial,
medical, or explicit address information so they pause for user confirmation
via LangGraph `interrupt()` before persisting to PostgreSQL & Qdrant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SensitivityResult:
    is_sensitive: bool
    sensitivity_type: str = "none"
    reason: str = ""


_REGEX_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "credential",
        "包含疑似 API Key、令牌或密码等凭证信息",
        re.compile(
            r"(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|(?:密码|口令|验证码|password|passwd|secret|token)\s*[:：是为]?\s*\S{4,})",
            re.IGNORECASE,
        ),
    ),
    (
        "national_id",
        "包含疑似身份证号等法定证件号码",
        re.compile(r"\b\d{17}[\dXx]\b"),
    ),
    (
        "bank_card",
        "包含疑似银行卡号或财务账号信息",
        re.compile(r"(?:卡号|银行卡|支付宝|信用卡|账号).{0,6}\d{12,19}|\b\d{16,19}\b"),
    ),
    (
        "phone",
        "包含疑似手机号码",
        re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    ),
    (
        "email",
        "包含个人电子邮箱地址",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    (
        "address",
        "包含详细家庭或居住地址信息",
        re.compile(r"(?:住在|家住|地址[是：:]?|收货地址).{0,20}(?:路|街|巷|号|弄|室|栋|单元|小区)"),
    ),
    (
        "health_finance",
        "包含个人健康病史、薪资或负债等敏感隐私信息",
        re.compile(
            r"(?:抑郁症|确诊|吃药|病历|体检异常|医院诊断|月薪|年薪|工资\s*\d+|存款\s*\d+|负债\s*\d+|欠款)"
        ),
    ),
]


def detect_sensitivity(content: str, llm_flagged: bool = False, llm_reason: str = "") -> SensitivityResult:
    """Evaluate whether a candidate memory requires user confirmation before storage."""
    text = (content or "").strip()
    if not text:
        return SensitivityResult(is_sensitive=False)

    for stype, reason, pattern in _REGEX_RULES:
        if pattern.search(text):
            return SensitivityResult(
                is_sensitive=True,
                sensitivity_type=stype,
                reason=reason,
            )

    if llm_flagged:
        return SensitivityResult(
            is_sensitive=True,
            sensitivity_type="privacy",
            reason=llm_reason.strip() or "LLM 判定该记忆涉及用户敏感隐私，需人工确认后持久化",
        )

    return SensitivityResult(is_sensitive=False)
