from __future__ import annotations

import re

from .utils import is_chinese_char

CHINESE_LINE_RE = re.compile(r"^[\u4e00-\u9fff]{7}$")


def is_valid_qiyan_jueju(poem_lines: list[str]) -> bool:
    if len(poem_lines) != 4:
        return False
    return all(bool(CHINESE_LINE_RE.fullmatch(line or "")) for line in poem_lines)


def is_valid_chinese_condition(condition: str, expected_len: int) -> bool:
    return len(condition) == expected_len and all(is_chinese_char(ch) for ch in condition)


def satisfies_continue_condition(poem_lines: list[str], first_line: str) -> bool:
    return is_valid_qiyan_jueju(poem_lines) and poem_lines[0] == first_line


def satisfies_acrostic_condition(poem_lines: list[str], heads: str) -> bool:
    if not is_valid_qiyan_jueju(poem_lines) or not is_valid_chinese_condition(heads, 4):
        return False
    return all(line[0] == head for line, head in zip(poem_lines, heads))


def format_compliance_rate(poems: list[list[str]]) -> tuple[float, int]:
    if not poems:
        return 0.0, 0
    valid = sum(1 for poem in poems if is_valid_qiyan_jueju(poem))
    return valid / len(poems), valid
