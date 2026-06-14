from __future__ import annotations

import re

from .utils import is_chinese_char

CHINESE_LINE_RE = re.compile(r"^[\u4e00-\u9fff]{7}$")
SPECIAL_TOKEN_RE = re.compile(r"<[^>]+>")


def is_valid_qiyan_jueju(poem_lines: list[str]) -> bool:
    """检查输出是否恰好为四句、每句七个中文字符。"""
    if len(poem_lines) != 4:
        return False
    return all(bool(CHINESE_LINE_RE.fullmatch(line or "")) for line in poem_lines)


def is_valid_chinese_condition(condition: str, expected_len: int) -> bool:
    return len(condition) == expected_len and all(is_chinese_char(ch) for ch in condition)


def satisfies_continue_condition(poem_lines: list[str], first_line: str) -> bool:
    """检查首句续写任务中的硬约束是否满足。"""
    return is_valid_qiyan_jueju(poem_lines) and poem_lines[0] == first_line


def satisfies_acrostic_condition(poem_lines: list[str], heads: str) -> bool:
    """检查藏头诗任务中的硬约束是否满足。"""
    if not is_valid_qiyan_jueju(poem_lines) or not is_valid_chinese_condition(heads, 4):
        return False
    return all(line[0] == head for line, head in zip(poem_lines, heads))


def check_continue_condition(poem_lines: list[str], first_line: str) -> bool:
    return satisfies_continue_condition(poem_lines, first_line)


def check_acrostic_condition(poem_lines: list[str], heads: str) -> bool:
    return satisfies_acrostic_condition(poem_lines, heads)


def _chars(poem_lines: list[str]) -> list[str]:
    return [ch for line in poem_lines for ch in line]


def char_repetition_rate(poem_lines: list[str]) -> float:
    chars = [ch for ch in _chars(poem_lines) if is_chinese_char(ch)]
    if not chars:
        return 0.0
    return 1.0 - len(set(chars)) / len(chars)


def bigram_repetition_rate(poem_lines: list[str]) -> float:
    """统计相邻双字片段的重复率，数值越低通常重复越少。"""
    text = "".join(poem_lines)
    bigrams = [text[i : i + 2] for i in range(max(len(text) - 1, 0))]
    if not bigrams:
        return 0.0
    return 1.0 - len(set(bigrams)) / len(bigrams)


def unique_char_ratio(poem_lines: list[str]) -> float:
    """衡量单首生成诗内部的字符多样性。"""
    chars = [ch for ch in _chars(poem_lines) if is_chinese_char(ch)]
    if not chars:
        return 0.0
    return len(set(chars)) / len(chars)


def invalid_token_rate(poem_lines: list[str]) -> float:
    """统计生成文本中特殊 token 或非中文字符的比例。"""
    text = "".join(poem_lines)
    if not text:
        return 1.0
    total = 0
    invalid = 0
    index = 0
    while index < len(text):
        match = SPECIAL_TOKEN_RE.match(text, index)
        if match:
            total += 1
            invalid += 1
            index = match.end()
            continue
        total += 1
        if not is_chinese_char(text[index]):
            invalid += 1
        index += 1
    return invalid / max(total, 1)


def format_compliance_rate(poems: list[list[str]]) -> tuple[float, int]:
    """计算满足七言绝句格式的生成诗比例。"""
    if not poems:
        return 0.0, 0
    valid = sum(1 for poem in poems if is_valid_qiyan_jueju(poem))
    return valid / len(poems), valid
