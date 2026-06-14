from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.metrics import (  # noqa: E402
    bigram_repetition_rate,
    check_acrostic_condition,
    check_continue_condition,
    format_compliance_rate,
    is_valid_chinese_condition,
    is_valid_qiyan_jueju,
    unique_char_ratio,
)
from src.model_factory import load_checkpoint_model  # noqa: E402

VOCAB_PATH = "data/processed/vocab.json"
MODEL_CHECKPOINTS = {
    "GRU-best": "checkpoints/gru_best.pt",
    "LSTM-best": "checkpoints/lstm_best.pt",
    "Transformer-small": "checkpoints/transformer_small_best.pt",
    "Transformer-base": "checkpoints/transformer_base_best.pt",
    "Transformer-best": "checkpoints/transformer_deep_best.pt",
}
MODEL_GENERATE_CONFIGS = {
    "GRU-best": "configs/generate_gru.json",
    "LSTM-best": "configs/generate_lstm.json",
    "Transformer-small": "configs/generate_transformer_small.json",
    "Transformer-base": "configs/generate_transformer_base.json",
    "Transformer-best": "configs/generate_transformer.json",
}


def resolve_path(path: str | Path) -> Path:
    """将前端使用的相对路径解析到项目根目录。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@st.cache_resource(show_spinner="正在加载模型...")
def cached_load_model(model_name: str, device: str = "auto"):
    """缓存模型加载结果，避免 Streamlit 每次交互都重新读 checkpoint。"""
    checkpoint_path = MODEL_CHECKPOINTS[model_name]
    return load_checkpoint_model(checkpoint_path, VOCAB_PATH, device)


def read_csv_or_warn(path: str | Path) -> pd.DataFrame | None:
    """读取 CSV；如果文件缺失或解析失败，在前端展示提示。"""
    full_path = resolve_path(path)
    if not full_path.exists():
        st.warning(f"文件不存在：{full_path}")
        return None
    try:
        return pd.read_csv(full_path)
    except Exception as exc:
        st.warning(f"读取 CSV 失败：{full_path}；{exc}")
        return None


def read_json_or_warn(path: str | Path) -> Any | None:
    """读取 JSON；如果文件缺失或解析失败，在前端展示提示。"""
    full_path = resolve_path(path)
    if not full_path.exists():
        st.warning(f"文件不存在：{full_path}")
        return None
    try:
        return json.loads(full_path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.warning(f"读取 JSON 失败：{full_path}；{exc}")
        return None


def load_generation_config(model_name: str) -> dict[str, Any]:
    """读取指定模型对应的生成配置。"""
    config_path = MODEL_GENERATE_CONFIGS[model_name]
    full_path = resolve_path(config_path)
    if not full_path.exists():
        st.warning(f"生成配置不存在：{full_path}")
        return {}
    try:
        return json.loads(full_path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.warning(f"读取生成配置失败：{full_path}；{exc}")
        return {}


def save_generation_config(model_name: str, config: dict[str, Any]) -> Path:
    """将前端修改后的生成参数写回配置文件。"""
    config_path = resolve_path(MODEL_GENERATE_CONFIGS[model_name])
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config_path


def save_frontend_samples(records: list[dict[str, Any]], model_name: str, mode: str) -> tuple[Path, Path]:
    """保存前端生成结果，便于后续报告引用或复查。"""
    safe_model = model_name.lower().replace("-", "_")
    stem = f"streamlit_{safe_model}_{mode}_samples"
    txt_path = resolve_path(f"outputs/samples/{stem}.txt")
    json_path = resolve_path(f"outputs/samples/{stem}.json")
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with txt_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(f"#{record['index']}\n")
            f.write(f"model: {record['model']}\n")
            f.write(f"mode: {record['mode']}\n")
            f.write(f"condition: {record['condition']}\n")
            f.write(f"strategy: {record['strategy']}\n")
            f.write(f"temperature: {record['temperature']}\n")
            f.write(f"top_k: {record['top_k']}\n")
            f.write(f"format_valid: {record['format_valid']}\n")
            f.write(f"condition_satisfied: {record['condition_satisfied']}\n")
            f.write("\n".join(record["poem"]))
            f.write("\n\n")
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return txt_path, json_path


def list_files(folder: str | Path, pattern: str) -> list[Path]:
    full_folder = resolve_path(folder)
    if not full_folder.exists():
        return []
    return sorted(full_folder.glob(pattern))


def validate_condition(mode: str, condition: str) -> tuple[bool, str]:
    """校验首句续写和藏头诗的输入条件长度。"""
    if mode == "continue":
        if not is_valid_chinese_condition(condition, 7):
            return False, "首句续写条件必须是 7 个中文汉字。"
    if mode == "acrostic":
        if not is_valid_chinese_condition(condition, 4):
            return False, "藏头诗条件必须是 4 个中文汉字。"
    return True, ""


def poem_metrics(poem: list[str], mode: str, condition: str) -> dict[str, Any]:
    """计算单首诗在当前模式下的格式、条件和多样性指标。"""
    if mode == "continue":
        condition_ok = check_continue_condition(poem, condition)
    elif mode == "acrostic":
        condition_ok = check_acrostic_condition(poem, condition)
    else:
        condition_ok = True
    return {
        "format_valid": is_valid_qiyan_jueju(poem),
        "condition_satisfied": condition_ok,
        "repetition_rate": bigram_repetition_rate(poem),
        "unique_char_ratio": unique_char_ratio(poem),
    }


def aggregate_metrics(poems: list[list[str]], mode: str, condition: str) -> dict[str, Any]:
    """汇总多首生成诗的平均指标。"""
    if not poems:
        return {
            "format_compliance_rate": 0.0,
            "condition_success_rate": 0.0,
            "avg_repetition_rate": 0.0,
            "avg_unique_char_ratio": 0.0,
        }
    format_rate, _ = format_compliance_rate(poems)
    per_poem = [poem_metrics(poem, mode, condition) for poem in poems]
    return {
        "format_compliance_rate": format_rate,
        "condition_success_rate": sum(item["condition_satisfied"] for item in per_poem) / len(per_poem),
        "avg_repetition_rate": sum(item["repetition_rate"] for item in per_poem) / len(per_poem),
        "avg_unique_char_ratio": sum(item["unique_char_ratio"] for item in per_poem) / len(per_poem),
    }


def render_poem_card(poem: list[str], index: int, mode: str, condition: str) -> None:
    """在 Streamlit 中渲染一首诗及其自动评测指标。"""
    metrics = poem_metrics(poem, mode, condition)
    with st.container(border=True):
        st.markdown(f"**结果 {index}**")
        st.code("\n".join(poem), language="text")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("格式合规", "是" if metrics["format_valid"] else "否")
        col2.metric("条件满足", "是" if metrics["condition_satisfied"] else "否")
        col3.metric("重复率", f"{metrics['repetition_rate']:.3f}")
        col4.metric("唯一字比例", f"{metrics['unique_char_ratio']:.3f}")


def render_bar_chart(df: pd.DataFrame, columns: list[str], label_col: str) -> None:
    """根据指定指标列绘制柱状图。"""
    missing = [col for col in [label_col, *columns] if col not in df.columns]
    if missing:
        st.warning(f"缺少列：{', '.join(missing)}")
        return
    chart_df = df[[label_col, *columns]].set_index(label_col)
    st.bar_chart(chart_df)
