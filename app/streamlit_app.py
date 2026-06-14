from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.generation_utils import generate_acrostic, generate_continue, generate_free  # noqa: E402

from app.ui_utils import (  # noqa: E402
    MODEL_CHECKPOINTS,
    aggregate_metrics,
    cached_load_model,
    list_files,
    load_generation_config,
    read_csv_or_warn,
    read_json_or_warn,
    render_bar_chart,
    render_poem_card,
    resolve_path,
    save_frontend_samples,
    save_generation_config,
    validate_condition,
)


st.set_page_config(page_title="七言绝句生成系统", layout="wide")


def page_home() -> None:
    st.title("七言绝句生成系统")
    st.write(
        "这是一个字符级古诗生成实验展示前端，支持 GRU、LSTM、Transformer 三类模型，"
        "并提供无条件生成、首句续写、藏头诗、模型对比、采样策略对比和约束解码消融结果展示。"
    )
    st.subheader("核心功能")
    st.markdown(
        """
- 生成四句七言绝句，每句 7 个中文汉字。
- 首句续写：固定第一句，模型生成后三句。
- 藏头诗：强制四句首字满足输入条件。
- 支持 greedy、temperature、top-k 采样。
- 展示格式合规、条件满足、重复率、唯一字比例等指标。
"""
    )
    st.subheader("可用模型")
    for name, path in MODEL_CHECKPOINTS.items():
        exists = resolve_path(path).exists()
        st.write(f"- {name}: `{path}` {'可用' if exists else '缺失'}")


def generation_kwargs(strategy_name: str, temperature: float, top_k: int) -> dict:
    if strategy_name == "greedy":
        return {"strategy": "greedy", "temperature": 1.0, "top_k": None}
    if strategy_name == "temperature":
        return {"strategy": "sample", "temperature": temperature, "top_k": None}
    return {"strategy": "sample", "temperature": temperature, "top_k": top_k}


def page_generate() -> None:
    st.title("古诗生成")
    left, right = st.columns([1, 2])
    with left:
        model_name = st.selectbox("模型", list(MODEL_CHECKPOINTS.keys()), index=len(MODEL_CHECKPOINTS) - 1)
        gen_cfg = load_generation_config(model_name)
        mode_label = st.radio("生成模式", ["无条件生成", "首句续写", "藏头诗"])
        mode = {"无条件生成": "free", "首句续写": "continue", "藏头诗": "acrostic"}[mode_label]
        default_condition = gen_cfg.get("continue_condition", "春风又绿江南岸") if mode == "continue" else gen_cfg.get("acrostic_condition", "春江花月")
        condition = ""
        if mode != "free":
            condition = st.text_input("输入条件", value=default_condition, key=f"{model_name}_{mode}_condition")
        strategy_options = ["greedy", "temperature", "top-k"]
        default_strategy = gen_cfg.get("strategy", "top-k")
        if default_strategy not in strategy_options:
            default_strategy = "top-k"
        strategy_name = st.selectbox("采样策略", strategy_options, index=strategy_options.index(default_strategy), key=f"{model_name}_strategy")
        temperature = st.slider("temperature", min_value=0.1, max_value=2.0, value=float(gen_cfg.get("temperature", 1.0)), step=0.1, key=f"{model_name}_temperature")
        top_k = st.slider("top_k", min_value=1, max_value=100, value=int(gen_cfg.get("top_k", 20)), step=1, key=f"{model_name}_top_k")
        num_samples = st.slider("num_samples", min_value=1, max_value=20, value=int(gen_cfg.get("num_samples", 5)), step=1, key=f"{model_name}_num_samples")
        device_options = ["auto", "cpu", "cuda"]
        default_device = gen_cfg.get("device", "auto")
        if default_device not in device_options:
            default_device = "auto"
        device = st.selectbox("device", device_options, index=device_options.index(default_device), key=f"{model_name}_device")
        save_config_button = st.button("保存当前参数到配置")
        generate_button = st.button("生成", type="primary")

        if save_config_button:
            updated_cfg = dict(gen_cfg)
            updated_cfg.update(
                {
                    "model_name": model_name,
                    "checkpoint_path": MODEL_CHECKPOINTS[model_name],
                    "vocab_path": gen_cfg.get("vocab_path", "data/processed/vocab.json"),
                    "temperature": temperature,
                    "top_k": top_k,
                    "num_samples": num_samples,
                    "strategy": strategy_name,
                    "device": device,
                }
            )
            if mode == "continue":
                updated_cfg["continue_condition"] = condition
            elif mode == "acrostic":
                updated_cfg["acrostic_condition"] = condition
            saved_path = save_generation_config(model_name, updated_cfg)
            st.success(f"已保存配置：{saved_path}")

    with right:
        if not generate_button:
            st.info("设置参数后点击“生成”。")
            return
        ok, message = validate_condition(mode, condition)
        if not ok:
            st.error(message)
            return
        checkpoint = resolve_path(MODEL_CHECKPOINTS[model_name])
        if not checkpoint.exists():
            st.warning(f"checkpoint 不存在：{checkpoint}")
            return
        model, vocab, torch_device, model_type, _ = cached_load_model(model_name, device)
        kwargs = generation_kwargs(strategy_name, temperature, top_k)
        st.write(f"已加载：**{model_name}** / `{model_type}` / `{torch_device}`")

        poems: list[list[str]] = []
        records: list[dict] = []
        progress = st.progress(0)
        for i in range(num_samples):
            if mode == "continue":
                poem = generate_continue(model, vocab, torch_device, condition, **kwargs)
            elif mode == "acrostic":
                poem = generate_acrostic(model, vocab, torch_device, condition, **kwargs)
            else:
                poem = generate_free(model, vocab, torch_device, **kwargs)
            poems.append(poem)
            metrics = aggregate_metrics([poem], mode, condition)
            records.append(
                {
                    "index": i + 1,
                    "model": model_name,
                    "mode": mode,
                    "condition": condition,
                    "strategy": strategy_name,
                    "temperature": temperature,
                    "top_k": None if strategy_name == "temperature" or strategy_name == "greedy" else top_k,
                    "poem": poem,
                    "format_valid": metrics["format_compliance_rate"] == 1.0,
                    "condition_satisfied": metrics["condition_success_rate"] == 1.0,
                    "repetition_rate": metrics["avg_repetition_rate"],
                    "unique_char_ratio": metrics["avg_unique_char_ratio"],
                }
            )
            progress.progress((i + 1) / num_samples)

        summary = aggregate_metrics(poems, mode, condition)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("格式合规率", f"{summary['format_compliance_rate']:.2%}")
        c2.metric("条件成功率", f"{summary['condition_success_rate']:.2%}")
        c3.metric("平均重复率", f"{summary['avg_repetition_rate']:.3f}")
        c4.metric("平均唯一字比例", f"{summary['avg_unique_char_ratio']:.3f}")
        txt_path, json_path = save_frontend_samples(records, model_name, mode)
        st.success(f"已保存样例到：{txt_path.name} / {json_path.name}")
        for idx, poem in enumerate(poems, 1):
            render_poem_card(poem, idx, mode, condition)


def page_model_compare() -> None:
    st.title("模型对比")
    df = read_csv_or_warn("outputs/metrics/model_compare.csv")
    if df is not None:
        st.dataframe(df, use_container_width=True)
        st.subheader("关键指标")
        render_bar_chart(df, ["test_ppl", "repetition_rate", "unique_char_ratio"], "model")

    st.subheader("Transformer 参数对比")
    hparam_df = read_csv_or_warn("outputs/metrics/transformer_hparam_results.csv")
    if hparam_df is not None:
        st.dataframe(hparam_df, use_container_width=True)
        render_bar_chart(hparam_df, ["best_valid_ppl"], "experiment_name")


def page_sampling_compare() -> None:
    st.title("Transformer 采样实验")
    df = read_csv_or_warn("outputs/metrics/transformer_sampling_compare.csv")
    if df is None:
        return
    st.dataframe(df, use_container_width=True)
    st.subheader("生成质量指标")
    render_bar_chart(
        df,
        ["free_format_compliance_rate", "repetition_rate", "unique_char_ratio"],
        "strategy",
    )
    st.subheader("条件生成成功率")
    render_bar_chart(df, ["continue_success_rate", "acrostic_success_rate"], "strategy")


def page_constraint_ablation() -> None:
    st.title("约束解码消融")
    df = read_csv_or_warn("outputs/metrics/constraint_ablation.csv")
    if df is None:
        return
    st.dataframe(df, use_container_width=True)
    st.subheader("约束效果")
    render_bar_chart(
        df,
        ["format_compliance_rate", "continue_success_rate", "acrostic_success_rate", "invalid_token_rate"],
        "variant",
    )


def page_curves_and_samples() -> None:
    st.title("训练曲线与样例")
    st.subheader("训练曲线")
    figures = list_files("outputs/figures", "*.png")
    if not figures:
        st.warning("未找到 loss 曲线图片：outputs/figures/*.png")
    else:
        cols = st.columns(2)
        for idx, path in enumerate(figures):
            with cols[idx % 2]:
                st.image(str(path), caption=path.name, use_container_width=True)

    st.subheader("样例 JSON")
    sample_files = list_files("outputs/samples", "*.json")
    if not sample_files:
        st.warning("未找到样例 JSON：outputs/samples/*.json")
        return
    selected = st.selectbox("选择样例文件", sample_files, format_func=lambda path: path.name)
    data = read_json_or_warn(selected)
    if data is not None:
        st.json(data)


PAGES = {
    "首页": page_home,
    "古诗生成": page_generate,
    "模型对比": page_model_compare,
    "Transformer 采样实验": page_sampling_compare,
    "约束解码消融": page_constraint_ablation,
    "训练曲线与样例": page_curves_and_samples,
}


def main() -> None:
    page_name = st.sidebar.radio("页面导航", list(PAGES.keys()))
    PAGES[page_name]()


if __name__ == "__main__":
    main()
