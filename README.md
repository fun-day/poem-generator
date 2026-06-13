# 七言绝句生成系统 GRU Baseline

本项目实现七言绝句生成的基础流程：数据准备、七言绝句筛选、字符级词表、GRU 语言模型训练、样例生成、测试集 PPL 和格式合规率评测。

第二阶段已在现有 GRU baseline 上增加约束解码能力：

- 首句续写：输入 7 个中文汉字，第一句严格保留输入，模型只生成后 3 句。
- 藏头诗：输入 4 个中文汉字，四句首字分别强制等于输入字符。
- 统一格式检查：`is_valid_qiyan_jueju(poem_lines)` 检查 4 句、每句 7 个中文汉字、无特殊 token、无空行、无非中文字符。
- 生成配置支持 `mode`、`condition`、`temperature`、`top_k`、`num_samples`。

## 目录结构

```text
poetry_generation/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── checkpoints/
├── outputs/
│   ├── logs/
│   ├── figures/
│   ├── samples/
│   └── metrics/
├── src/
├── .vscode/
├── requirements.txt
├── README.md
└── main_check.py
```

## 环境安装

建议使用 Python 3.10+。

```bash
cd poetry_generation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果使用 CUDA 版本 PyTorch，请按 PyTorch 官网命令安装对应版本。

## 基础流程

```bash
python src/preprocess.py --config configs/preprocess.json
python src/train_gru.py --config configs/train_gru.json
python src/evaluate.py --config configs/evaluate_gru.json
python src/generate.py --config configs/generate_gru.json
python main_check.py
```

预处理生成：

```text
data/processed/qiyan_jueju.json
data/processed/train.json
data/processed/valid.json
data/processed/test.json
data/processed/vocab.json
data/processed/meta.json
```

训练生成：

```text
checkpoints/gru_best.pt
outputs/logs/train_gru_log.csv
outputs/figures/gru_loss_curve.png
```

评测和普通生成生成：

```text
outputs/samples/gru_samples.txt
outputs/metrics/gru_metrics.json
```

## 第二阶段生成

首句续写：

```bash
python src/generate.py --config configs/generate_continue_gru.json
```

默认输入条件是：

```text
春风又绿江南岸
```

输出文件：

```text
outputs/samples/continue_samples.txt
outputs/samples/continue_samples.json
```

藏头诗：

```bash
python src/generate.py --config configs/generate_acrostic_gru.json
```

默认输入条件是：

```text
春江花月
```

输出文件：

```text
outputs/samples/acrostic_samples.txt
outputs/samples/acrostic_samples.json
```

每组样例都会保存：

- 输入条件
- 生成结果
- 是否格式合规
- 条件是否满足
- 使用的 `temperature` 和 `top_k`

## 配置说明

首句续写配置示例：

```json
{
  "mode": "continue",
  "condition": "春风又绿江南岸",
  "checkpoint_path": "checkpoints/gru_best.pt",
  "vocab_path": "data/processed/vocab.json",
  "output_txt_path": "outputs/samples/continue_samples.txt",
  "output_json_path": "outputs/samples/continue_samples.json",
  "num_samples": 5,
  "temperature": 1.0,
  "top_k": 20,
  "device": "auto"
}
```

藏头诗配置示例：

```json
{
  "mode": "acrostic",
  "condition": "春江花月",
  "checkpoint_path": "checkpoints/gru_best.pt",
  "vocab_path": "data/processed/vocab.json",
  "output_txt_path": "outputs/samples/acrostic_samples.txt",
  "output_json_path": "outputs/samples/acrostic_samples.json",
  "num_samples": 5,
  "temperature": 1.0,
  "top_k": 20,
  "device": "auto"
}
```

## VS Code 调试

打开 `poetry_generation` 文件夹，在“运行和调试”中选择：

- Download Data
- Preprocess Data
- Train GRU
- Evaluate GRU
- Generate GRU Samples
- Generate Continue GRU
- Generate Acrostic GRU
- Full Pipeline Check

## 模型说明

特殊 token 包括 `<PAD>`、`<BOS>`、`<EOS>`、`<UNK>`、`<SEP>`。一首诗编码为：

```text
<BOS> 第一句 <SEP> 第二句 <SEP> 第三句 <SEP> 第四句 <EOS>
```

训练目标是字符级 next-token prediction，loss 忽略 `<PAD>`。
