# 七言绝句生成系统

本项目实现字符级古诗生成实验流程：数据下载、七言绝句筛选、词表构建、GRU baseline、首句续写、藏头诗、PPL 评测、格式合规率评测，以及第三阶段的 LSTM、Transformer、采样策略和约束解码实验。

## 环境安装

建议使用 Python 3.10+。如需使用 NVIDIA GPU，请安装 CUDA 版 PyTorch。

```bash
cd poetry_generation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

数据集页面：

```text
https://dicalab-scu.github.io/nlp/post/ancient-poems-dataset/
```

自动下载：

```bash
python src/download_data.py
```

如果自动下载失败，请手动下载 `chinese_poem.txt` 并放到：

```text
data/raw/chinese_poem.txt
```

## 基础流程

```bash
python src/preprocess.py --config configs/preprocess.json
python src/train_gru.py --config configs/train_gru.json
python src/evaluate.py --config configs/evaluate_gru.json
python src/generate.py --config configs/generate_transformer.json
```

主要输出：

```text
data/processed/qiyan_jueju.json
data/processed/train.json
data/processed/valid.json
data/processed/test.json
data/processed/vocab.json
checkpoints/gru_best.pt
outputs/metrics/gru_metrics.json
outputs/samples/gru_samples.txt
```

## 第二阶段生成

首句续写：

```bash
python src/generate.py --config configs/generate_continue_transformer.json
```

`condition` 必须是 7 个中文汉字。输出第一句严格等于输入，模型生成后 3 句。

藏头诗：

```bash
python src/generate.py --config configs/generate_acrostic_transformer.json
```

`condition` 必须是 4 个中文汉字。四句首字分别强制等于这 4 个字。

输出：

```text
outputs/samples/continue_samples.txt
outputs/samples/continue_samples.json
outputs/samples/acrostic_samples.txt
outputs/samples/acrostic_samples.json
outputs/samples/transformer_samples.txt
outputs/samples/continue_transformer_samples.txt
outputs/samples/continue_transformer_samples.json
outputs/samples/acrostic_transformer_samples.txt
outputs/samples/acrostic_transformer_samples.json
```

## 第三阶段实验

### 1. LSTM Baseline

```bash
python src/train_lstm.py --config configs/train_lstm.json
```

输出：

```text
checkpoints/lstm_best.pt
outputs/logs/train_lstm_log.csv
outputs/figures/lstm_loss_curve.png
```

### 2. Transformer Decoder

一次训练第三阶段所需模型：

```bash
python src/train_required_models.py --config configs/train_required_models.json
```

该脚本默认依次检查/训练 GRU、LSTM、Transformer Small、Transformer Base、Transformer Deep。若目标 checkpoint 已存在，会自动跳过；如需强制重训，添加：

```bash
python src/train_required_models.py --config configs/train_required_models.json --force
```

三组超参：

```bash
python src/train_transformer.py --config configs/train_transformer_small.json
python src/train_transformer.py --config configs/train_transformer_base.json
python src/train_transformer.py --config configs/train_transformer_deep.json
```

输出：

```text
checkpoints/transformer_small_best.pt
checkpoints/transformer_base_best.pt
checkpoints/transformer_deep_best.pt
outputs/logs/train_transformer_small_log.csv
outputs/logs/train_transformer_base_log.csv
outputs/logs/train_transformer_deep_log.csv
outputs/figures/transformer_small_loss_curve.png
outputs/figures/transformer_base_loss_curve.png
outputs/figures/transformer_deep_loss_curve.png
outputs/metrics/transformer_hparam_results.csv
```

模型结构是字符级自回归语言模型：token embedding、positional embedding、causal mask、Transformer Encoder 作为 decoder-only 语言模型主体、Linear 输出层。训练目标与 GRU 一致，都是 next-token prediction，loss 忽略 `<PAD>`。

### 3. 模型对比

比较：

```text
GRU-best
LSTM-best
Transformer-best
```

`Transformer-best` 默认使用 `outputs/metrics/transformer_hparam_results.csv` 中验证 PPL 最低的 checkpoint。当前配置指向 `checkpoints/transformer_deep_best.pt`。

单独评测 LSTM 和 Transformer Deep：

```bash
python src/evaluate.py --config configs/evaluate_lstm.json
python src/evaluate.py --config configs/evaluate_transformer_deep.json
```

输出：

```text
outputs/metrics/lstm_metrics.json
outputs/metrics/transformer_deep_metrics.json
```

运行：

```bash
python src/experiment_model_compare.py --config configs/experiment_model_compare.json
```

默认使用：

```text
temperature=1.0
top_k=20
num_samples=100
```

输出：

```text
outputs/metrics/model_compare.csv
outputs/samples/model_compare_samples.json
```

### 4. Transformer 采样策略对比

运行：

```bash
python src/experiment_sampling_transformer.py --config configs/experiment_sampling_transformer.json
```

默认对比：

```text
greedy
temperature=0.7
temperature=1.0
temperature=1.3
top_k=5
top_k=20
top_k=50
```

每组生成 100 首，并测试无条件生成、首句续写、藏头诗。

输出：

```text
outputs/metrics/transformer_sampling_compare.csv
outputs/samples/transformer_sampling_samples.json
```

### 5. 约束解码消融

运行：

```bash
python src/experiment_constraint_ablation.py --config configs/experiment_constraint_ablation.json
```

默认比较：

```text
C1 无约束解码
C2 长度约束：强制 28 字，每 7 字一句
C3 条件约束：首句固定 / 藏头首字强制
C4 条件约束 + 非法字符过滤
```

输出：

```text
outputs/metrics/constraint_ablation.csv
outputs/samples/constraint_ablation_samples.json
```

## 指标说明

- `test_ppl`：测试集困惑度，等于 `exp(test_loss)`。
- `format_compliance_rate`：四句七言、每句 7 个中文汉字的比例。
- `continue_success_rate`：首句续写中第一句严格等于输入条件的比例。
- `acrostic_success_rate`：藏头诗四句首字满足输入条件的比例。
- `repetition_rate`：默认使用 bigram 重复率，越高说明重复片段越多。
- `unique_char_ratio`：生成诗中不重复中文字符占比。
- `invalid_token_rate`：特殊 token、非中文字符等非法内容占比。

## VS Code 调试

## Streamlit 前端

运行：

```bash
streamlit run app/streamlit_app.py
```

前端页面包含：

- 首页
- 古诗生成
- 模型对比
- Transformer 采样实验
- 约束解码消融
- 训练曲线与样例

如果某些实验结果文件还没有生成，页面会提示缺失文件，不会影响其他页面使用。

古诗生成页的默认生成参数来自：

```text
configs/generate_gru.json
configs/generate_lstm.json
configs/generate_transformer_small.json
configs/generate_transformer_base.json
configs/generate_transformer.json
```

前端可以临时修改 `condition`、`temperature`、`top_k`、`num_samples`、`device` 和采样策略；点击“保存当前参数到配置”后，会写回对应模型的 generate 配置文件。前端生成结果会自动保存到：

```text
outputs/samples/streamlit_*_samples.txt
outputs/samples/streamlit_*_samples.json
```

打开 `poetry_generation` 文件夹，在“运行和调试”中选择：

- Download Data
- Preprocess Data
- Train GRU
- Train LSTM
- Train Transformer Small
- Train Transformer Base
- Train Transformer Deep
- Train Required Models
- Evaluate GRU
- Evaluate LSTM
- Evaluate Transformer Deep
- Generate Transformer Samples
- Generate Continue Transformer
- Generate Acrostic Transformer
- Experiment Model Compare
- Experiment Transformer Sampling
- Experiment Constraint Ablation
- Full Pipeline Check

## 编码格式

特殊 token 包括 `<PAD>`、`<BOS>`、`<EOS>`、`<UNK>`、`<SEP>`。一首诗编码为：

```text
<BOS> 第一句 <SEP> 第二句 <SEP> 第三句 <SEP> 第四句 <EOS>
```

训练输入是编码序列去掉最后一个 token，训练目标是编码序列去掉第一个 token。
