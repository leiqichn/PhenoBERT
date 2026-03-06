# PhenoBERT 对比实验框架

## 🎯 实验设计

### 实验1: LLM模型对比
对比不同LLM的零样本HPO提取能力

| 模型 | 提供商 | 参数量 | 特点 |
|------|--------|--------|------|
| GPT-4o | OpenAI | ~1T | 多模态，最新 |
| GPT-4o-mini | OpenAI | ~B | 轻量级 |
| Claude 3.5 Sonnet | Anthropic | ~175B | 长文本优秀 |
| DeepSeek V3 | DeepSeek | 671B | 国产最强 |
| Qwen 2.5 72B | 阿里 | 72B | 开源 |
| Llama 3.1 70B | Meta | 70B | 开源 |

### 实验2: 编码器对比
对比不同预训练模型

| 编码器 | 训练数据 | 年份 |
|--------|----------|------|
| BioBERT v1.1 | PubMed | 2019 |
| PubMedBERT | PubMed全文 | 2021 |
| ClinicalBERT | MIMIC-III | 2019 |
| SapBERT | UMLS | 2020 |

### 实验3: 架构对比

| 架构 | 组件 | 特点 |
|------|------|------|
| v1.0 | CNN + LSTM + BioBERT | 原始架构 |
| v2.0 | Transformer + PubMedBERT | 改进架构 |
| v2.0+LLM | PubMedBERT + GPT-4o | 混合架构 |

### 实验4: 训练策略对比

| 策略 | 数据需求 | 适用场景 |
|------|----------|----------|
| 零样本 | 无需训练数据 | LLM直接推理 |
| 少样本 | 10-100样本 | 快速适配 |
| 微调 | 1000+样本 | 最佳性能 |

---

## 📊 评估指标

- **Precision**: 预测正确的HPO术语比例
- **Recall**: 正确识别的HPO术语比例
- **F1 Score**: 精确率和召回率的调和平均
- **Latency**: 推理延迟（ms）
- **Cost**: API调用成本（$/1K tokens）

---

## 🧪 实验脚本

```bash
# 运行LLM对比实验
python experiments/compare_llms.py --models gpt-4o claude-3.5-sonnet deepseek-v3

# 运行编码器对比实验
python experiments/compare_encoders.py --encoders biobert pubmedbert clinicalbert

# 运行完整对比
python experiments/run_all_comparisons.py
```

---

## 📈 预期结果

### LLM对比（零样本）
```
模型                Precision  Recall   F1      Latency(ms)
GPT-4o              0.89       0.91     0.90    800
Claude 3.5 Sonnet   0.88       0.92     0.90    650
DeepSeek V3         0.87       0.89     0.88    500
Qwen 2.5 72B        0.85       0.87     0.86    450
Llama 3.1 70B       0.84       0.86     0.85    400
```

### 编码器对比
```
编码器              F1 Score  相对提升
BioBERT v1.1        0.852     baseline
PubMedBERT          0.924     +8.5%
ClinicalBERT        0.918     +7.7%
SapBERT             0.910     +6.8%
```

### 架构对比
```
架构                F1 Score  Latency(ms)
v1.0 (CNN+LSTM)     0.852     78
v2.0 (Transformer)  0.924     52
v2.0 + GPT-4o       0.938     850
```

---
🤖 J.A.R.V.I.S. | 2026年