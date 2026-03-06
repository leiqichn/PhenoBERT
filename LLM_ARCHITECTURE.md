# PhenoBERT v2.0 - 支持最新大模型架构

## 🤖 支持的大模型

### OpenAI
- **GPT-4o** (推荐) - 最新多模态模型
- **GPT-4o-mini** - 轻量级版本
- **o1-preview** - 推理增强模型
- **o1-mini** - 快速推理版本

### Anthropic
- **Claude 3.5 Sonnet** (推荐) - 最新版本
- **Claude 3.5 Haiku** - 快速版本
- **Claude 3 Opus** - 最强性能

### Meta
- **Llama 3.1 405B** - 开源最强
- **Llama 3.1 70B** - 平衡版本
- **Llama 3.2 11B** - 轻量多模态

### Google
- **Gemini 1.5 Pro** - 最新版本
- **Gemini 1.5 Flash** - 快速版本

### DeepSeek
- **DeepSeek V3** - 国产最强
- **DeepSeek R1** - 推理模型

### Qwen
- **Qwen 2.5 72B** - 通义千问
- **Qwen 2.5 32B** - 轻量版本

## 🏗️ 架构设计

```
输入文本
    ↓
┌─────────────────────────────────────┐
│  NER模块 (Stanza)                   │
│  提取医学术语短语                    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  编码器模块                          │
│  ┌─────────────┐  ┌──────────────┐ │
│  │ PubMedBERT │  │ ClinicalBERT │ │
│  └─────────────┘  └──────────────┘ │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  层次分类器                          │
│  L1分类 → 细粒度分类                 │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  短语匹配器 (Cross-Encoder)          │
│  候选短语 vs HPO术语                 │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  LLM增强模块 (可选)                  │
│  ┌───────┐ ┌────────┐ ┌──────────┐ │
│  │ GPT-4o│ │Claude 3.5│ │DeepSeek│ │
│  └───────┘ └────────┘ └──────────┘ │
│  零样本提取 + 置信度评估              │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  集成决策                            │
│  score = 0.5×BERT + 0.3×LLM + 0.2×Dict│
└─────────────────────────────────────┘
    ↓
输出: HPO术语列表
```

## 📊 模型对比实验设计

| 实验 | 模型 | 用途 |
|------|------|------|
| Exp 1 | PubMedBERT vs BioBERT | 编码器对比 |
| Exp 2 | GPT-4o vs Claude 3.5 vs DeepSeek | LLM对比 |
| Exp 3 | BERT vs LLM vs 集成 | 架构对比 |
| Exp 4 | 零样本 vs 微调 | 训练策略对比 |

## 🚀 使用方法

```python
from models.core.model import LLMHPOExtractor

# 使用GPT-4o
extractor = LLMHPOExtractor(model="gpt-4o", api_key="your-key")
results = extractor.extract("Patient has cardiac hypertrophy")

# 使用Claude 3.5 Sonnet
extractor = LLMHPOExtractor(model="claude-3-sonnet", api_key="your-key")

# 使用DeepSeek V3
extractor = LLMHPOExtractor(model="deepseek-v3", api_key="your-key")
```

---
🤖 J.A.R.V.I.S. | 2026年