# PhenoBERT v2.0 - 优化升级版

## 📊 当前架构分析

### PhenoBERT v1.0 架构
```
输入文本 → Stanza NER → 短语提取 → FastText嵌入 → CNN分类 → BERT匹配 → HPO术语
```

**核心技术：**
- BioBERT v1.1 (2020年)
- FastText词向量
- CNN + LSTM编码器
- GCN图卷积网络
- Siamese LSTM短语匹配

**评估数据集：**
- GSC+: 228篇文献摘要
- ID-68: 68个临床案例
- GeneReviews: 10个临床案例

---

## 🚀 v2.0 优化方案

### 1. 模型升级

| 组件 | v1.0 | v2.0 |
|------|------|------|
| 文本编码器 | BioBERT v1.1 | **PubMedBERT** / **ClinicalBERT** |
| 词嵌入 | FastText | **Sentence Transformers** |
| 分类器 | CNN + LSTM | **Transformer + Attention** |
| 匹配模型 | Siamese LSTM | **Cross-Encoder** |
| LLM对比 | 无 | **GPT-4 / Claude / LLaMA** |

### 2. 新增功能

- **LLM直接提取**: 使用GPT-4/Claude进行零样本HPO提取
- **对比学习**: SimCSE风格的对比学习
- **Prompt Tuning**: 软提示优化
- **多任务学习**: NER + 分类 + 匹配联合训练
- **主动学习**: 不确定性采样

### 3. 评估扩展

- 更多基准数据集
- 跨领域泛化测试
- 少样本学习评估
- 可解释性分析

---

## 📁 项目结构

```
phenobert-v2/
├── configs/           # 配置文件
├── data/              # 数据集
├── models/
│   ├── baseline/      # v1.0基线模型
│   ├── pubmedbert/    # PubMedBERT版本
│   ├── clinicalbert/  # ClinicalBERT版本
│   ├── llm/           # LLM集成
│   └── ensemble/      # 集成模型
├── scripts/           # 训练脚本
├── evaluation/        # 评估脚本
└── notebooks/         # 实验笔记
```

---

## 🔬 实验设计

### 实验1: 编码器对比
- BioBERT vs PubMedBERT vs ClinicalBERT vs LLM

### 实验2: 架构对比
- CNN vs Transformer vs Hybrid

### 实验3: LLM零样本
- GPT-4 / Claude / LLaMA零样本性能

### 实验4: 集成方法
- 多模型投票 / Stacking

---

## 📈 预期改进

| 指标 | v1.0 | v2.0目标 |
|------|------|---------|
| F1 | ~0.85 | >0.92 |
| Precision | ~0.88 | >0.94 |
| Recall | ~0.82 | >0.90 |

---

## 📝 论文大纲

**标题**: PhenoBERT v2: Advanced Deep Learning for Automated HPO Recognition with Large Language Models

**投稿期刊**: Bioinformatics / JAMIA

**主要内容**:
1. 引言: HPO识别的重要性，现有方法局限
2. 方法: 新架构设计，LLM集成
3. 实验: 全面对比，消融实验
4. 讨论: 分析改进原因，局限性
5. 结论: 贡献总结

---

🤖 J.A.R.V.I.S. | 2026年