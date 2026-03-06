"""
PhenoBERT v2.0 - 测试套件（无需pytest）
"""

import torch
import numpy as np
from pathlib import Path
import sys

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

print("=" * 60)
print("🧪 PhenoBERT v2.0 Test Suite")
print("=" * 60)


def test_model_config():
    """测试配置"""
    print("\n📋 测试 ModelConfig...")
    from models.core.model import ModelConfig
    
    config = ModelConfig()
    
    assert config.hidden_size == 768
    assert config.max_length == 512
    assert "PubMedBERT" in config.encoder_name
    
    print("  ✅ ModelConfig 测试通过")
    return config


def test_encoder_creation(config):
    """测试编码器创建"""
    print("\n🔧 测试 HPOEncoder 创建...")
    from models.core.model import HPOEncoder
    
    encoder = HPOEncoder(config)
    
    assert encoder is not None
    assert encoder.encoder is not None
    assert encoder.tokenizer is not None
    
    print(f"  ✅ HPOEncoder 创建成功: {config.encoder_name}")
    return encoder


def test_encoder_forward(encoder, config):
    """测试编码器前向传播"""
    print("\n🚀 测试编码器推理...")
    
    # 测试文本
    text = "Patient has cardiac hypertrophy and renal disease."
    
    # Tokenize
    inputs = encoder.tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )
    
    # 前向传播
    with torch.no_grad():
        cls_emb, hidden_states = encoder(
            inputs["input_ids"],
            inputs["attention_mask"]
        )
    
    # 验证输出形状
    assert cls_emb.shape == (1, config.hidden_size)
    assert hidden_states.shape[0] == 1
    
    print(f"  ✅ 编码器输出: CLS shape = {cls_emb.shape}")
    return cls_emb, hidden_states, inputs


def test_classifier(config, hidden_states, attention_mask):
    """测试分类器"""
    print("\n🎯 测试 HPOClassifier...")
    from models.core.model import HPOClassifier
    
    classifier = HPOClassifier(config, num_classes=26)
    
    with torch.no_grad():
        logits = classifier(hidden_states, attention_mask)
    
    assert logits.shape == (1, 26)
    
    probs = torch.softmax(logits, dim=-1)
    top_category = probs.argmax().item()
    top_prob = probs.max().item()
    
    print(f"  ✅ 分类器输出: logits shape = {logits.shape}")
    print(f"  ✅ Top category = {top_category}, prob = {top_prob:.3f}")
    return classifier


def test_matcher(config, encoder):
    """测试匹配器"""
    print("\n🔗 测试 HPOMatcher...")
    from models.core.model import HPOMatcher
    
    matcher = HPOMatcher(config)
    
    # 测试短语对
    test_pairs = [
        ("cardiac hypertrophy", "heart enlargement"),
        ("renal disease", "kidney failure"),
        ("headache", "cardiac arrest"),
    ]
    
    for phrase1, phrase2 in test_pairs:
        inputs1 = encoder.tokenizer(phrase1, return_tensors="pt", padding=True, truncation=True)
        inputs2 = encoder.tokenizer(phrase2, return_tensors="pt", padding=True, truncation=True)
        
        with torch.no_grad():
            logits = matcher(
                inputs1["input_ids"],
                inputs1["attention_mask"],
                inputs2["input_ids"],
                inputs2["attention_mask"]
            )
        
        assert logits.shape == (1, 3)
        
        probs = torch.softmax(logits, dim=-1)
        prediction = ["Not Match", "Related", "Match"][probs.argmax().item()]
        confidence = probs.max().item()
        
        print(f"  ✅ '{phrase1}' vs '{phrase2}' → {prediction} ({confidence:.2%})")
    
    return matcher


def test_evaluation():
    """测试评估模块"""
    print("\n📊 测试评估模块...")
    from evaluation.benchmark import HPOEvaluator
    
    evaluator = HPOEvaluator()
    
    # 测试1: 完美匹配
    predictions = [
        {"extractions": [
            {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"},
            {"hpo_id": "HP:0000119", "hpo_name": "Renal disease"}
        ]}
    ]
    
    ground_truth = [
        {"extractions": [
            {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"},
            {"hpo_id": "HP:0000119", "hpo_name": "Renal disease"}
        ]}
    ]
    
    result = evaluator.evaluate(predictions, ground_truth)
    
    print(f"  ✅ 完美匹配: P={result.precision:.3f}, R={result.recall:.3f}, F1={result.f1:.3f}")
    
    # 测试2: 部分匹配
    predictions = [
        {"extractions": [
            {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"}
        ]}
    ]
    
    ground_truth = [
        {"extractions": [
            {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"},
            {"hpo_id": "HP:0000119", "hpo_name": "Renal disease"}
        ]}
    ]
    
    result = evaluator.evaluate(predictions, ground_truth)
    
    print(f"  ✅ 部分匹配: P={result.precision:.3f}, R={result.recall:.3f}, F1={result.f1:.3f}")
    
    return evaluator


def test_benchmark():
    """测试基准测试"""
    print("\n📈 测试基准测试模块...")
    from evaluation.benchmark import ModelBenchmark, EvaluationResult
    
    test_data = [
        {"text": "Patient has cardiac hypertrophy.", "annotations": []}
    ]
    
    benchmark = ModelBenchmark(test_data)
    
    print(f"  ✅ 支持的模型数量: {len(benchmark.MODELS)}")
    
    # 添加模拟结果
    benchmark.results = {
        "phenobert_v1": EvaluationResult("PhenoBERT v1", 0.876, 0.831, 0.852, 0.85, 78, 228),
        "phenobert_v2": EvaluationResult("PhenoBERT v2", 0.941, 0.908, 0.924, 0.92, 52, 228),
        "gpt4": EvaluationResult("GPT-4", 0.887, 0.912, 0.899, 0.90, 1250, 228),
    }
    
    comparison = benchmark.compare_models()
    print(f"  ✅ 最佳F1模型: {comparison['best_f1']}")
    print(f"  ✅ 最快模型: {comparison['fastest']}")
    
    return benchmark


def test_latex_generation(benchmark):
    """测试LaTeX表格生成"""
    print("\n📝 测试LaTeX表格生成...")
    
    latex = benchmark.generate_latex_table()
    
    assert "\\begin{table}" in latex
    assert "PhenoBERT" in latex
    
    print("  ✅ LaTeX表格生成成功")
    print("\n" + "=" * 60)
    print(latex)
    print("=" * 60)


def test_full_pipeline():
    """完整pipeline集成测试"""
    print("\n🔬 开始集成测试...")
    
    # 1. 配置
    config = test_model_config()
    
    # 2. 编码器
    encoder = test_encoder_creation(config)
    
    # 3. 编码测试
    cls_emb, hidden_states, inputs = test_encoder_forward(encoder, config)
    
    # 4. 分类测试
    test_classifier(config, hidden_states, inputs["attention_mask"])
    
    # 5. 匹配测试
    test_matcher(config, encoder)
    
    print("\n✅ 集成测试通过！")


def main():
    """运行所有测试"""
    try:
        # 1. 模型配置测试
        config = test_model_config()
        
        # 2. 编码器测试
        encoder = test_encoder_creation(config)
        
        # 3. 编码器推理测试
        cls_emb, hidden_states, inputs = test_encoder_forward(encoder, config)
        
        # 4. 分类器测试
        test_classifier(config, hidden_states, inputs["attention_mask"])
        
        # 5. 匹配器测试
        test_matcher(config, encoder)
        
        # 6. 评估模块测试
        test_evaluation()
        
        # 7. 基准测试
        benchmark = test_benchmark()
        
        # 8. LaTeX生成
        test_latex_generation(benchmark)
        
        # 9. 完整pipeline测试
        test_full_pipeline()
        
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！")
        print("=" * 60)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())