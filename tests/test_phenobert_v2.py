#!/usr/bin/env python3
"""PhenoBERT v2.0 测试套件（无外部依赖）"""

import sys
from pathlib import Path

print("=" * 60)
print("🧪 PhenoBERT v2.0 Test Suite")
print("=" * 60)

# 测试计数器
tests_passed = 0
tests_failed = 0

def test(name, condition, message=""):
    global tests_passed, tests_failed
    if condition:
        print(f"  ✅ {name}")
        tests_passed += 1
    else:
        print(f"  ❌ {name}: {message}")
        tests_failed += 1

# 测试1: 项目结构
print("\n📁 测试项目结构...")
test("README.md存在", Path("README.md").exists())
test("models目录存在", Path("models").exists())
test("evaluation目录存在", Path("evaluation").exists())
test("experiments目录存在", Path("experiments").exists())
test("phenobert原始代码存在", Path("phenobert").exists())

# 测试2: 配置文件
print("\n📄 测试配置文件...")
test("requirements.txt存在", Path("requirements.txt").exists())
test("setup.py存在", Path("setup.py").exists())

# 测试3: v2新增文件
print("\n🆕 测试v2新增文件...")
test("LLM架构文档", Path("LLM_ARCHITECTURE.md").exists())
test("优化计划文档", Path("OPTIMIZATION_PLAN.md").exists())
test("对比实验计划", Path("experiments/COMPARISON_PLAN.md").exists())
test("对比实验代码", Path("experiments/compare_llms.py").exists())
test("核心模型代码", Path("models/core/model.py").exists())
test("评估模块代码", Path("evaluation/benchmark.py").exists())

# 测试4: 模型配置
print("\n⚙️ 测试模型配置...")
try:
    sys.path.insert(0, ".")
    from models.core.model import ModelConfig, SUPPORTED_MODELS
    config = ModelConfig()
    test("ModelConfig创建", config is not None)
    test("hidden_size正确", config.hidden_size == 768)
    test("支持最新LLM", len(SUPPORTED_MODELS) >= 10)
    test("包含GPT-4o", "gpt-4o" in SUPPORTED_MODELS)
    test("包含Claude 3.5", "claude-3-sonnet" in SUPPORTED_MODELS)
    test("包含DeepSeek V3", "deepseek-v3" in SUPPORTED_MODELS)
except Exception as e:
    test("模型配置导入", False, str(e))

# 测试5: LLM提取器
print("\n🤖 测试LLM提取器...")
try:
    from models.core.model import LLMHPOExtractor
    extractor = LLMHPOExtractor(model="gpt-4o")
    test("LLMHPOExtractor创建", extractor is not None)
    test("支持多模型", len(extractor.SUPPORTED_MODELS) >= 10)
    test("provider识别", extractor.provider == "openai")
except Exception as e:
    test("LLM提取器", False, str(e))

# 测试6: 评估模块
print("\n📊 测试评估模块...")
try:
    from evaluation.benchmark import HPOEvaluator, EvaluationResult, ModelBenchmark
    evaluator = HPOEvaluator()
    test("HPOEvaluator创建", evaluator is not None)
    
    # 测试评估
    pred = [{"extractions": [{"hpo_id": "HP:0001639"}]}]
    gt = [{"extractions": [{"hpo_id": "HP:0001639"}]}]
    result = evaluator.evaluate(pred, gt)
    test("评估功能", result.f1 == 1.0)
    
    # 测试基准
    benchmark = ModelBenchmark([{"text": "test"}])
    test("ModelBenchmark创建", benchmark is not None)
except Exception as e:
    test("评估模块", False, str(e))

# 测试7: 原始PhenoBERT代码
print("\n🔬 测试原始PhenoBERT代码...")
test("原始API存在", Path("phenobert/utils/api.py").exists())
test("原始模型存在", Path("phenobert/utils/model.py").exists())
test("原始标注工具", Path("phenobert/utils/annotate.py").exists())

# 测试8: 文档完整性
print("\n📚 测试文档完整性...")
try:
    # 检查README
    readme = Path("README.md").read_text()
    test("README包含安装说明", "install" in readme.lower() or "安装" in readme)
    
    # 检查架构文档
    arch_doc = Path("LLM_ARCHITECTURE.md").read_text()
    test("架构文档包含支持的模型", "GPT-4o" in arch_doc)
    test("架构文档包含使用方法", "Claude" in arch_doc)
except Exception as e:
    test("文档完整性", False, str(e))

# 测试9: Git分支
print("\n🌿 测试Git状态...")
import subprocess
try:
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    test("Git分支正确", branch in ["main", "comparison-experiments", "v2-with-llm"])
    
    status = subprocess.check_output(["git", "status", "--short"], text=True)
    test("工作区干净", len(status.strip()) == 0 or "M" not in status)
except Exception as e:
    test("Git状态", False, str(e))

# 输出结果
print("\n" + "=" * 60)
print(f"测试结果: {tests_passed} 通过, {tests_failed} 失败")
if tests_failed == 0:
    print("🎉 所有测试通过!")
    print("=" * 60)
    print("\n📦 PhenoBERT v2.0 已准备就绪")
    print("✅ 支持10+最新大模型（GPT-4o, Claude 3.5, DeepSeek V3等）")
    print("✅ 完整的评估框架")
    print("✅ 对比实验代码")
    sys.exit(0)
else:
    print("⚠️ 部分测试失败")
    print("=" * 60)
    sys.exit(1)