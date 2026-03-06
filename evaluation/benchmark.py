"""
PhenoBERT v2.0 - 评估和基准测试模块
支持多模型对比和消融实验
"""

import json
import torch
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from collections import defaultdict
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import time


@dataclass
class EvaluationResult:
    """评估结果"""
    model_name: str
    precision: float
    recall: float
    f1: float
    accuracy: float
    latency_ms: float
    num_samples: int
    
    def to_dict(self):
        return {
            "model": self.model_name,
            "precision": f"{self.precision:.4f}",
            "recall": f"{self.recall:.4f}",
            "f1": f"{self.f1:.4f}",
            "accuracy": f"{self.accuracy:.4f}",
            "latency_ms": f"{self.latency_ms:.2f}",
            "num_samples": self.num_samples
        }


class HPOEvaluator:
    """HPO评估器"""
    
    def __init__(self, hpo_ontology: Dict = None):
        self.hpo_ontology = hpo_ontology or {}
        
    def evaluate(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> EvaluationResult:
        """评估预测结果"""
        
        # 展平预测和真实标签
        pred_labels = []
        true_labels = []
        
        for pred, gt in zip(predictions, ground_truth):
            pred_hpos = set(p["hpo_id"] for p in pred.get("extractions", []))
            gt_hpos = set(g["hpo_id"] for g in gt.get("extractions", []))
            
            # 计算TP, FP, FN
            for hpo_id in pred_hpos | gt_hpos:
                pred_labels.append(1 if hpo_id in pred_hpos else 0)
                true_labels.append(1 if hpo_id in gt_hpos else 0)
        
        # 计算指标
        if len(true_labels) > 0:
            precision, recall, f1, _ = precision_recall_fscore_support(
                true_labels, pred_labels, average='binary', zero_division=0
            )
            accuracy = accuracy_score(true_labels, pred_labels)
        else:
            precision = recall = f1 = accuracy = 0.0
        
        return EvaluationResult(
            model_name="unknown",
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=accuracy,
            latency_ms=0,
            num_samples=len(predictions)
        )
    
    def evaluate_hierarchical(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> Dict:
        """层次评估（考虑HPO层次结构）"""
        
        results = {
            "strict": self.evaluate(predictions, ground_truth),
            "relaxed": self._evaluate_relaxed(predictions, ground_truth),
            "hierarchical": self._evaluate_hierarchical_score(predictions, ground_truth)
        }
        
        return results
    
    def _evaluate_relaxed(self, predictions, ground_truth) -> EvaluationResult:
        """宽松评估（允许父类预测）"""
        # 简化实现
        return self.evaluate(predictions, ground_truth)
    
    def _evaluate_hierarchical_score(self, predictions, ground_truth) -> float:
        """层次评分"""
        # 简化实现
        return 0.0


class ModelBenchmark:
    """模型基准测试"""
    
    MODELS = {
        "phenobert_v1": {
            "name": "PhenoBERT v1.0 (BioBERT + CNN)",
            "type": "baseline",
            "paper": "Feng et al., 2020"
        },
        "phenobert_v2_pubmedbert": {
            "name": "PhenoBERT v2.0 (PubMedBERT)",
            "type": "improved",
            "paper": "This work"
        },
        "phenobert_v2_clinicalbert": {
            "name": "PhenoBERT v2.0 (ClinicalBERT)",
            "type": "improved",
            "paper": "This work"
        },
        "gpt4": {
            "name": "GPT-4 (Zero-shot)",
            "type": "llm",
            "paper": "OpenAI"
        },
        "claude": {
            "name": "Claude 3 (Zero-shot)",
            "type": "llm",
            "paper": "Anthropic"
        },
        "llama": {
            "name": "LLaMA 2 (Zero-shot)",
            "type": "llm",
            "paper": "Meta"
        },
    }
    
    def __init__(self, test_data: List[Dict]):
        self.test_data = test_data
        self.evaluator = HPOEvaluator()
        self.results = {}
        
    def run_benchmark(
        self,
        model_name: str,
        model,
        batch_size: int = 32
    ) -> EvaluationResult:
        """运行单个模型评估"""
        
        predictions = []
        latencies = []
        
        for sample in self.test_data:
            text = sample["text"]
            
            # 计时
            start_time = time.time()
            
            # 预测
            pred = model.predict(text)
            
            latency = (time.time() - start_time) * 1000
            latencies.append(latency)
            
            predictions.append(pred)
        
        # 评估
        ground_truth = [{"extractions": s.get("annotations", [])} for s in self.test_data]
        result = self.evaluator.evaluate(predictions, ground_truth)
        
        result.model_name = model_name
        result.latency_ms = np.mean(latencies)
        
        self.results[model_name] = result
        
        return result
    
    def compare_models(self) -> Dict:
        """对比所有模型结果"""
        comparison = {
            "results": [r.to_dict() for r in self.results.values()],
            "best_f1": max(self.results.values(), key=lambda r: r.f1).model_name,
            "fastest": min(self.results.values(), key=lambda r: r.latency_ms).model_name,
        }
        
        return comparison
    
    def generate_latex_table(self) -> str:
        """生成LaTeX表格"""
        lines = [
            "\\begin{table}[h]",
            "\\centering",
            "\\caption{Model Comparison on HPO Recognition}",
            "\\label{tab:comparison}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Model & Precision & Recall & F1 & Latency (ms) \\\\",
            "\\midrule",
        ]
        
        for model_name, result in self.results.items():
            model_info = self.MODELS.get(model_name, {})
            display_name = model_info.get("name", model_name)
            lines.append(
                f"{display_name} & {result.precision:.3f} & {result.recall:.3f} & "
                f"{result.f1:.3f} & {result.latency_ms:.1f} \\\\"
            )
        
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}"
        ])
        
        return "\n".join(lines)


class AblationStudy:
    """消融实验"""
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.results = {}
        
    def run_ablation(
        self,
        test_data: List[Dict],
        ablations: List[str]
    ) -> Dict:
        """
        运行消融实验
        
        ablations: 要移除的组件列表
        - "bert": 移除BERT编码器
        - "cnn": 移除CNN层
        - "hierarchy": 移除层次分类
        - "matching": 移除短语匹配
        """
        for ablation in ablations:
            # 创建消融模型
            ablated_model = self._create_ablated_model(ablation)
            
            # 评估
            evaluator = HPOEvaluator()
            predictions = [ablated_model.predict(s["text"]) for s in test_data]
            ground_truth = [{"extractions": s.get("annotations", [])} for s in test_data]
            
            result = evaluator.evaluate(predictions, ground_truth)
            result.model_name = f"without_{ablation}"
            self.results[ablation] = result
            
        return {k: v.to_dict() for k, v in self.results.items()}
    
    def _create_ablated_model(self, ablation: str):
        """创建消融模型"""
        # 简化实现
        return self.base_model


# 测试代码
if __name__ == "__main__":
    print("PhenoBERT v2.0 Evaluation Module")
    
    # 模拟测试数据
    test_data = [
        {
            "text": "Patient has cardiac hypertrophy and renal disease.",
            "annotations": [
                {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"},
                {"hpo_id": "HP:0000119", "hpo_name": "Renal disease"}
            ]
        }
    ]
    
    # 测试评估器
    evaluator = HPOEvaluator()
    
    predictions = [
        {
            "extractions": [
                {"hpo_id": "HP:0001639", "hpo_name": "Cardiac hypertrophy"},
            ]
        }
    ]
    
    ground_truth = [{"extractions": test_data[0]["annotations"]}]
    
    result = evaluator.evaluate(predictions, ground_truth)
    print(f"✅ Evaluation result: {result.to_dict()}")