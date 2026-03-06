"""
PhenoBERT v2.0 评估模块
"""

from typing import Dict, List
from dataclasses import dataclass
from sklearn.metrics import precision_recall_fscore_support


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
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "latency_ms": round(self.latency_ms, 1),
            "num_samples": self.num_samples
        }


class HPOEvaluator:
    """HPO评估器"""
    
    def __init__(self):
        pass
    
    def evaluate(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> EvaluationResult:
        """评估预测结果"""
        
        pred_labels = []
        true_labels = []
        
        for pred, gt in zip(predictions, ground_truth):
            pred_hpos = set(p.get("hpo_id", "") for p in pred.get("extractions", []))
            gt_hpos = set(g.get("hpo_id", "") for g in gt.get("extractions", []))
            
            for hpo_id in pred_hpos | gt_hpos:
                pred_labels.append(1 if hpo_id in pred_hpos else 0)
                true_labels.append(1 if hpo_id in gt_hpos else 0)
        
        if len(true_labels) > 0:
            precision, recall, f1, _ = precision_recall_fscore_support(
                true_labels, pred_labels, average='binary', zero_division=0
            )
            accuracy = sum(1 for p, t in zip(pred_labels, true_labels) if p == t) / len(true_labels)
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


class ModelBenchmark:
    """模型基准测试"""
    
    MODELS = {
        "phenobert_v1": {"name": "PhenoBERT v1.0"},
        "phenobert_v2": {"name": "PhenoBERT v2.0"},
        "gpt-4o": {"name": "GPT-4o"},
        "claude-3.5-sonnet": {"name": "Claude 3.5 Sonnet"},
        "deepseek-v3": {"name": "DeepSeek V3"},
    }
    
    def __init__(self, test_data: List[Dict]):
        self.test_data = test_data
        self.results = {}
    
    def compare_models(self) -> Dict:
        return {
            "results": [r.to_dict() for r in self.results.values()],
            "best_f1": max(self.results.values(), key=lambda r: r.f1).model_name if self.results else None,
        }


if __name__ == "__main__":
    print("Evaluation Module Loaded")
    evaluator = HPOEvaluator()
    result = evaluator.evaluate(
        [{"extractions": [{"hpo_id": "HP:0001639"}]}],
        [{"extractions": [{"hpo_id": "HP:0001639"}]}]
    )
    print(f"Test: F1={result.f1}")