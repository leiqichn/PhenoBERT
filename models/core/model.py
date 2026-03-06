"""
PhenoBERT v2.0 - 核心模型模块
支持多种编码器和架构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from transformers import AutoModel, AutoTokenizer
import numpy as np


@dataclass
class ModelConfig:
    """模型配置"""
    encoder_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    hidden_size: int = 768
    num_labels: int = 2
    max_length: int = 512
    dropout: float = 0.1
    use_hierarchical: bool = True


class HPOEncoder(nn.Module):
    """HPO编码器 - 支持多种预训练模型"""
    
    ENCODER_OPTIONS = {
        "biobert": "dmis-lab/biobert-base-cased-v1.1",
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
        "bluebert": "bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12",
        "sapbert": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    }
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 加载预训练模型
        self.encoder = AutoModel.from_pretrained(config.encoder_name)
        self.tokenizer = AutoTokenizer.from_pretrained(config.encoder_name)
        
        # 冻结部分层（可选）
        # for param in self.encoder.embeddings.parameters():
        #     param.requires_grad = False
        
    def forward(self, input_ids, attention_mask):
        """编码文本"""
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # 使用[CLS] token作为句子表示
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        
        return cls_embedding, outputs.last_hidden_state


class HPOClassifier(nn.Module):
    """HPO分类器 - 使用注意力机制"""
    
    def __init__(self, config: ModelConfig, num_classes: int):
        super().__init__()
        self.config = config
        
        # 注意力层
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=8,
            dropout=config.dropout,
            batch_first=True
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, num_classes)
        )
        
    def forward(self, hidden_states, attention_mask=None):
        """分类"""
        # 自注意力
        attn_output, _ = self.attention(
            hidden_states, hidden_states, hidden_states,
            key_padding_mask=~attention_mask.bool() if attention_mask is not None else None
        )
        
        # 池化
        pooled = attn_output.mean(dim=1)
        
        # 分类
        logits = self.classifier(pooled)
        
        return logits


class HPOMatcher(nn.Module):
    """HPO短语匹配器 - Cross-Encoder架构"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        self.encoder = HPOEncoder(config)
        
        # 匹配分类头
        self.matcher = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.hidden_size),  # [CLS] + difference + product
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 3)  # Not Match / Related / Match
        )
        
    def forward(self, phrase1_ids, phrase1_mask, phrase2_ids, phrase2_mask):
        """匹配两个短语"""
        # 编码
        emb1, _ = self.encoder(phrase1_ids, phrase1_mask)
        emb2, _ = self.encoder(phrase2_ids, phrase2_mask)
        
        # 组合特征
        diff = torch.abs(emb1 - emb2)
        prod = emb1 * emb2
        combined = torch.cat([emb1, diff, prod], dim=-1)
        
        # 分类
        logits = self.matcher(combined)
        
        return logits


class PhenoBERTv2(nn.Module):
    """PhenoBERT v2.0 - 完整模型"""
    
    def __init__(
        self,
        config: ModelConfig,
        num_hpo_terms: int,
        hpo_hierarchy: Dict = None
    ):
        super().__init__()
        self.config = config
        self.num_hpo_terms = num_hpo_terms
        self.hpo_hierarchy = hpo_hierarchy
        
        # 编码器
        self.encoder = HPOEncoder(config)
        
        # 层次分类器（L1层）
        self.l1_classifier = HPOClassifier(config, num_classes=len(hpo_hierarchy.get("l1", [])))
        
        # 细粒度分类器（每个L1类别下）
        self.sub_classifiers = nn.ModuleDict()
        for l1_id, sub_terms in hpo_hierarchy.get("sub", {}).items():
            self.sub_classifiers[l1_id] = HPOClassifier(config, num_classes=len(sub_terms))
        
        # 短语匹配器
        self.matcher = HPOMatcher(config)
        
    def forward(
        self,
        input_ids,
        attention_mask,
        candidate_hpo_ids: Optional[List[str]] = None
    ):
        """完整推理流程"""
        # 1. 编码
        cls_emb, hidden_states = self.encoder(input_ids, attention_mask)
        
        # 2. L1分类
        l1_logits = self.l1_classifier(hidden_states, attention_mask)
        l1_probs = F.softmax(l1_logits, dim=-1)
        
        # 3. 子分类（如果指定了L1类别）
        results = {}
        if candidate_hpo_ids:
            for hpo_id in candidate_hpo_ids:
                l1_id = self._get_l1_id(hpo_id)
                if l1_id in self.sub_classifiers:
                    sub_logits = self.sub_classifiers[l1_id](hidden_states, attention_mask)
                    results[hpo_id] = F.softmax(sub_logits, dim=-1)
        
        return {
            "l1_probs": l1_probs,
            "sub_probs": results,
            "embedding": cls_emb
        }
    
    def _get_l1_id(self, hpo_id: str) -> str:
        """获取HPO术语的L1父类"""
        # 简化实现
        return hpo_id.split(":")[0] if ":" in hpo_id else hpo_id


class LLMHPOExtractor:
    """LLM HPO提取器 - 支持最新大模型"""
    
    SUPPORTED_MODELS = {
        # OpenAI
        "gpt-4": "gpt-4-turbo-preview",
        "gpt-4o": "gpt-4o-2024-05-13",
        "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
        "o1-preview": "o1-preview-2024-09-12",
        "o1-mini": "o1-mini-2024-09-12",
        
        # Anthropic
        "claude-3-opus": "claude-3-opus-20240229",
        "claude-3-sonnet": "claude-3-5-sonnet-20241022",
        "claude-3-haiku": "claude-3-5-haiku-20241022",
        
        # Meta
        "llama-3.1-405b": "meta-llama/Meta-Llama-3.1-405B-Instruct",
        "llama-3.1-70b": "meta-llama/Meta-Llama-3.1-70B-Instruct",
        "llama-3.2-11b": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        
        # Google
        "gemini-1.5-pro": "gemini-1.5-pro-latest",
        "gemini-1.5-flash": "gemini-1.5-flash-latest",
        
        # Mistral
        "mistral-large": "mistral-large-latest",
        "mistral-small": "mistral-small-latest",
        
        # DeepSeek
        "deepseek-v3": "deepseek-chat",
        "deepseek-r1": "deepseek-reasoner",
        
        # Qwen
        "qwen-2.5-72b": "Qwen/Qwen2.5-72B-Instruct",
        "qwen-2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
    }
    
    PROMPT_TEMPLATE = """Task: Extract Human Phenotype Ontology (HPO) terms from the following clinical text.

Clinical Text:
{text}

Instructions:
1. Identify all phenotypic abnormalities mentioned
2. Map each to the most specific HPO term
3. Include the HPO ID and the exact text span

Output format (JSON):
{{
  "extractions": [
    {{
      "hpo_id": "HP:XXXXXXX",
      "hpo_name": "...",
      "text_span": "...",
      "confidence": 0.0-1.0
    }}
  ]
}}

HPO Extractions:"""
    
    def __init__(self, model: str = "gpt-4o", api_key: str = None):
        self.model_name = model
        self.model_id = self.SUPPORTED_MODELS.get(model, model)
        self.api_key = api_key
        self.provider = self._get_provider(model)
        
    def _get_provider(self, model: str) -> str:
        """识别模型提供商"""
        if model.startswith("gpt") or model.startswith("o1"):
            return "openai"
        elif model.startswith("claude"):
            return "anthropic"
        elif model.startswith("llama"):
            return "meta"
        elif model.startswith("gemini"):
            return "google"
        elif model.startswith("mistral"):
            return "mistral"
        elif model.startswith("deepseek"):
            return "deepseek"
        elif model.startswith("qwen"):
            return "qwen"
        return "unknown"
    
    def extract(self, text: str) -> List[Dict]:
        """使用LLM提取HPO术语"""
        
        prompt = self.PROMPT_TEMPLATE.format(text=text)
        
        # 根据提供商选择API
        if self.provider == "openai":
            return self._extract_openai(prompt)
        elif self.provider == "anthropic":
            return self._extract_anthropic(prompt)
        elif self.provider == "deepseek":
            return self._extract_deepseek(prompt)
        else:
            return self._extract_openai(prompt)  # 默认OpenAI格式
    
    def _extract_openai(self, prompt: str) -> List[Dict]:
        """OpenAI API提取"""
        import openai
        
        response = openai.ChatCompletion.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a clinical phenotype extraction expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=1000
        )
        
        return self._parse_response(response.choices[0].message.content)
    
    def _extract_anthropic(self, prompt: str) -> List[Dict]:
        """Anthropic API提取"""
        import anthropic
        
        client = anthropic.Anthropic(api_key=self.api_key)
        
        response = client.messages.create(
            model=self.model_id,
            max_tokens=1000,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        return self._parse_response(response.content[0].text)
    
    def _extract_deepseek(self, prompt: str) -> List[Dict]:
        """DeepSeek API提取"""
        import openai
        
        client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com/v1"
        )
        
        response = client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a clinical phenotype extraction expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        return self._parse_response(response.choices[0].message.content)
    
    def _parse_response(self, content: str) -> List[Dict]:
        """解析响应"""
        import json
        
        try:
            result = json.loads(content)
            return result.get("extractions", [])
        except:
            return []


def create_model(
    encoder_type: str = "pubmedbert",
    num_hpo_terms: int = 15000,
    hpo_hierarchy: Dict = None
) -> PhenoBERTv2:
    """创建模型"""
    
    encoder_name = HPOEncoder.ENCODER_OPTIONS.get(encoder_type, encoder_type)
    
    config = ModelConfig(
        encoder_name=encoder_name,
        num_labels=num_hpo_terms
    )
    
    model = PhenoBERTv2(
        config=config,
        num_hpo_terms=num_hpo_terms,
        hpo_hierarchy=hpo_hierarchy or {}
    )
    
    return model


# 测试代码
if __name__ == "__main__":
    print("PhenoBERT v2.0 Model Module")
    
    # 测试模型创建
    config = ModelConfig()
    encoder = HPOEncoder(config)
    print(f"✅ Encoder loaded: {config.encoder_name}")
    
    # 测试编码
    tokenizer = encoder.tokenizer
    text = "Patient presents with cardiac hypertrophy and renal disease."
    
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        cls_emb, hidden = encoder(inputs["input_ids"], inputs["attention_mask"])
    
    print(f"✅ CLS embedding shape: {cls_emb.shape}")
    print(f"✅ Hidden states shape: {hidden.shape}")