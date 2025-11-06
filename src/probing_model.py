"""
P-probing模型实现
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class LowRankEmbeddingUpdate(nn.Module):
    """低秩embedding更新模块"""
    
    def __init__(self, vocab_size: int, embed_dim: int, rank: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.rank = rank
        
        # 低秩分解: U @ V^T
        self.U = nn.Parameter(torch.randn(vocab_size, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(rank, embed_dim) * 0.02)
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
        Returns:
            embedding_update: [batch_size, seq_len, embed_dim]
        """
        # 获取embedding更新
        update = self.U @ self.V  # [vocab_size, embed_dim]
        return F.embedding(input_ids, update)


class ProbingHead(nn.Module):
    """探测头模块"""
    
    def __init__(self, hidden_dim: int, num_classes: int, use_layer_norm: bool = True):
        super().__init__()
        self.use_layer_norm = use_layer_norm
        
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(hidden_dim)
        
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
        # 初始化
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [batch_size, hidden_dim]
        Returns:
            logits: [batch_size, num_classes]
        """
        if self.use_layer_norm:
            hidden_states = self.layer_norm(hidden_states)
        
        return self.classifier(hidden_states)


class ProbingModel(nn.Module):
    """P-probing模型"""
    
    def __init__(
        self,
        model_name: str,
        num_classes: int,
        probe_positions: List[int],
        embedding_rank: int = 2,
        use_layer_norm: bool = True,
        dropout_rate: float = 0.1,
        model_path: Optional[str] = None
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.probe_positions = probe_positions
        self.embedding_rank = embedding_rank
        
        # 加载预训练模型
        if model_path:
            self.backbone = AutoModel.from_pretrained(model_path)
        else:
            self.backbone = AutoModel.from_pretrained(model_name)
        
        # 冻结预训练模型参数
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 启用dropout
        self.backbone.train()
        
        # 获取模型配置
        config = self.backbone.config
        vocab_size = config.vocab_size
        hidden_dim = config.hidden_size
        
        # 低秩embedding更新
        self.embedding_update = LowRankEmbeddingUpdate(
            vocab_size=vocab_size,
            embed_dim=hidden_dim,
            rank=embedding_rank
        )
        
        # 为每个探测位置创建探测头
        self.probing_heads = nn.ModuleDict()
        for pos in probe_positions:
            self.probing_heads[f'pos_{pos}'] = ProbingHead(
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                use_layer_norm=use_layer_norm
            )
        
        logger.info(f"创建P-probing模型: {model_name}, {num_classes}类, 探测位置{probe_positions}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        probe_positions: Dict[str, torch.Tensor],
        valid_masks: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            probe_positions: Dict[pos_name, [batch_size]] - 每个样本的探测位置
            valid_masks: Dict[pos_name, [batch_size]] - 有效位置掩码
        
        Returns:
            Dict[pos_name, logits]: 每个位置的分类logits
        """
        batch_size, seq_len = input_ids.shape
        
        # 获取原始embedding
        original_embeddings = self.backbone.embeddings.word_embeddings(input_ids)
        
        # 添加低秩更新
        embedding_updates = self.embedding_update(input_ids)
        updated_embeddings = original_embeddings + embedding_updates
        
        # 通过backbone获取隐藏状态
        # 需要手动构建embedding输出
        if hasattr(self.backbone.embeddings, 'position_embeddings'):
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
            position_embeddings = self.backbone.embeddings.position_embeddings(position_ids)
            updated_embeddings = updated_embeddings + position_embeddings
        
        if hasattr(self.backbone.embeddings, 'token_type_embeddings'):
            token_type_ids = torch.zeros_like(input_ids)
            token_type_embeddings = self.backbone.embeddings.token_type_embeddings(token_type_ids)
            updated_embeddings = updated_embeddings + token_type_embeddings
        
        if hasattr(self.backbone.embeddings, 'LayerNorm'):
            updated_embeddings = self.backbone.embeddings.LayerNorm(updated_embeddings)
        
        if hasattr(self.backbone.embeddings, 'dropout'):
            updated_embeddings = self.backbone.embeddings.dropout(updated_embeddings)
        
        # 通过transformer层
        hidden_states = updated_embeddings
        for layer in self.backbone.encoder.layer:
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask.unsqueeze(1).unsqueeze(2)
            )
            hidden_states = layer_outputs[0]
        
        # 对每个探测位置进行分类
        results = {}
        for pos_name in probe_positions.keys():
            pos_indices = probe_positions[pos_name]  # [batch_size]
            valid_mask = valid_masks[pos_name]  # [batch_size]
            
            # 提取对应位置的隐藏状态
            batch_indices = torch.arange(batch_size, device=input_ids.device)
            
            # 处理无效位置（设为0，后续会被掩码掉）
            safe_pos_indices = torch.where(valid_mask, pos_indices, 0)
            
            # 提取隐藏状态
            probe_hidden = hidden_states[batch_indices, safe_pos_indices]  # [batch_size, hidden_dim]
            
            # 通过探测头
            logits = self.probing_heads[pos_name](probe_hidden)  # [batch_size, num_classes]
            
            # 对无效位置的logits设为负无穷（这样softmax后概率为0）
            logits = torch.where(
                valid_mask.unsqueeze(-1).expand_as(logits),
                logits,
                torch.full_like(logits, float('-inf'))
            )
            
            results[pos_name] = logits
        
        return results
    
    def get_trainable_parameters(self):
        """获取可训练参数"""
        trainable_params = []
        
        # embedding更新参数
        trainable_params.extend(self.embedding_update.parameters())
        
        # 探测头参数
        for head in self.probing_heads.values():
            trainable_params.extend(head.parameters())
        
        return trainable_params
    
    def count_trainable_parameters(self):
        """统计可训练参数数量"""
        total_params = sum(p.numel() for p in self.get_trainable_parameters())
        
        # 分别统计各部分参数
        embedding_params = sum(p.numel() for p in self.embedding_update.parameters())
        head_params = sum(p.numel() for head in self.probing_heads.values() 
                         for p in head.parameters())
        
        logger.info(f"可训练参数统计:")
        logger.info(f"  Embedding更新: {embedding_params:,}")
        logger.info(f"  探测头: {head_params:,}")
        logger.info(f"  总计: {total_params:,}")
        
        return total_params


class ProbingLoss(nn.Module):
    """P-probing损失函数"""
    
    def __init__(self, probe_positions: List[int], position_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.probe_positions = probe_positions
        self.position_weights = position_weights or {}
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        valid_masks: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            predictions: Dict[pos_name, logits] - 每个位置的预测
            targets: [batch_size] - 真实标签
            valid_masks: Dict[pos_name, [batch_size]] - 有效位置掩码
        
        Returns:
            total_loss: 总损失
            position_losses: 每个位置的损失
        """
        position_losses = {}
        total_loss = 0.0
        
        for pos_name, logits in predictions.items():
            valid_mask = valid_masks[pos_name]
            
            if valid_mask.sum() > 0:  # 有有效样本
                # 计算损失
                losses = self.ce_loss(logits, targets)  # [batch_size]
                
                # 只对有效位置计算损失
                valid_losses = losses[valid_mask]
                pos_loss = valid_losses.mean()
                
                # 应用位置权重
                weight = self.position_weights.get(pos_name, 1.0)
                weighted_loss = pos_loss * weight
                
                position_losses[pos_name] = pos_loss
                total_loss += weighted_loss
            else:
                position_losses[pos_name] = torch.tensor(0.0, device=targets.device)
        
        return total_loss, position_losses
