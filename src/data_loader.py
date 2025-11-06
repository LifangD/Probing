"""
国画作者识别数据加载器
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict, Tuple, Optional
import random
from collections import defaultdict, Counter
import logging

logger = logging.getLogger(__name__)


class ChinesePaintingDataset(Dataset):
    """国画数据集"""
    
    def __init__(
        self, 
        data_path: str,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        min_author_samples: int = 5,
        system_prompt: str = ""
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt
        
        # 加载和预处理数据
        self.data, self.author_to_id, self.id_to_author = self._load_and_process_data(
            data_path, min_author_samples
        )
        
        logger.info(f"加载了 {len(self.data)} 个样本，{len(self.author_to_id)} 个作者")
        
    def _load_and_process_data(self, data_path: str, min_author_samples: int):
        """加载并预处理数据"""
        # 读取jsonl文件
        raw_data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                if 'description' in item and 'author' in item:
                    raw_data.append(item)
        
        logger.info(f"原始数据: {len(raw_data)} 个样本")
        
        # 统计每个作者的样本数
        author_counts = Counter(item['author'] for item in raw_data)
        valid_authors = {author for author, count in author_counts.items() 
                        if count >= min_author_samples}
        
        logger.info(f"有效作者: {len(valid_authors)} 个 (每个至少{min_author_samples}个样本)")
        
        # 过滤数据
        filtered_data = [item for item in raw_data if item['author'] in valid_authors]
        
        # 创建作者到ID的映射
        authors = sorted(list(valid_authors))
        author_to_id = {author: idx for idx, author in enumerate(authors)}
        id_to_author = {idx: author for author, idx in author_to_id.items()}
        
        return filtered_data, author_to_id, id_to_author
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        description = item['description']
        author = item['author']
        author_id = self.author_to_id[author]
        
        # 构建输入文本
        if self.system_prompt:
            text = f"{self.system_prompt}\n\n描述: {description}\n作者: {author}"
        else:
            text = f"描述: {description}\n作者: {author}"
        
        # 分词
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 找到作者token的位置
        author_tokens = self.tokenizer.encode(author, add_special_tokens=False)
        author_positions = self._find_author_positions(
            encoding['input_ids'].squeeze(), 
            author_tokens
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'author_id': torch.tensor(author_id, dtype=torch.long),
            'author_positions': torch.tensor(author_positions, dtype=torch.long),
            'author': author,
            'description': description
        }
    
    def _find_author_positions(self, input_ids: torch.Tensor, author_tokens: List[int]) -> List[int]:
        """找到作者token在序列中的位置"""
        input_ids_list = input_ids.tolist()
        positions = []
        
        # 寻找作者token序列的起始位置
        for i in range(len(input_ids_list) - len(author_tokens) + 1):
            if input_ids_list[i:i+len(author_tokens)] == author_tokens:
                positions.extend(range(i, i + len(author_tokens)))
                break
        
        return positions if positions else [-1]  # 如果没找到，返回[-1]
    
    def get_num_classes(self):
        """获取分类数量（作者数量）"""
        return len(self.author_to_id)
    
    def get_author_info(self):
        """获取作者信息"""
        return self.author_to_id, self.id_to_author


class ProbingDataCollator:
    """P-probing数据整理器"""
    
    def __init__(self, probe_positions: List[int]):
        self.probe_positions = probe_positions
    
    def __call__(self, batch):
        """整理batch数据"""
        batch_size = len(batch)
        max_seq_len = batch[0]['input_ids'].size(0)
        
        # 准备基础数据
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        author_ids = torch.stack([item['author_id'] for item in batch])
        
        # 为每个探测位置准备数据
        probe_data = {}
        for pos in self.probe_positions:
            probe_data[f'pos_{pos}'] = {
                'input_ids': input_ids.clone(),
                'attention_mask': attention_mask.clone(),
                'probe_positions': [],
                'valid_mask': []
            }
        
        # 处理每个样本的探测位置
        for i, item in enumerate(batch):
            author_positions = item['author_positions'].tolist()
            
            if author_positions == [-1]:  # 没找到作者token
                # 对所有探测位置都标记为无效
                for pos in self.probe_positions:
                    probe_data[f'pos_{pos}']['probe_positions'].append(-1)
                    probe_data[f'pos_{pos}']['valid_mask'].append(False)
            else:
                first_author_pos = min(author_positions)
                
                for pos in self.probe_positions:
                    probe_pos = first_author_pos - pos
                    if probe_pos >= 0:
                        probe_data[f'pos_{pos}']['probe_positions'].append(probe_pos)
                        probe_data[f'pos_{pos}']['valid_mask'].append(True)
                    else:
                        probe_data[f'pos_{pos}']['probe_positions'].append(-1)
                        probe_data[f'pos_{pos}']['valid_mask'].append(False)
        
        # 转换为tensor
        for pos in self.probe_positions:
            probe_data[f'pos_{pos}']['probe_positions'] = torch.tensor(
                probe_data[f'pos_{pos}']['probe_positions'], dtype=torch.long
            )
            probe_data[f'pos_{pos}']['valid_mask'] = torch.tensor(
                probe_data[f'pos_{pos}']['valid_mask'], dtype=torch.bool
            )
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'author_ids': author_ids,
            'probe_data': probe_data,
            'authors': [item['author'] for item in batch],
            'descriptions': [item['description'] for item in batch]
        }


def create_data_loaders(
    data_path: str,
    tokenizer: AutoTokenizer,
    config,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """创建训练、验证和测试数据加载器"""
    
    # 创建完整数据集
    full_dataset = ChinesePaintingDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_length=config.data.max_description_length,
        min_author_samples=config.data.min_author_samples,
        system_prompt=config.model.system_prompt
    )
    
    # 按作者分层划分数据集
    author_to_id, id_to_author = full_dataset.get_author_info()
    author_samples = defaultdict(list)
    
    for idx, item in enumerate(full_dataset.data):
        author_samples[item['author']].append(idx)
    
    train_indices, val_indices, test_indices = [], [], []
    
    for author, indices in author_samples.items():
        random.shuffle(indices)
        n = len(indices)
        n_train = int(n * train_split)
        n_val = int(n * val_split)
        
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])
    
    # 创建子数据集
    train_data = [full_dataset.data[i] for i in train_indices]
    val_data = [full_dataset.data[i] for i in val_indices]
    test_data = [full_dataset.data[i] for i in test_indices]
    
    # 创建数据集对象
    train_dataset = ChinesePaintingDataset.__new__(ChinesePaintingDataset)
    train_dataset.__dict__.update(full_dataset.__dict__)
    train_dataset.data = train_data
    
    val_dataset = ChinesePaintingDataset.__new__(ChinesePaintingDataset)
    val_dataset.__dict__.update(full_dataset.__dict__)
    val_dataset.data = val_data
    
    test_dataset = ChinesePaintingDataset.__new__(ChinesePaintingDataset)
    test_dataset.__dict__.update(full_dataset.__dict__)
    test_dataset.data = test_data
    
    # 创建数据整理器
    collator = ProbingDataCollator(config.probing.probe_positions)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collator
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collator
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collator
    )
    
    dataset_info = {
        'num_classes': full_dataset.get_num_classes(),
        'author_to_id': author_to_id,
        'id_to_author': id_to_author,
        'train_size': len(train_data),
        'val_size': len(val_data),
        'test_size': len(test_data)
    }
    
    logger.info(f"数据集划分完成: 训练集{len(train_data)}, 验证集{len(val_data)}, 测试集{len(test_data)}")
    
    return train_loader, val_loader, test_loader, dataset_info




