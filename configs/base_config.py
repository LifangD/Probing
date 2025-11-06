"""
P-probing实验的基础配置
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import json


@dataclass
class ModelConfig:
    """模型配置"""
    model_name: str = "gpt2"  # 支持 gpt2, gpt2-medium, gpt2-large, gpt2-xl 等
    model_path: Optional[str] = None  # 本地模型路径
    system_prompt: str = ""  # 系统提示词
    max_length: int = 1024  # 最大序列长度
    device: str = "cuda"  # 设备


@dataclass
class ProbingConfig:
    """P-probing配置"""
    embedding_rank: int = 2  # embedding层的rank-r更新维度
    probe_positions: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])  # 探测author token前N个位置
    dropout_rate: float = 0.1  # dropout率
    layer_norm: bool = True  # 是否使用layer normalization


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.3
    num_steps: int = 30000
    warmup_steps: int = 0
    lr_scheduler: str = "linear"  # linear, cosine, constant
    optimizer: str = "adamw"
    adam_epsilon: float = 1e-6
    gradient_clip_norm: float = 1.0
    eval_steps: int = 1000
    save_steps: int = 5000
    logging_steps: int = 100


@dataclass
class DataConfig:
    """数据配置"""
    data_path: str = ""  # jsonl数据文件路径
    train_split: float = 0.8  # 训练集比例
    val_split: float = 0.1    # 验证集比例
    test_split: float = 0.1   # 测试集比例
    min_author_samples: int = 5  # 每个作者最少样本数
    max_description_length: int = 512  # 描述最大长度


@dataclass
class ExperimentConfig:
    """实验配置"""
    experiment_name: str = "chinese_painting_author_probing"
    output_dir: str = "./results"
    seed: int = 42
    num_workers: int = 4
    
    model: ModelConfig = field(default_factory=ModelConfig)
    probing: ProbingConfig = field(default_factory=ProbingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def save(self, path: str):
        """保存配置到文件"""
        with open(path, 'w', encoding='utf-8') as f:
            # 转换为字典格式保存
            config_dict = {
                'model': self.model.__dict__,
                'probing': self.probing.__dict__,
                'training': self.training.__dict__,
                'data': self.data.__dict__,
                'experiment_name': self.experiment_name,
                'output_dir': self.output_dir,
                'seed': self.seed,
                'num_workers': self.num_workers
            }
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str):
        """从文件加载配置"""
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        config = cls()
        config.experiment_name = config_dict.get('experiment_name', config.experiment_name)
        config.output_dir = config_dict.get('output_dir', config.output_dir)
        config.seed = config_dict.get('seed', config.seed)
        config.num_workers = config_dict.get('num_workers', config.num_workers)
        
        # 更新子配置
        if 'model' in config_dict:
            for k, v in config_dict['model'].items():
                setattr(config.model, k, v)
        if 'probing' in config_dict:
            for k, v in config_dict['probing'].items():
                setattr(config.probing, k, v)
        if 'training' in config_dict:
            for k, v in config_dict['training'].items():
                setattr(config.training, k, v)
        if 'data' in config_dict:
            for k, v in config_dict['data'].items():
                setattr(config.data, k, v)
        
        return config


# 预定义的配置模板
def get_gpt2_small_config():
    """GPT2-small的配置"""
    config = ExperimentConfig()
    config.model.model_name = "gpt2"
    return config


def get_gpt2_medium_config():
    """GPT2-medium的配置"""
    config = ExperimentConfig()
    config.model.model_name = "gpt2-medium"
    return config


def get_chinese_painting_config():
    """国画作者识别的专用配置"""
    config = ExperimentConfig()
    config.experiment_name = "chinese_painting_author_probing"
    config.model.system_prompt = "你是一个专业的中国画专家，能够根据画作描述识别作者。"
    config.data.max_description_length = 512
    config.probing.probe_positions = [1, 2, 3, 4, 5, 10]  # 探测更多位置
    return config




