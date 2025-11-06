#!/usr/bin/env python3
"""
P-probing主实验脚本
"""
import os
import sys
import argparse
import logging
import random
import numpy as np
import torch
from transformers import AutoTokenizer
import json
from datetime import datetime

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'configs'))

from base_config import ExperimentConfig, get_chinese_painting_config
from data_loader import create_data_loaders
from probing_model import ProbingModel
from trainer import ProbingTrainer


def setup_logging(output_dir: str):
    """设置日志"""
    os.makedirs(output_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(output_dir, 'experiment.log')),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='P-probing实验')
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--data_path', type=str, required=True, help='数据文件路径(jsonl格式)')
    parser.add_argument('--output_dir', type=str, help='输出目录')
    parser.add_argument('--model_name', type=str, help='模型名称')
    parser.add_argument('--model_path', type=str, help='本地模型路径')
    parser.add_argument('--embedding_rank', type=int, help='embedding更新的rank')
    parser.add_argument('--probe_positions', type=str, help='探测位置，逗号分隔，如"1,2,3,4,5"')
    parser.add_argument('--batch_size', type=int, help='批次大小')
    parser.add_argument('--learning_rate', type=float, help='学习率')
    parser.add_argument('--num_steps', type=int, help='训练步数')
    parser.add_argument('--system_prompt', type=str, help='系统提示词')
    parser.add_argument('--seed', type=int, help='随机种子')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config and os.path.exists(args.config):
        config = ExperimentConfig.load(args.config)
    else:
        config = get_chinese_painting_config()
    
    # 命令行参数覆盖配置
    if args.data_path:
        config.data.data_path = args.data_path
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.model_name:
        config.model.model_name = args.model_name
    if args.model_path:
        config.model.model_path = args.model_path
    if args.embedding_rank:
        config.probing.embedding_rank = args.embedding_rank
    if args.probe_positions:
        config.probing.probe_positions = [int(x.strip()) for x in args.probe_positions.split(',')]
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if args.num_steps:
        config.training.num_steps = args.num_steps
    if args.system_prompt:
        config.model.system_prompt = args.system_prompt
    if args.seed:
        config.seed = args.seed
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.output_dir:
        config.output_dir = f"./results/{config.experiment_name}_{timestamp}"
    
    # 设置日志
    logger = setup_logging(config.output_dir)
    
    # 设置随机种子
    set_seed(config.seed)
    
    logger.info("="*50)
    logger.info("开始P-probing实验")
    logger.info("="*50)
    
    # 保存配置
    config.save(os.path.join(config.output_dir, 'config.json'))
    logger.info(f"配置已保存到: {config.output_dir}/config.json")
    
    # 打印关键配置
    logger.info("实验配置:")
    logger.info(f"  模型: {config.model.model_name}")
    logger.info(f"  数据: {config.data.data_path}")
    logger.info(f"  探测位置: {config.probing.probe_positions}")
    logger.info(f"  Embedding rank: {config.probing.embedding_rank}")
    logger.info(f"  批次大小: {config.training.batch_size}")
    logger.info(f"  学习率: {config.training.learning_rate}")
    logger.info(f"  训练步数: {config.training.num_steps}")
    
    # 检查数据文件
    if not os.path.exists(config.data.data_path):
        logger.error(f"数据文件不存在: {config.data.data_path}")
        return
    
    # 加载tokenizer
    logger.info("加载tokenizer...")
    if config.model.model_path:
        tokenizer = AutoTokenizer.from_pretrained(config.model.model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model.model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 创建数据加载器
    logger.info("创建数据加载器...")
    train_loader, val_loader, test_loader, dataset_info = create_data_loaders(
        data_path=config.data.data_path,
        tokenizer=tokenizer,
        config=config,
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        test_split=config.data.test_split
    )
    
    logger.info(f"数据集信息:")
    logger.info(f"  作者数量: {dataset_info['num_classes']}")
    logger.info(f"  训练样本: {dataset_info['train_size']}")
    logger.info(f"  验证样本: {dataset_info['val_size']}")
    logger.info(f"  测试样本: {dataset_info['test_size']}")
    
    # 保存数据集信息
    with open(os.path.join(config.output_dir, 'dataset_info.json'), 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    
    # 创建模型
    logger.info("创建P-probing模型...")
    model = ProbingModel(
        model_name=config.model.model_name,
        num_classes=dataset_info['num_classes'],
        probe_positions=config.probing.probe_positions,
        embedding_rank=config.probing.embedding_rank,
        use_layer_norm=config.probing.layer_norm,
        dropout_rate=config.probing.dropout_rate,
        model_path=config.model.model_path
    )
    
    # 创建训练器
    logger.info("创建训练器...")
    trainer = ProbingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        dataset_info=dataset_info,
        output_dir=config.output_dir
    )
    
    # 开始训练
    logger.info("开始训练...")
    test_results = trainer.train()
    
    # 保存最终结果
    final_results = {
        'test_results': test_results,
        'config': config.__dict__,
        'dataset_info': dataset_info
    }
    
    with open(os.path.join(config.output_dir, 'final_results.json'), 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info("="*50)
    logger.info("实验完成!")
    logger.info(f"最终测试准确率: {test_results['overall_accuracy']:.4f}")
    logger.info(f"结果保存在: {config.output_dir}")
    logger.info("="*50)


if __name__ == '__main__':
    main()
