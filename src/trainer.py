"""
P-probing训练器
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
import os
import json
import logging
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from .probing_model import ProbingModel, ProbingLoss

logger = logging.getLogger(__name__)


class ProbingTrainer:
    """P-probing训练器"""
    
    def __init__(
        self,
        model: ProbingModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config,
        dataset_info: Dict,
        output_dir: str
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.dataset_info = dataset_info
        self.output_dir = output_dir
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置设备
        self.device = torch.device(config.model.device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # 设置优化器
        self.optimizer = self._setup_optimizer()
        
        # 设置学习率调度器
        self.scheduler = self._setup_scheduler()
        
        # 设置损失函数
        self.criterion = ProbingLoss(config.probing.probe_positions)
        
        # 训练状态
        self.global_step = 0
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_accuracies = []
        
        logger.info(f"训练器初始化完成，设备: {self.device}")
        logger.info(f"模型参数: {self.model.count_trainable_parameters():,}")
    
    def _setup_optimizer(self):
        """设置优化器"""
        trainable_params = self.model.get_trainable_parameters()
        
        if self.config.training.optimizer.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                eps=self.config.training.adam_epsilon
            )
        else:
            raise ValueError(f"不支持的优化器: {self.config.training.optimizer}")
        
        return optimizer
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        total_steps = self.config.training.num_steps
        warmup_steps = self.config.training.warmup_steps
        
        if self.config.training.lr_scheduler == 'linear':
            scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        elif self.config.training.lr_scheduler == 'cosine':
            scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        elif self.config.training.lr_scheduler == 'constant':
            scheduler = None
        else:
            raise ValueError(f"不支持的调度器: {self.config.training.lr_scheduler}")
        
        return scheduler
    
    def train(self):
        """训练模型"""
        logger.info("开始训练...")
        
        self.model.train()
        train_iterator = iter(self.train_loader)
        
        progress_bar = tqdm(range(self.config.training.num_steps), desc="训练进度")
        
        for step in progress_bar:
            try:
                batch = next(train_iterator)
            except StopIteration:
                train_iterator = iter(self.train_loader)
                batch = next(train_iterator)
            
            # 移动数据到设备
            batch = self._move_batch_to_device(batch)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            predictions = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                probe_positions={k: v['probe_positions'] for k, v in batch['probe_data'].items()},
                valid_masks={k: v['valid_mask'] for k, v in batch['probe_data'].items()}
            )
            
            # 计算损失
            total_loss, position_losses = self.criterion(
                predictions=predictions,
                targets=batch['author_ids'],
                valid_masks={k: v['valid_mask'] for k, v in batch['probe_data'].items()}
            )
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            if self.config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.get_trainable_parameters(),
                    self.config.training.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            self.global_step += 1
            self.train_losses.append(total_loss.item())
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
            })
            
            # 记录日志
            if step % self.config.training.logging_steps == 0:
                self._log_training_step(step, total_loss.item(), position_losses)
            
            # 验证
            if step % self.config.training.eval_steps == 0 and step > 0:
                val_results = self.evaluate(self.val_loader, "验证")
                self.val_accuracies.append(val_results['overall_accuracy'])
                
                # 保存最佳模型
                if val_results['overall_accuracy'] > self.best_val_acc:
                    self.best_val_acc = val_results['overall_accuracy']
                    self._save_model('best_model.pt')
                    logger.info(f"保存最佳模型，验证准确率: {self.best_val_acc:.4f}")
                
                self.model.train()
            
            # 保存检查点
            if step % self.config.training.save_steps == 0 and step > 0:
                self._save_checkpoint(step)
        
        logger.info("训练完成!")
        
        # 最终测试
        logger.info("开始最终测试...")
        self._load_model('best_model.pt')
        test_results = self.evaluate(self.test_loader, "测试")
        
        # 保存训练历史
        self._save_training_history()
        
        return test_results
    
    def evaluate(self, dataloader: DataLoader, split_name: str = "评估") -> Dict:
        """评估模型"""
        self.model.eval()
        
        all_predictions = {f'pos_{pos}': [] for pos in self.config.probing.probe_positions}
        all_targets = []
        all_valid_masks = {f'pos_{pos}': [] for pos in self.config.probing.probe_positions}
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"{split_name}评估"):
                batch = self._move_batch_to_device(batch)
                
                predictions = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    probe_positions={k: v['probe_positions'] for k, v in batch['probe_data'].items()},
                    valid_masks={k: v['valid_mask'] for k, v in batch['probe_data'].items()}
                )
                
                # 计算损失
                loss, _ = self.criterion(
                    predictions=predictions,
                    targets=batch['author_ids'],
                    valid_masks={k: v['valid_mask'] for k, v in batch['probe_data'].items()}
                )
                
                total_loss += loss.item()
                num_batches += 1
                
                # 收集预测结果
                for pos_name, logits in predictions.items():
                    preds = torch.argmax(logits, dim=-1)
                    all_predictions[pos_name].extend(preds.cpu().numpy())
                    all_valid_masks[pos_name].extend(batch['probe_data'][pos_name]['valid_mask'].cpu().numpy())
                
                all_targets.extend(batch['author_ids'].cpu().numpy())
        
        # 计算指标
        results = self._compute_metrics(all_predictions, all_targets, all_valid_masks)
        results['loss'] = total_loss / num_batches
        
        # 记录结果
        logger.info(f"{split_name}结果:")
        logger.info(f"  损失: {results['loss']:.4f}")
        logger.info(f"  整体准确率: {results['overall_accuracy']:.4f}")
        
        for pos_name, acc in results['position_accuracies'].items():
            logger.info(f"  {pos_name}准确率: {acc:.4f}")
        
        return results
    
    def _compute_metrics(self, predictions: Dict, targets: List, valid_masks: Dict) -> Dict:
        """计算评估指标"""
        results = {
            'position_accuracies': {},
            'position_reports': {}
        }
        
        # 计算每个位置的准确率
        all_valid_preds = []
        all_valid_targets = []
        
        for pos_name in predictions.keys():
            preds = np.array(predictions[pos_name])
            masks = np.array(valid_masks[pos_name])
            tgts = np.array(targets)
            
            if masks.sum() > 0:  # 有有效预测
                valid_preds = preds[masks]
                valid_targets = tgts[masks]
                
                acc = accuracy_score(valid_targets, valid_preds)
                results['position_accuracies'][pos_name] = acc
                
                # 生成分类报告
                if len(np.unique(valid_targets)) > 1:  # 确保有多个类别
                    report = classification_report(
                        valid_targets, valid_preds,
                        target_names=[self.dataset_info['id_to_author'][i] 
                                    for i in range(self.dataset_info['num_classes'])],
                        output_dict=True,
                        zero_division=0
                    )
                    results['position_reports'][pos_name] = report
                
                # 收集所有有效预测用于计算整体准确率
                all_valid_preds.extend(valid_preds)
                all_valid_targets.extend(valid_targets)
            else:
                results['position_accuracies'][pos_name] = 0.0
        
        # 计算整体准确率
        if len(all_valid_preds) > 0:
            results['overall_accuracy'] = accuracy_score(all_valid_targets, all_valid_preds)
        else:
            results['overall_accuracy'] = 0.0
        
        return results
    
    def _move_batch_to_device(self, batch):
        """将batch移动到设备"""
        device_batch = {}
        for key, value in batch.items():
            if key == 'probe_data':
                device_batch[key] = {}
                for pos_name, pos_data in value.items():
                    device_batch[key][pos_name] = {}
                    for k, v in pos_data.items():
                        if isinstance(v, torch.Tensor):
                            device_batch[key][pos_name][k] = v.to(self.device)
                        else:
                            device_batch[key][pos_name][k] = v
            elif isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        
        return device_batch
    
    def _log_training_step(self, step: int, loss: float, position_losses: Dict):
        """记录训练步骤"""
        log_info = {
            'step': step,
            'total_loss': loss,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        for pos_name, pos_loss in position_losses.items():
            log_info[f'loss_{pos_name}'] = pos_loss.item()
        
        # 可以在这里添加tensorboard或wandb记录
        
    def _save_model(self, filename: str):
        """保存模型"""
        model_path = os.path.join(self.output_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'global_step': self.global_step,
            'best_val_acc': self.best_val_acc,
            'config': self.config
        }, model_path)
    
    def _load_model(self, filename: str):
        """加载模型"""
        model_path = os.path.join(self.output_dir, filename)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"加载模型: {model_path}")
    
    def _save_checkpoint(self, step: int):
        """保存检查点"""
        checkpoint_path = os.path.join(self.output_dir, f'checkpoint_step_{step}.pt')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'global_step': self.global_step,
            'best_val_acc': self.best_val_acc,
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies
        }, checkpoint_path)
        logger.info(f"保存检查点: {checkpoint_path}")
    
    def _save_training_history(self):
        """保存训练历史"""
        history = {
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies,
            'best_val_acc': self.best_val_acc,
            'global_steps': self.global_step
        }
        
        history_path = os.path.join(self.output_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        
        # 绘制训练曲线
        self._plot_training_curves()
    
    def _plot_training_curves(self):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 训练损失
        ax1.plot(self.train_losses)
        ax1.set_title('训练损失')
        ax1.set_xlabel('步骤')
        ax1.set_ylabel('损失')
        ax1.grid(True)
        
        # 验证准确率
        if self.val_accuracies:
            eval_steps = list(range(self.config.training.eval_steps, 
                                  len(self.val_accuracies) * self.config.training.eval_steps + 1,
                                  self.config.training.eval_steps))
            ax2.plot(eval_steps, self.val_accuracies)
            ax2.set_title('验证准确率')
            ax2.set_xlabel('步骤')
            ax2.set_ylabel('准确率')
            ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("训练曲线已保存")




