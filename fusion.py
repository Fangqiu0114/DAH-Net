"""
晚期融合模块
支持sklearn模型概率与PyTorch模型概率的融合
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from typing import Tuple, Dict, Optional, Union
import logging
import pickle

logger = logging.getLogger(__name__)

class LateFusionProcessor:
    """晚期融合处理器"""
    
    def __init__(self, n_classes: int = 4):
        self.n_classes = n_classes
        self.fusion_model = None
        self.fusion_weights = None
        
    def equal_weight_fusion(self, 
                           proba1: np.ndarray, 
                           proba2: np.ndarray, 
                           weight1: float = 0.5) -> np.ndarray:
        """
        等权重融合
        
        Args:
            proba1: 通路1概率 (N, n_classes)
            proba2: 通路2概率 (N, n_classes)
            weight1: 通路1权重
            
        Returns:
            融合后的概率 (N, n_classes)
        """
        weight2 = 1.0 - weight1
        fused_proba = weight1 * proba1 + weight2 * proba2
        return fused_proba
    
    def logits_fusion(self, 
                     logits1: np.ndarray, 
                     logits2: np.ndarray, 
                     weight1: float = 0.5) -> np.ndarray:
        """
        对数几率融合
        
        Args:
            logits1: 通路1对数几率 (N, n_classes)
            logits2: 通路2对数几率 (N, n_classes)
            weight1: 通路1权重
            
        Returns:
            融合后的概率 (N, n_classes)
        """
        weight2 = 1.0 - weight1
        fused_logits = weight1 * logits1 + weight2 * logits2
        
        # 转换为概率
        exp_logits = np.exp(fused_logits - np.max(fused_logits, axis=1, keepdims=True))
        fused_proba = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        return fused_proba
    
    def train_fusion_model(self, 
                          proba1_train: np.ndarray,
                          proba2_train: np.ndarray,
                          y_train: np.ndarray,
                          method: str = 'logistic') -> Dict:
        """
        训练融合模型
        
        Args:
            proba1_train: 通路1训练集概率
            proba2_train: 通路2训练集概率
            y_train: 训练集标签
            method: 融合方法 ('logistic', 'grid_search')
            
        Returns:
            训练结果字典
        """
        if method == 'logistic':
            # 使用逻辑回归学习融合权重
            X_fusion = np.concatenate([proba1_train, proba2_train], axis=1)
            
            self.fusion_model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                multi_class='multinomial'
            )
            self.fusion_model.fit(X_fusion, y_train)
            
            # 计算训练准确率
            train_pred = self.fusion_model.predict(X_fusion)
            train_acc = accuracy_score(y_train, train_pred)
            
            logger.info(f"融合模型训练完成，训练准确率: {train_acc:.4f}")
            
            return {
                'method': 'logistic',
                'train_accuracy': train_acc,
                'model': self.fusion_model
            }
            
        elif method == 'grid_search':
            # 网格搜索最优权重
            best_weight = 0.5
            best_acc = 0.0
            
            weights = np.arange(0.0, 1.1, 0.1)
            
            for w1 in weights:
                fused_proba = self.equal_weight_fusion(proba1_train, proba2_train, w1)
                pred = np.argmax(fused_proba, axis=1)
                acc = accuracy_score(y_train, pred)
                
                if acc > best_acc:
                    best_acc = acc
                    best_weight = w1
            
            self.fusion_weights = {'pathway1': best_weight, 'pathway2': 1.0 - best_weight}
            
            logger.info(f"最优权重: 通路1={best_weight:.2f}, 通路2={1.0-best_weight:.2f}")
            logger.info(f"最优准确率: {best_acc:.4f}")
            
            return {
                'method': 'grid_search',
                'best_weights': self.fusion_weights,
                'best_accuracy': best_acc
            }
    
    def predict_fusion(self, 
                      proba1: np.ndarray, 
                      proba2: np.ndarray,
                      method: str = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        """
        融合预测
        
        Args:
            proba1: 通路1概率
            proba2: 通路2概率
            method: 融合方法 ('auto', 'logistic', 'weighted', 'equal')
            
        Returns:
            (融合概率, 预测标签)
        """
        if method == 'auto':
            if self.fusion_model is not None:
                method = 'logistic'
            elif self.fusion_weights is not None:
                method = 'weighted'
            else:
                method = 'equal'
        
        if method == 'logistic':
            if self.fusion_model is None:
                raise ValueError("融合模型未训练")
            
            X_fusion = np.concatenate([proba1, proba2], axis=1)
            fused_proba = self.fusion_model.predict_proba(X_fusion)
            
        elif method == 'weighted':
            if self.fusion_weights is None:
                raise ValueError("融合权重未设置")
            
            fused_proba = self.equal_weight_fusion(
                proba1, proba2, self.fusion_weights['pathway1']
            )
            
        elif method == 'equal':
            fused_proba = self.equal_weight_fusion(proba1, proba2, 0.5)
            
        else:
            raise ValueError(f"不支持的融合方法: {method}")
        
        pred_labels = np.argmax(fused_proba, axis=1)
        
        return fused_proba, pred_labels
    
    def evaluate_fusion_strategies(self, 
                                  proba1_val: np.ndarray,
                                  proba2_val: np.ndarray,
                                  y_val: np.ndarray) -> Dict:
        """
        评估不同融合策略
        
        Args:
            proba1_val: 通路1验证集概率
            proba2_val: 通路2验证集概率
            y_val: 验证集标签
            
        Returns:
            评估结果字典
        """
        results = {}
        
        # 单独通路性能
        pred1 = np.argmax(proba1_val, axis=1)
        pred2 = np.argmax(proba2_val, axis=1)
        
        results['pathway1_only'] = {
            'accuracy': accuracy_score(y_val, pred1),
            'predictions': pred1
        }
        
        results['pathway2_only'] = {
            'accuracy': accuracy_score(y_val, pred2),
            'predictions': pred2
        }
        
        # 等权重融合
        fused_proba_equal = self.equal_weight_fusion(proba1_val, proba2_val, 0.5)
        pred_equal = np.argmax(fused_proba_equal, axis=1)
        
        results['equal_weight'] = {
            'accuracy': accuracy_score(y_val, pred_equal),
            'predictions': pred_equal,
            'probabilities': fused_proba_equal
        }
        
        # 如果有训练好的融合模型
        if self.fusion_model is not None:
            fused_proba_lr, pred_lr = self.predict_fusion(proba1_val, proba2_val, 'logistic')
            results['logistic_fusion'] = {
                'accuracy': accuracy_score(y_val, pred_lr),
                'predictions': pred_lr,
                'probabilities': fused_proba_lr
            }
        
        # 如果有最优权重
        if self.fusion_weights is not None:
            fused_proba_weighted, pred_weighted = self.predict_fusion(proba1_val, proba2_val, 'weighted')
            results['weighted_fusion'] = {
                'accuracy': accuracy_score(y_val, pred_weighted),
                'predictions': pred_weighted,
                'probabilities': fused_proba_weighted
            }
        
        return results
    
    def save_fusion_model(self, save_path: str):
        """保存融合模型"""
        fusion_data = {
            'fusion_model': self.fusion_model,
            'fusion_weights': self.fusion_weights,
            'n_classes': self.n_classes
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(fusion_data, f)
        
        logger.info(f"融合模型已保存到: {save_path}")
    
    def load_fusion_model(self, load_path: str):
        """加载融合模型"""
        with open(load_path, 'rb') as f:
            fusion_data = pickle.load(f)
        
        self.fusion_model = fusion_data['fusion_model']
        self.fusion_weights = fusion_data['fusion_weights']
        self.n_classes = fusion_data['n_classes']
        
        logger.info(f"融合模型已从{load_path}加载")


class SklearnPyTorchBridge:
    """sklearn和PyTorch模型的桥接器"""
    
    def __init__(self, sklearn_model_path: str):
        self.sklearn_model_path = sklearn_model_path
        self.sklearn_model = None
        self.load_sklearn_model()
    
    def load_sklearn_model(self):
        """加载sklearn模型"""
        with open(self.sklearn_model_path, 'rb') as f:
            self.sklearn_model = pickle.load(f)
        logger.info(f"sklearn模型已加载: {self.sklearn_model_path}")
    
    def get_sklearn_probabilities(self, X_tabular: np.ndarray) -> np.ndarray:
        """获取sklearn模型的概率输出"""
        if self.sklearn_model is None:
            raise ValueError("sklearn模型未加载")
        
        probabilities = self.sklearn_model.predict_proba(X_tabular)
        return probabilities
    
    def get_pytorch_probabilities(self, 
                                 model: nn.Module, 
                                 X_connectivity: torch.Tensor,
                                 device: str = 'cpu') -> np.ndarray:
        """获取PyTorch模型的概率输出"""
        model.eval()
        model = model.to(device)
        X_connectivity = X_connectivity.to(device)
        
        with torch.no_grad():
            logits = model(X_connectivity)
            probabilities = torch.softmax(logits, dim=1)
            probabilities = probabilities.cpu().numpy()
        
        return probabilities


def test_fusion():
    """测试融合模块"""
    # 创建模拟数据
    n_samples = 100
    n_classes = 4
    
    # 模拟两个通路的概率输出
    np.random.seed(42)
    proba1 = np.random.dirichlet(np.ones(n_classes), n_samples)
    proba2 = np.random.dirichlet(np.ones(n_classes), n_samples)
    y_true = np.random.randint(0, n_classes, n_samples)
    
    # 创建融合处理器
    fusion_processor = LateFusionProcessor(n_classes=n_classes)
    
    # 测试等权重融合
    fused_equal = fusion_processor.equal_weight_fusion(proba1, proba2)
    pred_equal = np.argmax(fused_equal, axis=1)
    acc_equal = accuracy_score(y_true, pred_equal)
    print(f"等权重融合准确率: {acc_equal:.4f}")
    
    # 训练融合模型
    train_result = fusion_processor.train_fusion_model(proba1, proba2, y_true, method='grid_search')
    print(f"网格搜索结果: {train_result}")
    
    # 评估融合策略
    results = fusion_processor.evaluate_fusion_strategies(proba1, proba2, y_true)
    
    print("\n融合策略评估结果:")
    for strategy, result in results.items():
        print(f"{strategy}: {result['accuracy']:.4f}")
    
    print("融合模块测试完成!")


if __name__ == "__main__":
    test_fusion()
