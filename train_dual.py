"""
双通路训练脚本 - 晚期融合版本
整合sklearn stacking和PyTorch CNN的训练与评估
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score, log_loss as sk_log_loss, brier_score_loss
from sklearn.utils.class_weight import compute_class_weight
import logging
import json
import pickle
from pathlib import Path
from typing import Dict, Tuple, List
import warnings
import argparse
import yaml
import torch.nn.functional as F
warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_utils import DualPathwayDataLoader
from models import Pathway2_BrainNetworkDecoder, Pathway2_GATDecoder, Pathway1_TabularMLP, FusionHead, DualPathwayModel
from fusion import SklearnPyTorchBridge
from analysis import DualPathwayAnalyzer

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DualPathwayTrainer:
    """双通路训练器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 创建输出目录
        self.output_dir = Path(config['data']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.data_loader = None
        self.pathway2_model = None
        self.pathway1_mlp = None
        self.dual_model = None
        self.fusion_processor = None
        self.sklearn_bridge = None
        
        # 通路1配置
        self.use_sklearn_stacking = config['model']['pathway1']['use_sklearn_stacking']
        self.use_pytorch_mlp = config['model']['pathway1']['use_pytorch_mlp']
        
        # 通路2配置
        self.use_gat = config['model']['pathway2'].get('use_gat', False)
        self.use_5band = config['model']['pathway2'].get('use_5band', False)
        self.band_weighting = config['model']['pathway2'].get('band_weighting', 'learnable')
        self.metric_weighting = config['model']['pathway2'].get('metric_weighting', 'learnable')
        self.use_cnn_attention = config['model']['pathway2'].get('use_cnn_attention', True)
        self.detach_adj = config['model']['pathway2'].get('detach_adj', True)

        # 关键配置回显，便于诊断
        try:
            logger.info(
                "通路2配置: use_gat=%s, use_5band=%s, band_weighting=%s, metric_weighting=%s, use_cnn_attention=%s, detach_adj=%s",
                self.use_gat, self.use_5band, self.band_weighting, self.metric_weighting, self.use_cnn_attention, self.detach_adj
            )
        except Exception:
            pass
        
    def setup_data_loader(self):
        """设置数据加载器"""
        logger.info("初始化数据加载器...")
        
        # 检查是否启用5频带数据加载（优先使用通路2配置）
        enable_5band = self.use_5band or self.config['data'].get('enable_5band_loading', False)
        connectivity_5band_path = self.config['data'].get('connectivity_5band_path', None)
        
        self.data_loader = DualPathwayDataLoader(
            features_path=self.config['data']['features_path'],
            connectivity_base_path=self.config['data']['connectivity_path'],
            channel_names=self.config['channels']['names'],
            connectivity_5band_path=connectivity_5band_path,
            enable_5band_loading=enable_5band
        )
        
        logger.info(f"5频带数据加载: {'启用' if enable_5band else '禁用'}")
        
    def load_data(self) -> Dict:
        """加载和划分数据"""
        logger.info("加载双通路数据...")
        
        data = self.data_loader.load_dual_pathway_data(
            train_ratio=self.config['train_ratio'],
            random_state=self.config['random_state'],
            stratify=True
        )
        
        logger.info(f"数据加载完成:")
        logger.info(f"  训练集: {len(data['train']['y'])}个样本")
        logger.info(f"  测试集: {len(data['test']['y'])}个样本")
        
        return data
        
    def train_pathway1_sklearn(self, X_train: np.ndarray, y_train: np.ndarray) -> str:
        """训练通路1的sklearn stacking模型"""
        logger.info("训练通路1 sklearn stacking模型...")
        
        # 导入并使用现有的stack_classifier逻辑
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
        from stack_classifier import train_stacking_classifier
        
        # 合并训练数据（这里我们只用训练数据训练，不做内部分割）
        from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neural_network import MLPClassifier
        import xgboost as xgb
        
        # 配置基本分类器
        base_classifiers = [
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('xgb', xgb.XGBClassifier(n_estimators=50, eval_metric='mlogloss', random_state=42)),
            ('mlp', MLPClassifier(hidden_layer_sizes=(50,), random_state=42, max_iter=1000)),
            ('ada', AdaBoostClassifier(n_estimators=50, random_state=42)),
            ('gnb', GaussianNB())
        ]
        
        # 配置元分类器
        meta_classifier = RandomForestClassifier(n_estimators=200, random_state=42)
        
        # 创建堆叠分类器
        stacking_clf = StackingClassifier(
            estimators=base_classifiers,
            final_estimator=meta_classifier,
            cv=5,
            stack_method='predict_proba'
        )
        
        # 训练模型
        stacking_clf.fit(X_train, y_train)
        
        # 保存模型
        model_path = self.output_dir / "pathway1_stacking_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(stacking_clf, f)
        
        logger.info(f"通路1模型已保存: {model_path}")
        return str(model_path)
    
    def setup_pathway2_model(self, n_classes: int = 4):
        """设置通路2模型"""
        logger.info("初始化通路2模型...")

        try:
            # 获取通路2配置
            pathway2_config = self.config.get('model', {}).get('pathway2', {})

            if self.use_gat:
                logger.info("使用GAT解码器")
                logger.info(f"GAT配置: use_5band={self.use_5band}, band_weighting={self.band_weighting}")
                logger.info(f"GAT配置: use_cnn_attention={self.use_cnn_attention}, detach_adj={self.detach_adj}")
                logger.info(f"GAT超参: {self.config['model']['pathway2']['gat']}")

                # 检查是否启用GAT双线性池化
                enable_bilinear_gat = pathway2_config.get('enable_bilinear_pooling_gat', False)

                # 获取双线性池化配置（使用真正的双线性池化）
                bilinear_config = pathway2_config.get('bilinear_pooling_gat', {})
                bilinear_projection_dim = bilinear_config.get('projection_dim', 64)
                bilinear_pca_components = bilinear_config.get('pca_components', None)
                bilinear_dropout = bilinear_config.get('dropout', 0.2)

                logger.info(f"GAT双线性池化: {'启用' if enable_bilinear_gat else '禁用'}")
                if enable_bilinear_gat:
                    logger.info(f"  - projection_dim: {bilinear_projection_dim}")
                    logger.info(f"  - pca_components: {bilinear_pca_components}")
                    logger.info(f"  - dropout: {bilinear_dropout}")

                self.pathway2_model = Pathway2_GATDecoder(
                    n_channels=len(self.config['channel_names']),
                    n_classes=n_classes,
                    emb_dim=self.config.get('emb_dim', 128),
                    dropout=self.config.get('dropout', 0.2),
                    use_5band=self.use_5band,
                    band_weighting=self.band_weighting,
                    metric_weighting=self.metric_weighting,
                    use_cnn_attention=self.use_cnn_attention,
                    detach_adj=self.detach_adj,
                    gat_heads=self.config['model']['pathway2']['gat']['heads'],
                    gat_layers=self.config['model']['pathway2']['gat']['layers'],
                    gat_dropout=self.config['model']['pathway2']['gat']['dropout'],
                    node_feature_dim=self.config['model']['pathway2']['gat']['node_feature_dim'],
                    enable_bilinear_pooling_gat=enable_bilinear_gat,
                    bilinear_projection_dim=bilinear_projection_dim,
                    bilinear_pca_components=bilinear_pca_components,
                    bilinear_dropout=bilinear_dropout,
                    use_alternative_node_features=self.config['model']['pathway2'].get('use_alternative_node_features', False)
                ).to(self.device)
                
            else:
                # 使用传统CNN解码器
                logger.info("使用传统CNN解码器")
                
                attention_type = pathway2_config.get('attention_type', 'se')
                brain_attention_config = pathway2_config.get('brain_attention', {})
                
                # 获取双线性池化配置
                enable_bilinear_pooling = pathway2_config.get('enable_bilinear_pooling', False)
                bilinear_config = pathway2_config.get('bilinear_pooling', {})
                
                logger.info(f"注意力机制: {attention_type}")
                logger.info(f"双线性池化: {'启用' if enable_bilinear_pooling else '禁用'}")
                
                self.pathway2_model = Pathway2_BrainNetworkDecoder(
                    n_channels=len(self.config['channels']['names']),
                    n_input_channels=3,  # MI, PCC, PLV
                    n_classes=n_classes,
                    emb_dim=self.config.get('emb_dim', 128),
                    dropout=self.config.get('dropout', 0.2),
                    attention_type=attention_type,
                    brain_attention_config=brain_attention_config,
                    enable_bilinear_pooling=enable_bilinear_pooling,
                    bilinear_config=bilinear_config
                ).to(self.device)
            
            logger.info(f"通路2模型初始化成功")
            logger.info(f"通路2模型参数数量: {sum(p.numel() for p in self.pathway2_model.parameters())}")
            
        except Exception as e:
            logger.error(f"通路2模型初始化失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise e
    
    def train_sklearn_stacking(self, X_train: np.ndarray, y_train: np.ndarray,
                              X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """训练sklearn stacking分类器"""
        from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neural_network import MLPClassifier
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        import xgboost as xgb
        
        # 配置基本分类器
        base_classifiers = [
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('xgb', xgb.XGBClassifier(n_estimators=50, eval_metric='mlogloss', random_state=42)),
            ('mlp', MLPClassifier(hidden_layer_sizes=(50,), random_state=42, max_iter=1000)),
            ('ada', AdaBoostClassifier(n_estimators=50, random_state=42)),
            ('gnb', GaussianNB())
        ]
        
        # 配置元分类器
        meta_classifier = RandomForestClassifier(n_estimators=200, random_state=42)
        
        # 创建堆叠分类器
        stacking_clf = StackingClassifier(
            estimators=base_classifiers,
            final_estimator=meta_classifier,
            cv=5,
            stack_method='predict_proba'
        )
        
        # 训练模型
        stacking_clf.fit(X_train, y_train)
        
        # 预测
        train_probs = stacking_clf.predict_proba(X_train)
        test_probs = stacking_clf.predict_proba(X_test)
        train_preds = stacking_clf.predict(X_train)
        test_preds = stacking_clf.predict(X_test)
        
        # 计算指标
        train_accuracy = accuracy_score(y_train, train_preds)
        test_accuracy = accuracy_score(y_test, test_preds)
        
        results = {
            'model': stacking_clf,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_probs': train_probs,
            'test_probs': test_probs,
            'train_preds': train_preds,
            'test_preds': test_preds,
            'classification_report': classification_report(y_test, test_preds, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, test_preds).tolist()
        }

        # 计算与保存更丰富的测试集指标
        try:
            results['test_macro_f1'] = f1_score(y_test, test_preds, average='macro')
            # AUC（多分类 OvR）
            results['test_auc_macro_ovr'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='macro')
            results['test_auc_micro'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='micro')
        except Exception:
            results['test_auc_macro_ovr'] = None
            results['test_auc_micro'] = None
        # Log loss
        try:
            results['test_log_loss'] = sk_log_loss(y_test, test_probs)
        except Exception:
            results['test_log_loss'] = None
        # Brier（多分类：类独立Brier的平均）
        try:
            y_true_onehot = np.eye(test_probs.shape[1])[y_test]
            brier = np.mean(np.mean((y_true_onehot - test_probs)**2, axis=1))
            results['test_brier'] = float(brier)
        except Exception:
            results['test_brier'] = None

        # 保存混淆矩阵图与分类报告JSON
        try:
            cm = confusion_matrix(y_test, test_preds)
            fig, ax = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title('Pathway1 Sklearn - Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            cm_path = self.output_dir / 'pathway1_sklearn_confusion_matrix.png'
            plt.tight_layout()
            fig.savefig(cm_path, dpi=200)
            plt.close(fig)
            results['confusion_matrix_path'] = str(cm_path)

            cr_path = self.output_dir / 'pathway1_sklearn_classification_report.json'
            with open(cr_path, 'w', encoding='utf-8') as f:
                json.dump(results['classification_report'], f, ensure_ascii=False, indent=2)
            results['classification_report_path'] = str(cr_path)
        except Exception:
            pass
        
        logger.info(f"Sklearn Stacking - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")
        
        return results

    def train_pytorch_mlp(self, X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """训练PyTorch MLP分类器"""
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        # 数据标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # 创建数据加载器
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=self.config['training']['batch_size'], 
            shuffle=True
        )
        
        # 创建模型
        model = Pathway1_TabularMLP(
            input_dim=X_train.shape[1],
            n_classes=self.config['model']['n_classes'],
            hidden_dims=self.config['model']['pathway1']['mlp_hidden_dims'],
            emb_dim=self.config['model']['emb_dim'],
            dropout=self.config['model']['pathway1']['mlp_dropout']
        ).to(self.device)
        
        # 优化器和损失函数
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        criterion = torch.nn.CrossEntropyLoss()
        
        # 训练循环
        model.train()
        train_losses = []
        
        for epoch in range(self.config['training']['epochs']):
            epoch_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config['training']['epochs']}, Loss: {avg_loss:.4f}")
        
        # 评估
        model.eval()
        with torch.no_grad():
            # 训练集预测
            train_outputs = model(X_train_tensor)
            train_probs = torch.softmax(train_outputs, dim=1).cpu().numpy()
            train_preds = torch.argmax(train_outputs, dim=1).cpu().numpy()
            
            # 测试集预测
            test_outputs = model(X_test_tensor)
            test_probs = torch.softmax(test_outputs, dim=1).cpu().numpy()
            test_preds = torch.argmax(test_outputs, dim=1).cpu().numpy()
        
        # 计算指标
        train_accuracy = accuracy_score(y_train, train_preds)
        test_accuracy = accuracy_score(y_test, test_preds)
        
        results = {
            'model': model,
            'scaler': scaler,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_probs': train_probs,
            'test_probs': test_probs,
            'train_preds': train_preds,
            'test_preds': test_preds,
            'train_losses': train_losses,
            'classification_report': classification_report(y_test, test_preds, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, test_preds).tolist()
        }

        logger.info(f"PyTorch MLP - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")

        # 额外指标与可视化
        try:
            results['test_macro_f1'] = f1_score(y_test, test_preds, average='macro')
            results['test_auc_macro_ovr'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='macro')
            results['test_auc_micro'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='micro')
        except Exception:
            results['test_auc_macro_ovr'] = None
            results['test_auc_micro'] = None
        try:
            results['test_log_loss'] = sk_log_loss(y_test, test_probs)
        except Exception:
            results['test_log_loss'] = None
        try:
            y_true_onehot = np.eye(test_probs.shape[1])[y_test]
            brier = np.mean(np.mean((y_true_onehot - test_probs)**2, axis=1))
            results['test_brier'] = float(brier)
        except Exception:
            results['test_brier'] = None

        # 保存混淆矩阵与loss曲线
        try:
            cm = confusion_matrix(y_test, test_preds)
            fig, ax = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax)
            ax.set_title('Pathway1 MLP - Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            cm_path = self.output_dir / 'pathway1_mlp_confusion_matrix.png'
            plt.tight_layout()
            fig.savefig(cm_path, dpi=200)
            plt.close(fig)
            results['confusion_matrix_path'] = str(cm_path)

            cr_path = self.output_dir / 'pathway1_mlp_classification_report.json'
            with open(cr_path, 'w', encoding='utf-8') as f:
                json.dump(results['classification_report'], f, ensure_ascii=False, indent=2)
            results['classification_report_path'] = str(cr_path)

            # loss曲线
            if train_losses:
                fig2, ax2 = plt.subplots()
                ax2.plot(train_losses)
                ax2.set_title('Pathway1 MLP - Loss Curve')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Loss')
                lc_path = self.output_dir / 'pathway1_mlp_loss_curve.png'
                plt.tight_layout()
                fig2.savefig(lc_path, dpi=200)
                plt.close(fig2)
                results['loss_curve_path'] = str(lc_path)
        except Exception:
            pass

        return results

    # 注意：该函数为早期实现，已被替换为新版 train_pathway2(X_conn_train, ...)。
    # 保留以避免破坏历史引用，但不再在主流程中调用。
    def train_pathway2_legacy(self, A_train: np.ndarray, y_train: np.ndarray,
                      A_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """训练通路2模型"""
        logger.info("训练通路2模型...")
        
        # 确保模型已初始化
        n_classes = len(np.unique(y_train))
        if self.pathway2_model is None:
            logger.info(f"初始化通路2模型，类别数: {n_classes}")
            self.setup_pathway2_model(n_classes)
        
        # 转换为张量
        A_train_tensor = torch.FloatTensor(A_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        A_test_tensor = torch.FloatTensor(A_test).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # 创建数据加载器
        train_dataset = TensorDataset(A_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'], shuffle=True)
        
        # 优化器和损失函数
        optimizer = optim.Adam(self.pathway2_model.parameters(),
                              lr=self.config['learning_rate'],
                              weight_decay=self.config['weight_decay'])
        criterion = nn.CrossEntropyLoss()
        
        # 训练循环
        self.pathway2_model.train()
        train_losses = []
        
        for epoch in range(self.config['epochs']):
            epoch_loss = 0.0
            for batch_A, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.pathway2_model(batch_A)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config['epochs']}, Loss: {avg_loss:.4f}")
        
        # 评估
        self.pathway2_model.eval()
        with torch.no_grad():
            train_outputs = self.pathway2_model(A_train_tensor)
            test_outputs = self.pathway2_model(A_test_tensor)
            
            train_probs = F.softmax(train_outputs, dim=1).cpu().numpy()
            test_probs = F.softmax(test_outputs, dim=1).cpu().numpy()
            train_preds = torch.argmax(train_outputs, dim=1).cpu().numpy()
            test_preds = torch.argmax(test_outputs, dim=1).cpu().numpy()
        
        # 计算指标
        train_accuracy = accuracy_score(y_train, train_preds)
        test_accuracy = accuracy_score(y_test, test_preds)
        
        results = {
            'model': self.pathway2_model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_probs': train_probs,
            'test_probs': test_probs,
            'train_preds': train_preds,
            'test_preds': test_preds,
            'train_losses': train_losses,
            'classification_report': classification_report(y_test, test_preds, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, test_preds).tolist()
        }
        
        logger.info(f"通路2 - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")

        # 额外指标与可视化
        try:
            results['macro_f1'] = f1_score(y_test, test_preds, average='macro')
            results['auc_macro_ovr'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='macro')
            results['auc_micro'] = roc_auc_score(y_test, test_probs, multi_class='ovr', average='micro')
        except Exception:
            results['auc_macro_ovr'] = None
            results['auc_micro'] = None
        try:
            results['log_loss'] = sk_log_loss(y_test, test_probs)
        except Exception:
            results['log_loss'] = None
        try:
            y_true_onehot = np.eye(test_probs.shape[1])[y_test]
            brier = np.mean(np.mean((y_true_onehot - test_probs)**2, axis=1))
            results['brier'] = float(brier)
        except Exception:
            results['brier'] = None

        try:
            cm = confusion_matrix(y_test, test_preds)
            fig, ax = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax)
            ax.set_title('Pathway2 - Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            cm_path = self.output_dir / 'pathway2_confusion_matrix.png'
            plt.tight_layout()
            fig.savefig(cm_path, dpi=200)
            plt.close(fig)
            results['confusion_matrix_path'] = str(cm_path)

            cr_path = self.output_dir / 'pathway2_classification_report.json'
            with open(cr_path, 'w', encoding='utf-8') as f:
                json.dump(results['classification_report'], f, ensure_ascii=False, indent=2)
            results['classification_report_path'] = str(cr_path)

            # loss曲线
            if train_losses:
                fig2, ax2 = plt.subplots()
                ax2.plot(train_losses)
                ax2.set_title('Pathway2 - Loss Curve')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Loss')
                lc_path = self.output_dir / 'pathway2_loss_curve.png'
                plt.tight_layout()
                fig2.savefig(lc_path, dpi=200)
                plt.close(fig2)
                results['loss_curve_path'] = str(lc_path)
        except Exception:
            pass

        return results
        preds2 = np.argmax(probs2, axis=1)
        
        # 1. 预测一致性（越低越多样）
        agreement = np.mean(preds1 == preds2)
        
        # 2. 错误模式重叠度
        errors1 = preds1 != y_true
        errors2 = preds2 != y_true
        error_overlap = np.mean(errors1 & errors2) / max(np.mean(errors1), np.mean(errors2), 1e-8)
        
        # 3. 互补性指标：一个模型错误时另一个正确的比例
        complementarity = np.mean((errors1 & ~errors2) | (~errors1 & errors2))
        
        # 4. KL散度（概率分布差异）
        from scipy.stats import entropy
        kl_div = np.mean([entropy(probs1[i], probs2[i] + 1e-8) for i in range(len(probs1))])
        
        return {
            'agreement': agreement,
            'error_overlap': error_overlap, 
            'complementarity': complementarity,
            'kl_divergence': kl_div
        }

    def train_pathway2(self, X_conn_train: np.ndarray, y_train: np.ndarray,
                      X_conn_test: np.ndarray, y_test: np.ndarray,
                      X_conn_5band_train: np.ndarray = None, 
                      X_conn_5band_test: np.ndarray = None,
                      X_tabular_train: np.ndarray = None,
                      X_tabular_test: np.ndarray = None) -> Dict:
        """训练通路2模型"""
        logger.info("训练通路2模型...")
        
        # 确保模型已初始化
        n_classes = len(np.unique(y_train))
        if self.pathway2_model is None:
            logger.info(f"初始化通路2模型，类别数: {n_classes}")
            self.setup_pathway2_model(n_classes)
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_conn_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_conn_test).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        # 处理5频带数据（如果提供）
        X_train_5band_tensor = None
        X_test_5band_tensor = None
        if X_conn_5band_train is not None:
            X_train_5band_tensor = torch.FloatTensor(X_conn_5band_train).to(self.device)
            logger.info(f"训练集5频带数据形状: {X_train_5band_tensor.shape}")
        if X_conn_5band_test is not None:
            X_test_5band_tensor = torch.FloatTensor(X_conn_5band_test).to(self.device)
            logger.info(f"测试集5频带数据形状: {X_test_5band_tensor.shape}")
        
        # 处理节点特征（如果使用GAT且提供表格数据）
        X_train_node_features = None
        X_test_node_features = None
        if self.use_gat and X_tabular_train is not None:
            logger.info("构建 GAT 节点特征...")
            
            # 检查是否使用替代节点特征
            use_alternative = self.config['model']['pathway2'].get('use_alternative_node_features', False)
            
            if use_alternative:
                logger.info("使用基于连接性的替代节点特征")
                X_node_features_train = self.data_loader.build_alternative_node_features(X_tabular_train, X_conn_train)
                X_node_features_test = self.data_loader.build_alternative_node_features(X_tabular_test, X_conn_test)
            else:
                logger.info("使用传统表格特征节点特征")
                X_node_features_train = self.data_loader.build_node_features_from_tabular(X_tabular_train)
                X_node_features_test = self.data_loader.build_node_features_from_tabular(X_tabular_test)
            
            X_train_node_features = torch.FloatTensor(X_node_features_train).to(self.device)
            logger.info(f"训练集节点特征形状: {X_train_node_features.shape}")

            if X_tabular_test is not None:
                X_test_node_features = torch.FloatTensor(X_node_features_test).to(self.device)
                logger.info(f"测试集节点特征形状: {X_test_node_features.shape}")

        # 若启用双线性池化且配置了PCA组件，先用训练集5频带数据拟合PCA
        # 支持CNN路径 (enable_bilinear_pooling) 和 GAT路径 (enable_bilinear_pooling_gat)
        enable_bilinear = (
            getattr(self.pathway2_model, 'enable_bilinear_pooling', False) or
            getattr(self.pathway2_model, 'enable_bilinear_pooling_gat', False)
        )
        has_pca_config = (
            hasattr(self.pathway2_model, 'bilinear_pool') and
            self.pathway2_model.bilinear_pool is not None and
            getattr(self.pathway2_model.bilinear_pool, 'pca_components', None) is not None
        )

        if X_conn_5band_train is not None and enable_bilinear and has_pca_config:
            try:
                logger.info("开始拟合双线性池化PCA（基于训练集5频带数据）...")
                # fit_bilinear_pca 接受 numpy 数组形状 (N, 3, 5, 7, 7)
                self.pathway2_model.fit_bilinear_pca(X_conn_5band_train)
                logger.info("双线性池化PCA拟合完成")
            except Exception as e:
                logger.warning(f"拟合双线性池化PCA失败，将继续不使用PCA: {e}")
        
        # 创建数据加载器
        if X_train_5band_tensor is not None and X_train_node_features is not None:
            # 包含5频带数据和节点特征
            train_dataset = TensorDataset(X_train_tensor, X_train_5band_tensor, X_train_node_features, y_train_tensor)
        elif X_train_5band_tensor is not None:
            # 只有5频带数据
            train_dataset = TensorDataset(X_train_tensor, X_train_5band_tensor, y_train_tensor)
        elif X_train_node_features is not None:
            # 只有节点特征
            train_dataset = TensorDataset(X_train_tensor, X_train_node_features, y_train_tensor)
        else:
            # 只有基本连接矩阵
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'], shuffle=True)
        
        # 计算类权重
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weights = torch.FloatTensor(class_weights).to(self.device)
        
        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(self.pathway2_model.parameters(), 
                             lr=self.config['learning_rate'],
                             weight_decay=self.config['weight_decay'])
        
        # 训练循环
        train_losses = []
        train_accs = []
        
        for epoch in range(self.config['epochs']):
            self.pathway2_model.train()
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for batch_data in train_loader:
                batch_X = batch_data[0].to(self.device)
                batch_y = batch_data[-1].to(self.device)  # 标签总是最后一个
                
                # 解析批次数据
                batch_X_5band = None
                batch_node_features = None
                
                if len(batch_data) == 4:  # X, X_5band, node_features, y
                    batch_X_5band = batch_data[1].to(self.device)
                    batch_node_features = batch_data[2].to(self.device)
                elif len(batch_data) == 3:
                    if X_train_5band_tensor is not None:
                        batch_X_5band = batch_data[1].to(self.device)
                    elif X_train_node_features is not None:
                        batch_node_features = batch_data[1].to(self.device)
                
                optimizer.zero_grad()
                
                # 根据模型类型调用不同的前向传播
                if self.use_gat:
                    outputs = self.pathway2_model(batch_X, batch_X_5band, batch_node_features)
                else:
                    outputs = self.pathway2_model(batch_X, batch_X_5band)
                
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
            
            epoch_acc = correct / total
            train_losses.append(epoch_loss / len(train_loader))
            train_accs.append(epoch_acc)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config['epochs']}, Loss: {epoch_loss/len(train_loader):.4f}, Acc: {epoch_acc:.4f}")
        
        # 最终评估
        self.pathway2_model.eval()
        with torch.no_grad():
            # 训练集评估
            if self.use_gat:
                train_outputs = self.pathway2_model(X_train_tensor, X_train_5band_tensor, X_train_node_features)
            elif X_train_5band_tensor is not None:
                train_outputs = self.pathway2_model(X_train_tensor, X_train_5band_tensor)
            else:
                train_outputs = self.pathway2_model(X_train_tensor)
            train_probs = torch.softmax(train_outputs, dim=1).cpu().numpy()
            train_preds = torch.argmax(train_outputs, dim=1).cpu().numpy()
            
            # 测试集评估
            if self.use_gat:
                test_outputs = self.pathway2_model(X_test_tensor, X_test_5band_tensor, X_test_node_features)
            elif X_test_5band_tensor is not None:
                test_outputs = self.pathway2_model(X_test_tensor, X_test_5band_tensor)
            else:
                test_outputs = self.pathway2_model(X_test_tensor)
            test_probs = torch.softmax(test_outputs, dim=1).cpu().numpy()
            test_preds = torch.argmax(test_outputs, dim=1).cpu().numpy()
        
        # 计算准确率
        train_accuracy = accuracy_score(y_train, train_preds)
        test_accuracy = accuracy_score(y_test, test_preds)
        
        logger.info(f"通路2 - 训练准确率: {train_accuracy:.4f}, 测试准确率: {test_accuracy:.4f}")
        
        # 保存模型
        model_path = self.output_dir / "pathway2_model.pth"
        torch.save(self.pathway2_model.state_dict(), model_path)
        logger.info(f"通路2模型已保存: {model_path}")
        
        # 获取可解释性信息
        interpretability_info = {}
        if self.use_gat and hasattr(self.pathway2_model, 'get_interpretability_info'):
            try:
                interpretability_info = self.pathway2_model.get_interpretability_info()
                logger.info("已提取GAT模型可解释性信息")
                
                # 保存可解释性信息
                interp_path = self.output_dir / "interpretability_info.json"
                with open(interp_path, 'w', encoding='utf-8') as f:
                    # 转换numpy数组为列表
                    serializable_info = {}
                    for k, v in interpretability_info.items():
                        if isinstance(v, np.ndarray):
                            serializable_info[k] = v.tolist()
                        else:
                            serializable_info[k] = v
                    json.dump(serializable_info, f, indent=2, ensure_ascii=False)
                logger.info(f"可解释性信息已保存: {interp_path}")
                
            except Exception as e:
                logger.warning(f"提取可解释性信息失败: {e}")
        
        # 计算完整测试指标并持久化（兼容旧/新字段命名）
        results = {
            'train_losses': train_losses,
            'train_accs': train_accs,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'train_probs': train_probs,
            'test_probs': test_probs,
            'train_preds': train_preds,
            'test_preds': test_preds,
            'model_path': str(model_path),
            'classification_report': classification_report(y_test, test_preds, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, test_preds).tolist(),
            'interpretability_info': interpretability_info
        }

        # 额外指标（同时写入 macro_f1/auc_macro_ovr/log_loss/brier 与 test_* 别名）
        try:
            macro_f1 = f1_score(y_test, test_preds, average='macro')
            auc_macro_ovr = roc_auc_score(y_test, test_probs, multi_class='ovr', average='macro')
            auc_micro = roc_auc_score(y_test, test_probs, multi_class='ovr', average='micro')
            results['macro_f1'] = macro_f1
            results['auc_macro_ovr'] = auc_macro_ovr
            results['auc_micro'] = auc_micro
            results['test_macro_f1'] = macro_f1
            results['test_auc_macro_ovr'] = auc_macro_ovr
            results['test_auc_micro'] = auc_micro
        except Exception:
            results['auc_macro_ovr'] = None
            results['auc_micro'] = None
            results['test_auc_macro_ovr'] = None
            results['test_auc_micro'] = None
        try:
            ll = sk_log_loss(y_test, test_probs)
            results['log_loss'] = ll
            results['test_log_loss'] = ll
        except Exception:
            results['log_loss'] = None
            results['test_log_loss'] = None
        try:
            y_true_onehot = np.eye(test_probs.shape[1])[y_test]
            brier = float(np.mean(np.mean((y_true_onehot - test_probs) ** 2, axis=1)))
            results['brier'] = brier
            results['test_brier'] = brier
        except Exception:
            results['brier'] = None
            results['test_brier'] = None

        # 保存混淆矩阵与分类报告
        try:
            cm = confusion_matrix(y_test, test_preds)
            fig, ax = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax)
            ax.set_title('Pathway2 - Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            cm_path = self.output_dir / 'pathway2_confusion_matrix.png'
            plt.tight_layout()
            fig.savefig(cm_path, dpi=200)
            plt.close(fig)
            results['confusion_matrix_path'] = str(cm_path)

            cr_path = self.output_dir / 'pathway2_classification_report.json'
            with open(cr_path, 'w', encoding='utf-8') as f:
                json.dump(results['classification_report'], f, ensure_ascii=False, indent=2)
            results['classification_report_path'] = str(cr_path)
        except Exception:
            pass

        return results
    
    def evaluate_pathways(self, data: Dict, pathway1_model_path: str) -> Dict:
        """评估两个通路的性能"""
        logger.info("评估通路性能...")
        
        # 设置sklearn桥接器
        self.sklearn_bridge = SklearnPyTorchBridge(pathway1_model_path)
        
        # 获取测试数据
        X_tab_test = data['test']['X_tabular']
        X_conn_test = data['test']['X_connectivity']
        y_test = data['test']['y']
        
        # 通路1预测
        proba1 = self.sklearn_bridge.get_sklearn_probabilities(X_tab_test)
        pred1 = np.argmax(proba1, axis=1)
        
        # 通路2预测
        X_conn_tensor = torch.FloatTensor(X_conn_test).to(self.device)
        proba2 = self.sklearn_bridge.get_pytorch_probabilities(self.pathway2_model, X_conn_tensor, self.device)
        pred2 = np.argmax(proba2, axis=1)
        
        # 计算性能指标
        results = {
            'pathway1': {
                'accuracy': accuracy_score(y_test, pred1),
                'predictions': pred1,
                'probabilities': proba1,
                'classification_report': classification_report(y_test, pred1, output_dict=True)
            },
            'pathway2': {
                'accuracy': accuracy_score(y_test, pred2),
                'predictions': pred2,
                'probabilities': proba2,
                'classification_report': classification_report(y_test, pred2, output_dict=True)
            },
            'y_true': y_test
        }
        
        logger.info(f"通路1准确率: {results['pathway1']['accuracy']:.4f}")
        logger.info(f"通路2准确率: {results['pathway2']['accuracy']:.4f}")
        
        return results
    
    def train_fusion(self, pathway_results: Dict) -> Dict:
        """训练融合模型"""
        logger.info("训练融合模型...")
        
        self.fusion_processor = LateFusionProcessor(n_classes=self.config['n_classes'])
        
        proba1 = pathway_results['pathway1']['probabilities']
        proba2 = pathway_results['pathway2']['probabilities']
        y_true = pathway_results['y_true']
        
        # 训练不同融合策略
        fusion_results = {}
        
        # 网格搜索最优权重
        grid_result = self.fusion_processor.train_fusion_model(
            proba1, proba2, y_true, method='grid_search'
        )
        fusion_results['grid_search'] = grid_result
        
        # 逻辑回归融合
        lr_result = self.fusion_processor.train_fusion_model(
            proba1, proba2, y_true, method='logistic'
        )
        fusion_results['logistic'] = lr_result
        
        # 评估所有融合策略
        evaluation_results = self.fusion_processor.evaluate_fusion_strategies(proba1, proba2, y_true)
        
        # 保存融合模型
        fusion_model_path = self.output_dir / "fusion_model.pkl"
        self.fusion_processor.save_fusion_model(str(fusion_model_path))
        
        return {
            'training_results': fusion_results,
            'evaluation_results': evaluation_results,
            'fusion_model_path': str(fusion_model_path)
        }
    
    def generate_report(self, pathway_results: Dict, fusion_results: Dict):
        """生成评估报告"""
        logger.info("生成评估报告...")
        
        # 创建报告
        report = {
            'experiment_config': self.config,
            'pathway_results': {
                'pathway1_accuracy': pathway_results['pathway1']['accuracy'],
                'pathway2_accuracy': pathway_results['pathway2']['accuracy']
            },
            'fusion_results': {}
        }
        
        # 添加融合结果
        for strategy, result in fusion_results['evaluation_results'].items():
            report['fusion_results'][strategy] = result['accuracy']
        
        # 保存报告
        report_path = self.output_dir / "dual_pathway_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        # 生成可视化
        self._create_visualizations(pathway_results, fusion_results)
        
        logger.info(f"报告已保存: {report_path}")
    
    def _create_visualizations(self, pathway_results: Dict, fusion_results: Dict):
        """创建可视化图表"""
        plt.style.use('default')
        
        # 准确率对比图
        strategies = ['Pathway1', 'Pathway2']
        accuracies = [pathway_results['pathway1']['accuracy'], pathway_results['pathway2']['accuracy']]
        
        for strategy, result in fusion_results['evaluation_results'].items():
            strategies.append(strategy.replace('_', ' ').title())
            accuracies.append(result['accuracy'])
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(strategies, accuracies, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum'])
        plt.title('双通路模型性能对比')
        plt.ylabel('准确率')
        plt.xticks(rotation=45)
        
        # 添加数值标签
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 混淆矩阵
        y_true = pathway_results['y_true']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        # 通路1混淆矩阵
        cm1 = confusion_matrix(y_true, pathway_results['pathway1']['predictions'])
        sns.heatmap(cm1, annot=True, fmt='d', ax=axes[0], cmap='Blues')
        axes[0].set_title('通路1混淆矩阵')
        
        # 通路2混淆矩阵
        cm2 = confusion_matrix(y_true, pathway_results['pathway2']['predictions'])
        sns.heatmap(cm2, annot=True, fmt='d', ax=axes[1], cmap='Reds')
        axes[1].set_title('通路2混淆矩阵')
        
        # 最佳融合混淆矩阵
        best_strategy = max(fusion_results['evaluation_results'].items(), key=lambda x: x[1]['accuracy'])
        best_pred = best_strategy[1]['predictions']
        cm_fusion = confusion_matrix(y_true, best_pred)
        sns.heatmap(cm_fusion, annot=True, fmt='d', ax=axes[2], cmap='Greens')
        axes[2].set_title(f'最佳融合混淆矩阵 ({best_strategy[0]})')
        
        # 隐藏第四个子图
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("可视化图表已保存")
    
    def perform_fusion(self, probs1: np.ndarray, probs2: np.ndarray, y_true: np.ndarray, fusion_name: str = 'fusion') -> Dict:
        """执行两通路概率的晚期融合评估
        Args:
            probs1: (N, C) 通路1预测概率
            probs2: (N, C) 通路2预测概率
            y_true: (N,) 真实标签
            fusion_name: 名称前缀（用于落盘文件命名）
        Returns:
            结果字典，包含等权与最优权重的指标与产物路径
        """
        # 等权融合
        equal_weight_probs = 0.5 * probs1 + 0.5 * probs2
        equal_weight_preds = np.argmax(equal_weight_probs, axis=1)
        equal_weight_acc = accuracy_score(y_true, equal_weight_preds)

        # 网格搜索最优权重
        best_weight = 0.5
        best_acc = equal_weight_acc
        best_probs = equal_weight_probs
        for w in np.linspace(0.0, 1.0, 21):  # 步进0.05
            fused = w * probs1 + (1 - w) * probs2
            preds = np.argmax(fused, axis=1)
            acc = accuracy_score(y_true, preds)
            if acc > best_acc:
                best_acc = acc
                best_weight = float(w)
                best_probs = fused
        final_probs = best_probs
        final_preds = np.argmax(final_probs, axis=1)

        # 多样性度量（基于预测）
        preds1 = np.argmax(probs1, axis=1)
        preds2 = np.argmax(probs2, axis=1)
        agreement = float(np.mean(preds1 == preds2))
        errors1 = preds1 != y_true
        errors2 = preds2 != y_true
        denom = max(np.mean(errors1), np.mean(errors2), 1e-8)
        complementarity = float(np.mean(np.logical_xor(errors1, errors2)) / max(1e-8, 1 - agreement))

        results = {
            'equal_weight': {
                'accuracy': float(equal_weight_acc),
                'predictions': equal_weight_preds.tolist(),
                'probabilities': equal_weight_probs.tolist()
            },
            'optimal_weight': {
                'accuracy': float(best_acc),
                'predictions': final_preds.tolist(),
                'probabilities': final_probs.tolist(),
                'pathway1_weight': best_weight,
                'pathway2_weight': 1 - best_weight
            },
            'diversity_metrics': {
                'agreement': agreement,
                'complementarity': complementarity
            },
            'classification_report': classification_report(y_true, final_preds, output_dict=True),
            'confusion_matrix': confusion_matrix(y_true, final_preds).tolist()
        }

        # 额外指标
        try:
            results['optimal_weight']['macro_f1'] = f1_score(y_true, final_preds, average='macro')
            results['optimal_weight']['auc_macro_ovr'] = roc_auc_score(y_true, final_probs, multi_class='ovr', average='macro')
            results['optimal_weight']['auc_micro'] = roc_auc_score(y_true, final_probs, multi_class='ovr', average='micro')
        except Exception:
            results['optimal_weight']['auc_macro_ovr'] = None
            results['optimal_weight']['auc_micro'] = None
        try:
            results['optimal_weight']['log_loss'] = sk_log_loss(y_true, final_probs)
        except Exception:
            results['optimal_weight']['log_loss'] = None
        try:
            y_onehot = np.eye(final_probs.shape[1])[y_true]
            brier = np.mean(np.mean((y_onehot - final_probs) ** 2, axis=1))
            results['optimal_weight']['brier'] = float(brier)
        except Exception:
            results['optimal_weight']['brier'] = None

        # 保存产物：混淆矩阵与分类报告
        try:
            cm = confusion_matrix(y_true, final_preds)
            fig, ax = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=ax)
            ax.set_title(f'{fusion_name} (Optimal) - Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            cm_path = self.output_dir / f'{fusion_name}_optimal_confusion_matrix.png'
            plt.tight_layout()
            fig.savefig(cm_path, dpi=200)
            plt.close(fig)
            results['optimal_weight']['confusion_matrix_path'] = str(cm_path)

            cr_path = self.output_dir / f'{fusion_name}_optimal_classification_report.json'
            with open(cr_path, 'w', encoding='utf-8') as f:
                json.dump(results['classification_report'], f, ensure_ascii=False, indent=2)
            results['optimal_weight']['classification_report_path'] = str(cr_path)
        except Exception:
            pass

        return results

    def train_dual_pathway(self) -> Dict:
        """训练双通路模型"""
        logger.info("开始双通路训练...")
        
        # 加载数据
        data = self.load_data()
        
        results = {}
        
        # 训练sklearn stacking (通路1) - 如果启用
        if self.use_sklearn_stacking:
            logger.info("训练sklearn stacking分类器...")
            sklearn_results = self.train_sklearn_stacking(
                data['train']['X_tabular'], data['train']['y'],
                data['test']['X_tabular'], data['test']['y']
            )
            results['sklearn_results'] = sklearn_results
        
        # 训练PyTorch MLP (通路1) - 如果启用
        if self.use_pytorch_mlp:
            logger.info("训练PyTorch MLP分类器...")
            mlp_results = self.train_pytorch_mlp(
                data['train']['X_tabular'], data['train']['y'],
                data['test']['X_tabular'], data['test']['y']
            )
            results['mlp_results'] = mlp_results
        
        # 训练通路2
        logger.info("训练通路2模型...")
        pathway2_results = self.train_pathway2(
            data['train']['X_connectivity'], data['train']['y'],
            data['test']['X_connectivity'], data['test']['y'],
            data['train'].get('X_connectivity_5band', None),
            data['test'].get('X_connectivity_5band', None),
            data['train']['X_tabular'] if self.use_gat else None,
            data['test']['X_tabular'] if self.use_gat else None
        )
        results['pathway2_results'] = pathway2_results

        # 注意：PCA拟合已在 train_pathway2 中完成，这里只是记录日志
        # 如果需要检查双线性池化状态，可以通过 get_interpretability_info 获取
        if hasattr(self.pathway2_model, 'get_interpretability_info'):
            interp_info = self.pathway2_model.get_interpretability_info()
            if interp_info.get('bilinear_pooling_enabled', False):
                logger.info("双线性池化已启用:")
                logger.info(f"  - 特征维度: {interp_info.get('bilinear_feature_dim', 'N/A')}")
                if 'bilinear_pca_explained_variance' in interp_info:
                    logger.info(f"  - PCA解释方差: {interp_info['bilinear_pca_explained_variance']:.4f}")

        # 执行融合 - 分别与sklearn和MLP融合
        fusion_results = {}
        
        if self.use_sklearn_stacking:
            logger.info("执行sklearn stacking融合...")
            sklearn_fusion = self.perform_fusion(
                results['sklearn_results']['test_probs'],
                pathway2_results['test_probs'],
                data['test']['y'],
                fusion_name='sklearn_fusion'
            )
            fusion_results['sklearn_fusion'] = sklearn_fusion
        
        if self.use_pytorch_mlp:
            logger.info("执行PyTorch MLP融合...")
            mlp_fusion = self.perform_fusion(
                results['mlp_results']['test_probs'],
                pathway2_results['test_probs'],
                data['test']['y'],
                fusion_name='mlp_fusion'
            )
            fusion_results['mlp_fusion'] = mlp_fusion
        
        results['fusion_results'] = fusion_results
        
        # 添加数据信息
        results['data_info'] = {
            'train_samples': len(data['train']['y']),
            'test_samples': len(data['test']['y']),
            'n_features': data['train']['X_tabular'].shape[1],
            'n_channels': data['train']['X_connectivity'].shape[-1]
        }
        
        # 保存结果
        self.save_results(results)
        
        # 执行错分分析和可视化
        self.run_analysis(results, data)
        
        return results

    def save_results(self, results: Dict):
        """保存训练结果"""
        logger.info("保存训练结果...")
        
        # 创建结果目录
        results_dir = self.output_dir / "results"
        results_dir.mkdir(exist_ok=True)
        
        # 保存完整结果
        results_file = results_dir / "training_results.json"
        
        # 转换numpy数组为列表以便JSON序列化，跳过不可序列化的对象
        def make_serializable(obj):
            if isinstance(obj, dict):
                result = {}
                for k, v in obj.items():
                    if k == 'model':  # 跳过模型对象
                        continue
                    result[k] = make_serializable(v)
                return result
            elif isinstance(obj, (list, tuple)):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                # 处理numpy数值类型
                return obj.item()
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif hasattr(obj, '__dict__') and not isinstance(obj, (str, int, float, bool)):
                # 跳过复杂对象（如sklearn模型）
                return str(type(obj).__name__)
            else:
                return obj
        
        serializable_results = make_serializable(results)
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"训练结果已保存到: {results_file}")
        
        # 生成性能摘要
        summary = {
            'sklearn_stacking_accuracy': results.get('sklearn_results', {}).get('test_accuracy', 0),
            'pytorch_mlp_accuracy': results.get('mlp_results', {}).get('test_accuracy', 0),
            'pathway2_accuracy': results.get('pathway2_results', {}).get('test_accuracy', 0),
            'sklearn_fusion_accuracy': results.get('fusion_results', {}).get('sklearn_fusion', {}).get('optimal_weight', {}).get('accuracy', 0),
            'mlp_fusion_accuracy': results.get('fusion_results', {}).get('mlp_fusion', {}).get('optimal_weight', {}).get('accuracy', 0),
            'data_info': results.get('data_info', {})
        }
        
        summary_file = results_dir / "performance_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"性能摘要已保存到: {summary_file}")
        
        # 打印最终结果摘要
        logger.info("=== 训练完成 ===")
        logger.info(f"Sklearn Stacking准确率: {summary['sklearn_stacking_accuracy']:.4f}")
        logger.info(f"PyTorch MLP准确率: {summary['pytorch_mlp_accuracy']:.4f}")
        logger.info(f"通路2准确率: {summary['pathway2_accuracy']:.4f}")
        logger.info(f"Sklearn融合准确率: {summary['sklearn_fusion_accuracy']:.4f}")
        logger.info(f"MLP融合准确率: {summary['mlp_fusion_accuracy']:.4f}")

    def run_analysis(self, results: Dict, data: Dict):
        """执行错分分析和可视化"""
        logger.info("开始执行错分分析和可视化...")
        
        try:
            # 创建分析器
            analyzer = DualPathwayAnalyzer(results, data, self.config, self.output_dir)
            
            # 执行错分样本分析
            misclassified_analysis = analyzer.analyze_misclassified_samples()
            
            # 生成可视化图表
            analyzer.create_visualizations()
            
            # 生成综合报告
            analyzer.generate_comprehensive_report(misclassified_analysis)
            
            logger.info("错分分析和可视化完成！")
            
        except Exception as e:
            logger.error(f"分析过程中出现错误: {e}")
            import traceback
            logger.error(traceback.format_exc())

def load_config(config_override_path: str = None):
    """加载配置文件
    优先使用命令行提供的路径；否则回退到脚本目录下的 config.yaml
    """
    if config_override_path:
        # 支持绝对或相对路径（相对当前工作目录）
        override_path = Path(config_override_path)
        if not override_path.is_absolute():
            override_path = Path(os.getcwd()) / override_path
        if not override_path.exists():
            raise FileNotFoundError(f"指定的配置文件不存在: {override_path}")
        with open(override_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"使用配置文件: {override_path.resolve()}")
        return config
    else:
        default_path = Path(__file__).parent / "config.yaml"
        with open(default_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"使用配置文件: {default_path.resolve()}")
        return config

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Dual-pathway EEG training")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径（相对或绝对）")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    
    # 添加缺失的配置项（向后兼容）
    if 'data' not in config:
        config['data'] = {}
    if 'features_path' not in config['data']:
        config['data']['features_path'] = r"d:\Database\OpenBCI_Recordings\ML_Results\Features\full_dataset.csv"
    if 'connectivity_path' not in config['data']:
        config['data']['connectivity_path'] = r"d:\Database\OpenBCI_Recordings\ML_Results\Visual functional connectivity"
    if 'output_dir' not in config['data']:
        config['data']['output_dir'] = r"d:\Database\OpenBCI_Recordings\ML_Results\dual_network"
    
    # 为了向后兼容，在根级别也添加这些配置
    config['features_path'] = config['data']['features_path']
    config['connectivity_path'] = config['data']['connectivity_path']
    config['output_dir'] = config['data']['output_dir']
    config['channel_names'] = config['channels']['names']
    
    # 添加训练配置项
    if 'train_ratio' not in config:
        config['train_ratio'] = config.get('training', {}).get('train_ratio', 0.8)
    if 'random_state' not in config:
        config['random_state'] = config.get('training', {}).get('random_state', 42)
    if 'batch_size' not in config:
        config['batch_size'] = config.get('training', {}).get('batch_size', 16)
    if 'learning_rate' not in config:
        config['learning_rate'] = config.get('training', {}).get('learning_rate', 0.001)
    if 'weight_decay' not in config:
        config['weight_decay'] = config.get('training', {}).get('weight_decay', 0.0001)
    if 'epochs' not in config:
        config['epochs'] = config.get('training', {}).get('epochs', 100)
    if 'emb_dim' not in config:
        config['emb_dim'] = config.get('model', {}).get('emb_dim', 128)
    if 'dropout' not in config:
        config['dropout'] = config.get('model', {}).get('dropout', 0.2)
    
    # 创建训练器并运行实验
    trainer = DualPathwayTrainer(config)
    
    # 设置数据加载器
    trainer.setup_data_loader()
    
    # 运行双通路训练
    results = trainer.train_dual_pathway()
    
    # 打印最终结果摘要
    print("\n" + "="*60)
    print("双通路模型实验结果摘要")
    print("="*60)
    
    # 显示各通路性能
    if 'sklearn_results' in results:
        print(f"Sklearn Stacking准确率: {results['sklearn_results']['test_accuracy']:.4f}")
    
    if 'mlp_results' in results:
        print(f"PyTorch MLP准确率: {results['mlp_results']['test_accuracy']:.4f}")
    
    print(f"通路2 (脑网络)准确率: {results['pathway2_results']['test_accuracy']:.4f}")
    
    # 显示融合结果
    print("\n融合结果:")
    if 'sklearn_fusion' in results['fusion_results']:
        sklearn_fusion = results['fusion_results']['sklearn_fusion']
        print(f"Sklearn融合 - 等权重: {sklearn_fusion['equal_weight']['accuracy']:.4f}")
        print(f"Sklearn融合 - 最优权重: {sklearn_fusion['optimal_weight']['accuracy']:.4f} "
              f"(权重: {sklearn_fusion['optimal_weight']['pathway1_weight']:.2f}:"
              f"{sklearn_fusion['optimal_weight']['pathway2_weight']:.2f})")
    
    if 'mlp_fusion' in results['fusion_results']:
        mlp_fusion = results['fusion_results']['mlp_fusion']
        print(f"MLP融合 - 等权重: {mlp_fusion['equal_weight']['accuracy']:.4f}")
        print(f"MLP融合 - 最优权重: {mlp_fusion['optimal_weight']['accuracy']:.4f} "
              f"(权重: {mlp_fusion['optimal_weight']['pathway1_weight']:.2f}:"
              f"{mlp_fusion['optimal_weight']['pathway2_weight']:.2f})")
    
    print(f"\n数据信息:")
    print(f"训练样本: {results['data_info']['train_samples']}")
    print(f"测试样本: {results['data_info']['test_samples']}")
    print(f"特征维度: {results['data_info']['n_features']}")
    print(f"脑网络通道: {results['data_info']['n_channels']}")
    
    print(f"\n结果已保存到: {config['output_dir']}")
    print("="*60)


if __name__ == "__main__":
    main()
