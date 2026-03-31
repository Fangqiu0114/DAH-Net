"""
双通路神经网络模型定义
包含脑网络解码器、通道注意力机制和融合模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np
import logging
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

class ChannelAttention(nn.Module):
    """通道注意力机制 (Squeeze-and-Excitation)"""
    
    def __init__(self, channels: int, reduction: int = 16):
        super(ChannelAttention, self).__init__()
        self.channels = channels
        self.reduction = reduction
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量 (B, C, H, W)
        Returns:
            注意力加权后的张量 (B, C, H, W)
        """
        b, c, _, _ = x.size()
        
        # 全局平均池化 (B, C, H, W) -> (B, C, 1, 1)
        y = self.global_pool(x)
        
        # 展平 (B, C, 1, 1) -> (B, C)
        y = y.view(b, c)
        
        # 通过全连接层计算注意力权重 (B, C)
        y = self.fc(y)
        
        # 重塑并应用注意力权重 (B, C) -> (B, C, 1, 1)
        y = y.view(b, c, 1, 1)
        
        return x * y.expand_as(x)


class BrainAdaptiveAttention(nn.Module):
    """动态脑区注意力机制
    
    基于解剖先验的空间注意力，可以学习不同脑区的重要性
    输入: x ∈ R^{C×7×7}
    输出: 经过空间注意力加权的特征图
    """
    
    def __init__(self, n_channels: int = 7, input_channels: int = 3, hidden: int = 64, 
                 mask_type: str = 'left_right', enable_se: bool = True):
        """
        Args:
            n_channels: EEG通道数（空间维度，H=W）
            input_channels: 输入通道数（C，如3个连接性度量）
            hidden: 编码器隐藏层维度
            mask_type: mask类型 ('left_right', 'learnable', 'none')
            enable_se: 是否启用SE通道再校准
        """
        super(BrainAdaptiveAttention, self).__init__()
        
        self.n_channels = n_channels
        self.input_channels = input_channels
        self.enable_se = enable_se
        self.mask_type = mask_type
        self.hidden = hidden
        
        # ① 编码器：C*H*W → hidden → H*W
        input_dim = input_channels * n_channels * n_channels  # C*H*W
        output_dim = n_channels * n_channels  # H*W
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, output_dim),
            nn.Sigmoid()
        )
        
        # ② 解剖先验 mask（固定、可学习或无mask）
        if mask_type == 'left_right':
            # 基于EEG通道位置的解剖先验（固定）
            # CP5, P3, Pz, Cz, Fz, P4, CP6
            # 左半球: CP5(0), P3(1), 部分中线区
            # 右半球: P4(5), CP6(6)
            # 中线: Pz(2), Cz(3), Fz(4)
            m = torch.tensor([
                [1, 1, 1, 1, 0, 0, 0],  # CP5
                [1, 1, 1, 1, 0, 0, 0],  # P3
                [1, 1, 1, 1, 1, 1, 1],  # Pz (中线，与所有区域连接)
                [1, 1, 1, 1, 1, 1, 1],  # Cz (中线，与所有区域连接)
                [0, 0, 1, 1, 1, 1, 1],  # Fz (前额中线)
                [0, 0, 1, 1, 1, 1, 1],  # P4
                [0, 0, 1, 1, 1, 1, 1]   # CP6
            ], dtype=torch.float32)
            self.register_buffer('M', m)
            self.learnable_mask = None
        elif mask_type == 'learnable':
            # 可学习的mask参数
            self.learnable_mask = nn.Parameter(torch.ones(n_channels, n_channels))
            self.register_buffer('M', None)
        else:  # mask_type == 'none'
            # 无mask（全1）
            m = torch.ones(n_channels, n_channels, dtype=torch.float32)
            self.register_buffer('M', m)
            self.learnable_mask = None
        
        # ③ 可选的轻量SE模块用于通道再校准
        if enable_se:
            # 这里假设输入通道数，需要在forward中动态获取
            pass
        
        # ④ 缓存最近一次的注意力图，用于可视化分析（不影响前向传播）
        self.last_attention = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量 (B, C, H, W) 其中 H=W=n_channels
        Returns:
            经过动态脑区注意力加权的张量 (B, C, H, W)
        """
        b, c, h, w = x.size()
        
        # 确保输入是方形矩阵且尺寸正确
        assert h == w == self.n_channels, f"输入尺寸错误: {h}x{w}, 期望: {self.n_channels}x{self.n_channels}"
        assert c == self.input_channels, f"输入通道数错误: {c}, 期望: {self.input_channels}"
        
        # ① 展平并生成空间权重
        f = x.view(b, -1)  # B, C*H*W
        z = self.encoder(f)  # B, H*W
        
        # 应用mask
        if self.mask_type == 'learnable':
            # 使用可学习mask（通过sigmoid确保在0-1范围）
            mask = torch.sigmoid(self.learnable_mask)
            A = z.view(b, h, w) * mask  # B, H, W
        else:
            # 使用固定mask
            A = z.view(b, h, w) * self.M  # B, H, W
        
        # ② 广播到通道维度并应用空间注意力
        y = x * A.unsqueeze(1)  # B, C, H, W
        
        # ③ 可选的通道再校准（轻量SE）
        if self.enable_se:
            # 动态创建SE模块
            se_module = ChannelAttention(c, reduction=max(4, c//4))
            if x.is_cuda:
                se_module = se_module.cuda()
            y = se_module(y)
        
        # ④ 缓存注意力图用于可视化分析（detach以避免梯度跟踪）
        self.last_attention = A.detach()
        
        return y
    
    def get_last_attention(self) -> Optional[torch.Tensor]:
        """
        获取最近一次前向传播的空间注意力图
        
        Returns:
            注意力图张量 (B, H, W) 或 None（如果还未进行前向传播）
            返回在CPU上的detached张量，便于可视化和分析
        """
        if self.last_attention is None:
            return None
        return self.last_attention.cpu()


class BilinearPool3x5(nn.Module):
    """
    3指标×5频带双线性池化模块
    
    输入: (B, 3, 5, 7, 7) - 3个连接性指标在5个频带上的7×7连接矩阵
    输出: 经过双线性池化和PCA降维的特征向量
    
    双线性池化原理:
    1. 对每个指标，计算5个频带间的协方差矩阵 (5×5)
    2. 展平协方差矩阵并通过线性层投影
    3. 可选PCA降维
    """
    
    def __init__(self, 
                 n_channels: int = 7,
                 n_metrics: int = 3,  # PLV, PCC, MI
                 n_bands: int = 5,    # δ, θ, α, β, γ
                 projection_dim: int = 64,
                 pca_components: Optional[int] = None,
                 dropout: float = 0.2):
        super(BilinearPool3x5, self).__init__()
        
        self.n_channels = n_channels
        self.n_metrics = n_metrics
        self.n_bands = n_bands
        self.projection_dim = projection_dim
        self.pca_components = pca_components
        
        # 每个指标的协方差矩阵维度: n_bands × n_bands = 5×5 = 25
        cov_matrix_size = n_bands * n_bands
        
        # 为每个指标创建独立的投影层
        self.metric_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cov_matrix_size, projection_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(projection_dim, projection_dim // 2),
                nn.ReLU()
            ) for _ in range(n_metrics)
        ])
        
        # 最终特征维度
        self.final_feature_dim = (projection_dim // 2) * n_metrics
        
        # PCA组件（在训练时拟合）
        self.pca = None
        self.pca_fitted = False
        
        # 如果使用PCA，调整最终维度
        if pca_components is not None:
            self.final_feature_dim = min(pca_components, self.final_feature_dim)
        
        logger.info(f"BilinearPool3x5初始化: 输入({n_metrics}, {n_bands}, {n_channels}, {n_channels}) -> 输出({self.final_feature_dim})")
    
    def _compute_bilinear_pooling(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算双线性池化特征
        
        Args:
            x: 输入张量 (B, 3, 5, 7, 7)
            
        Returns:
            双线性池化特征 (B, n_metrics, cov_matrix_size)
        """
        B, M, F, H, W = x.shape
        assert M == self.n_metrics and F == self.n_bands
        assert H == W == self.n_channels
        
        bilinear_features = []
        
        for m in range(M):  # 对每个指标
            # 提取当前指标的所有频带 (B, F, H, W)
            metric_data = x[:, m, :, :, :]  # (B, 5, 7, 7)
            
            # 展平空间维度 (B, F, H*W)
            metric_flat = metric_data.view(B, F, -1)  # (B, 5, 49)
            
            # 计算频带间的协方差矩阵
            # 对每个样本计算协方差
            cov_matrices = []
            for b in range(B):
                # 当前样本的数据 (F, H*W) = (5, 49)
                sample_data = metric_flat[b]  # (5, 49)
                
                # 中心化
                sample_centered = sample_data - sample_data.mean(dim=1, keepdim=True)
                
                # 计算协方差矩阵 (F, F) = (5, 5)
                cov_matrix = torch.mm(sample_centered, sample_centered.t()) / (sample_data.size(1) - 1)
                cov_matrices.append(cov_matrix)
            
            # 堆叠所有样本的协方差矩阵 (B, F, F)
            metric_cov = torch.stack(cov_matrices, dim=0)  # (B, 5, 5)
            
            # 展平协方差矩阵 (B, F*F)
            metric_cov_flat = metric_cov.view(B, -1)  # (B, 25)
            
            bilinear_features.append(metric_cov_flat)
        
        # 堆叠所有指标的特征 (B, M, F*F)
        bilinear_features = torch.stack(bilinear_features, dim=1)  # (B, 3, 25)
        
        return bilinear_features
    
    def fit_pca(self, features: np.ndarray):
        """
        拟合PCA组件
        
        Args:
            features: 训练特征 (N, feature_dim)
        """
        if self.pca_components is None:
            return
        
        logger.info(f"拟合PCA: 输入维度{features.shape[1]} -> {self.pca_components}维")
        
        self.pca = PCA(n_components=self.pca_components, random_state=42)
        self.pca.fit(features)
        self.pca_fitted = True
        
        # 记录解释方差比
        explained_variance = self.pca.explained_variance_ratio_.sum()
        logger.info(f"PCA解释方差比: {explained_variance:.4f}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (B, 3, 5, 7, 7)
            
        Returns:
            特征向量 (B, final_feature_dim)
        """
        # 计算双线性池化特征
        bilinear_features = self._compute_bilinear_pooling(x)  # (B, 3, 25)
        
        # 通过各指标的投影层
        projected_features = []
        for m in range(self.n_metrics):
            metric_features = bilinear_features[:, m, :]  # (B, 25)
            projected = self.metric_projections[m](metric_features)  # (B, projection_dim//2)
            projected_features.append(projected)
        
        # 拼接所有指标的特征
        concatenated = torch.cat(projected_features, dim=1)  # (B, (projection_dim//2)*3)
        
        # 如果启用PCA且已拟合，应用PCA变换
        if self.pca_components is not None and self.pca_fitted:
            # 转换为numpy进行PCA变换
            concatenated_np = concatenated.detach().cpu().numpy()
            transformed = self.pca.transform(concatenated_np)
            
            # 转换回tensor
            device = concatenated.device
            concatenated = torch.from_numpy(transformed).float().to(device)
        
        return concatenated
    
    def get_feature_dim(self) -> int:
        """获取输出特征维度"""
        return self.final_feature_dim


class Pathway2_BrainNetworkDecoder(nn.Module):
    """
    通路2: 脑网络解码器
    输入: 3通道连接矩阵 (MI, PCC, PLV)
    输出: 分类logits
    """
    
    def __init__(self, 
                 n_channels: int = 7,
                 n_input_channels: int = 3,  # MI, PCC, PLV
                 n_classes: int = 4,
                 emb_dim: int = 128,
                 dropout: float = 0.2,
                 attention_type: str = 'se',  # 'se' 或 'brain_adaptive'
                 brain_attention_config: dict = None,
                 # 双线性池化配置
                 enable_bilinear_pooling: bool = False,
                 bilinear_config: dict = None):
        super(Pathway2_BrainNetworkDecoder, self).__init__()
        
        self.n_channels = n_channels
        self.n_input_channels = n_input_channels
        self.n_classes = n_classes
        self.emb_dim = emb_dim
        self.attention_type = attention_type
        self.enable_bilinear_pooling = enable_bilinear_pooling
        
        # 双线性池化模块（可选）
        if enable_bilinear_pooling:
            bilinear_cfg = bilinear_config or {}
            self.bilinear_pool = BilinearPool3x5(
                n_channels=n_channels,
                n_metrics=n_input_channels,
                n_bands=bilinear_cfg.get('n_bands', 5),
                projection_dim=bilinear_cfg.get('projection_dim', 64),
                pca_components=bilinear_cfg.get('pca_components', None),
                dropout=bilinear_cfg.get('dropout', dropout)
            )
            bilinear_feature_dim = self.bilinear_pool.get_feature_dim()
        else:
            self.bilinear_pool = None
            bilinear_feature_dim = 0
        
        # CNN分支（保持向后兼容）
        # 度量融合层: 将3个度量融合到更高维度
        self.metric_fusion = nn.Conv2d(n_input_channels, 32, kernel_size=1, bias=False)
        self.metric_bn = nn.BatchNorm2d(32)
        
        # 注意力机制选择
        if attention_type == 'se':
            # 传统SE注意力
            self.attention = ChannelAttention(32, reduction=8)
        elif attention_type == 'brain_adaptive':
            # 动态脑区注意力
            brain_config = brain_attention_config or {}
            self.attention = BrainAdaptiveAttention(
                n_channels=n_channels,
                input_channels=32,  # metric_fusion 后的通道数
                hidden=brain_config.get('hidden', 64),
                mask_type=brain_config.get('mask_type', 'left_right'),
                enable_se=brain_config.get('enable_se', True)
            )
        else:
            raise ValueError(f"不支持的注意力类型: {attention_type}")
        
        # CNN特征提取层
        self.conv1 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)  # 7x7 -> 3x3
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)  # 3x3 -> 1x1 (实际上是2x2->1x1)
        
        # 自适应池化确保输出为1x1
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1)
        
        # 分类头 - 需要考虑双线性池化特征
        self.dropout = nn.Dropout(dropout)
        
        # CNN特征维度 - 需要根据实际网络结构计算
        # 经过conv2(128通道) + adaptive_pool(1x1) = 128维
        cnn_feature_dim = 128
        
        # 总特征维度 = CNN特征 + 双线性池化特征
        total_feature_dim = cnn_feature_dim + bilinear_feature_dim
        
        # 如果启用双线性池化，需要融合特征
        if enable_bilinear_pooling:
            # 特征融合层 - 需要动态处理输入维度
            self.feature_fusion = nn.Sequential(
                nn.Linear(cnn_feature_dim, emb_dim),  # 先只考虑CNN特征
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            # 如果有双线性池化特征，需要额外的融合层
            if bilinear_feature_dim > 0:
                self.bilinear_fusion = nn.Sequential(
                    nn.Linear(total_feature_dim, emb_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            else:
                self.bilinear_fusion = None
        else:
            # 只有CNN分支
            self.feature_fusion = nn.Linear(cnn_feature_dim, emb_dim)
            self.bilinear_fusion = None
        
        self.fc_classifier = nn.Linear(emb_dim, n_classes)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, 
                x: torch.Tensor, 
                x_5band: Optional[torch.Tensor] = None,
                return_embedding: bool = False) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (B, 3, H, W) - 3通道连接矩阵
            x_5band: 可选的5频带输入 (B, 3, 5, H, W) - 用于双线性池化
            return_embedding: 是否返回嵌入向量
            
        Returns:
            分类logits (B, n_classes) 或 嵌入向量 (B, emb_dim)
        """
        features = []
        
        # CNN分支（始终执行，保持向后兼容）
        cnn_x = self.metric_fusion(x)  # (B, 3, H, W) -> (B, 32, H, W)
        cnn_x = self.metric_bn(cnn_x)
        cnn_x = F.relu(cnn_x)
        
        # 注意力机制
        cnn_x = self.attention(cnn_x)  # (B, 32, H, W)
        
        # 第一个卷积块
        cnn_x = self.conv1(cnn_x)  # (B, 32, H, W) -> (B, 64, H, W)
        cnn_x = self.bn1(cnn_x)
        cnn_x = F.relu(cnn_x)
        cnn_x = self.pool1(cnn_x)  # (B, 64, H/2, W/2)
        
        # 第二个卷积块
        cnn_x = self.conv2(cnn_x)  # (B, 64, H/2, W/2) -> (B, 128, H/2, W/2)
        cnn_x = self.bn2(cnn_x)
        cnn_x = F.relu(cnn_x)
        cnn_x = self.pool2(cnn_x)  # (B, 128, H/4, W/4)
        
        # 自适应池化到1x1
        cnn_x = self.adaptive_pool(cnn_x)  # (B, 128, 1, 1)
        cnn_features = cnn_x.view(cnn_x.size(0), -1)  # (B, 128)
        features.append(cnn_features)
        
        # 双线性池化分支（如果启用且提供了5频带数据）
        if self.enable_bilinear_pooling and x_5band is not None:
            bilinear_features = self.bilinear_pool(x_5band)  # (B, bilinear_feature_dim)
            features.append(bilinear_features)
        
        # 特征融合
        if len(features) > 1:
            # 有多个特征分支，进行融合
            combined_features = torch.cat(features, dim=1)  # (B, total_feature_dim)
            if self.bilinear_fusion is not None:
                embedding = self.bilinear_fusion(combined_features)  # (B, emb_dim)
            else:
                # 如果没有双线性融合层，只使用CNN特征
                embedding = self.feature_fusion(features[0])  # (B, emb_dim)
        else:
            # 只有CNN分支
            embedding = self.feature_fusion(features[0])  # (B, emb_dim)
        
        if return_embedding:
            return embedding
        
        # 分类层
        embedding = self.dropout(embedding)
        logits = self.fc_classifier(embedding)  # (B, n_classes)
        
        return logits
    
    def get_embedding(self, x: torch.Tensor, x_5band: Optional[torch.Tensor] = None) -> torch.Tensor:
        """获取嵌入向量"""
        return self.forward(x, x_5band, return_embedding=True)
    
    def fit_bilinear_pca(self, features_5band: np.ndarray):
        """
        拟合双线性池化模块的PCA
        
        Args:
            features_5band: 5频带特征数据 (N, 3, 5, 7, 7)
        """
        if not self.enable_bilinear_pooling:
            logger.warning("双线性池化未启用，跳过PCA拟合")
            return
        
        if self.bilinear_pool.pca_components is None:
            logger.info("未配置PCA组件数，跳过PCA拟合")
            return
        
        logger.info("开始拟合双线性池化PCA...")
        
        # 转换为tensor并通过双线性池化模块（不使用PCA）
        device = next(self.parameters()).device
        features_tensor = torch.from_numpy(features_5band).float().to(device)
        
        # 临时禁用PCA以获取原始特征
        original_pca_fitted = self.bilinear_pool.pca_fitted
        self.bilinear_pool.pca_fitted = False
        
        with torch.no_grad():
            # 分批处理以避免内存问题
            batch_size = 32
            all_features = []
            
            for i in range(0, len(features_5band), batch_size):
                batch = features_tensor[i:i+batch_size]
                batch_features = self.bilinear_pool(batch)
                all_features.append(batch_features.cpu().numpy())
            
            # 拼接所有特征
            concatenated_features = np.vstack(all_features)
        
        # 恢复PCA状态并拟合
        self.bilinear_pool.pca_fitted = original_pca_fitted
        self.bilinear_pool.fit_pca(concatenated_features)
        
        logger.info("双线性池化PCA拟合完成")


class BandAggregator(nn.Module):
    """5频带加权聚合模块"""
    
    def __init__(self, n_bands: int = 5, weighting: str = "learnable"):
        super(BandAggregator, self).__init__()
        self.n_bands = n_bands
        self.weighting = weighting
        
        if weighting == "learnable":
            # 为每个指标创建独立的频带权重
            self.band_weights = nn.Parameter(torch.ones(3, n_bands))  # (3, 5) for MI/PCC/PLV
        elif weighting == "mean":
            # 均值聚合，无可学习参数
            pass
        else:
            raise ValueError(f"不支持的加权方式: {weighting}")
    
    def forward(self, x_5band: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_5band: (N, 3, 5, 7, 7) - 5频带连接矩阵
        Returns:
            x_3chan: (N, 3, 7, 7) - 聚合后的3通道矩阵
        """
        # 注意：不要使用变量名 F 以免遮蔽 torch.nn.functional as F
        N, M, B, H, W = x_5band.shape
        assert M == 3 and B == self.n_bands
        
        if self.weighting == "learnable":
            # 应用可学习权重 (softmax归一化)
            weights = F.softmax(self.band_weights, dim=1)  # (3, 5)
            
            # 对每个指标分别加权聚合
            x_3chan = torch.zeros(N, M, H, W, device=x_5band.device)
            for m in range(M):
                # 当前指标的权重 (5,)
                metric_weights = weights[m]  # (5,)
                # 加权求和 (N, 5, 7, 7) -> (N, 7, 7)
                x_3chan[:, m] = torch.sum(x_5band[:, m] * metric_weights.view(1, -1, 1, 1), dim=1)
        
        elif self.weighting == "mean":
            # 简单均值聚合
            x_3chan = torch.mean(x_5band, dim=2)  # (N, 3, 7, 7)
        
        return x_3chan
    
    def get_band_weights(self) -> Optional[torch.Tensor]:
        """获取频带权重用于可解释性分析"""
        if self.weighting == "learnable":
            return F.softmax(self.band_weights, dim=1).detach()
        return None


class MetricAggregator(nn.Module):
    """3指标加权聚合模块"""
    
    def __init__(self, weighting: str = "learnable"):
        super(MetricAggregator, self).__init__()
        self.weighting = weighting
        
        if weighting == "learnable":
            self.metric_weights = nn.Parameter(torch.ones(3))  # (3,) for MI/PCC/PLV
        elif weighting == "mean":
            pass
        else:
            raise ValueError(f"不支持的加权方式: {weighting}")
    
    def forward(self, x_3chan: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_3chan: (N, 3, 7, 7) - 3指标连接矩阵
        Returns:
            adj: (N, 7, 7) - 单一邻接矩阵
        """
        N, M, H, W = x_3chan.shape
        assert M == 3
        
        if self.weighting == "learnable":
            weights = F.softmax(self.metric_weights, dim=0)  # (3,)
            adj = torch.sum(x_3chan * weights.view(1, -1, 1, 1), dim=1)  # (N, 7, 7)
        elif self.weighting == "mean":
            adj = torch.mean(x_3chan, dim=1)  # (N, 7, 7)
        
        return adj
    
    def get_metric_weights(self) -> Optional[torch.Tensor]:
        """获取指标权重用于可解释性分析"""
        if self.weighting == "learnable":
            return F.softmax(self.metric_weights, dim=0).detach()
        return None


class GraphBuilder(nn.Module):
    """图构建模块：邻接矩阵 -> edge_index, edge_weight"""
    
    def __init__(self, add_self_loops: bool = True, normalize: bool = True):
        super(GraphBuilder, self).__init__()
        self.add_self_loops = add_self_loops
        self.normalize = normalize
    
    def forward(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            adj: (N, 7, 7) - 邻接矩阵
        Returns:
            edge_index: (2, E) - 边索引
            edge_weight: (N, E) - 边权重
        """
        N, H, W = adj.shape
        assert H == W
        
        # 对称化
        adj = 0.5 * (adj + adj.transpose(-2, -1))
        
        # 归一化到[0,1]
        if self.normalize:
            adj_min = adj.view(N, -1).min(dim=1, keepdim=True)[0].unsqueeze(-1)
            adj_max = adj.view(N, -1).max(dim=1, keepdim=True)[0].unsqueeze(-1)
            adj = (adj - adj_min) / (adj_max - adj_min + 1e-8)
        
        # 添加自环
        if self.add_self_loops:
            adj = adj + torch.eye(H, device=adj.device).unsqueeze(0)
        
        # 构建edge_index (所有可能的边，包括自环)
        row, col = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        edge_index = torch.stack([row.flatten(), col.flatten()], dim=0).to(adj.device)
        
        # 提取边权重 (N, E)
        edge_weight = adj.view(N, -1)  # (N, H*W)
        
        return edge_index, edge_weight


class GATConv(nn.Module):
    """纯PyTorch实现的图注意力卷积层"""
    
    def __init__(self, in_features: int, out_features: int, heads: int = 1, 
                 dropout: float = 0.0, alpha: float = 0.2, concat: bool = True):
        super(GATConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat
        
        # 线性变换层
        self.W = nn.Parameter(torch.zeros(size=(in_features, heads * out_features)))
        
        # 注意力机制参数
        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        
        # 初始化参数
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (N, V, F_in) - 节点特征
            edge_index: (2, E) - 边索引
            edge_weight: (N, E) - 边权重
        Returns:
            out: (N, V, F_out * heads) or (N, V, F_out)
        """
        N, V, F_in = x.shape
        
        # 线性变换 (N, V, F_in) -> (N, V, heads * F_out)
        h = torch.matmul(x, self.W)  # (N, V, heads * F_out)
        h = h.view(N, V, self.heads, self.out_features)  # (N, V, heads, F_out)
        
        # 计算注意力系数
        edge_src, edge_dst = edge_index[0], edge_index[1]
        
        # 为每个头计算注意力
        attention_outputs = []
        
        for head in range(self.heads):
            h_head = h[:, :, head, :]  # (N, V, F_out)
            
            # 构建注意力输入：拼接源节点和目标节点特征
            h_src = h_head[:, edge_src, :]  # (N, E, F_out)
            h_dst = h_head[:, edge_dst, :]  # (N, E, F_out)
            h_concat = torch.cat([h_src, h_dst], dim=-1)  # (N, E, 2*F_out)
            
            # 计算注意力分数
            e = torch.matmul(h_concat, self.a).squeeze(-1)  # (N, E)
            e = self.leakyrelu(e)
            
            # 如果有边权重，加权注意力分数
            if edge_weight is not None:
                e = e * edge_weight
            
            # 对每个目标节点的注意力分数进行softmax
            attention = torch.zeros(N, V, len(edge_dst), device=x.device)
            for i, dst_node in enumerate(edge_dst):
                # 找到指向当前目标节点的所有边
                mask = (edge_dst == dst_node)
                if mask.sum() > 0:
                    attention[:, dst_node, mask] = F.softmax(e[:, mask], dim=-1)
            
            # 应用dropout
            attention = F.dropout(attention, self.dropout, training=self.training)
            
            # 聚合邻居特征
            h_prime = torch.zeros(N, V, self.out_features, device=x.device)
            for i, dst_node in enumerate(edge_dst):
                src_node = edge_src[i]
                h_prime[:, dst_node, :] += attention[:, dst_node, i].unsqueeze(-1) * h_head[:, src_node, :]
            
            attention_outputs.append(h_prime)
        
        # 拼接或平均多头输出
        if self.concat:
            out = torch.cat(attention_outputs, dim=-1)  # (N, V, heads * F_out)
        else:
            out = torch.mean(torch.stack(attention_outputs, dim=-1), dim=-1)  # (N, V, F_out)
        
        return out


class GATEncoder(nn.Module):
    """GAT编码器"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 32, heads: int = 2, 
                 num_layers: int = 2, dropout: float = 0.3):
        super(GATEncoder, self).__init__()
        self.num_layers = num_layers
        
        self.layers = nn.ModuleList()
        
        # 第一层
        # 当仅有一层时，需要确保输出维度为 hidden_dim（而非 heads*hidden_dim），
        # 因此将 concat 设置为 False；否则将导致下游 readout 线性层输入维度不匹配。
        first_layer_concat = (num_layers > 1)
        self.layers.append(GATConv(input_dim, hidden_dim, heads=heads, 
                                  dropout=dropout, concat=first_layer_concat))
        
        # 中间层
        for _ in range(num_layers - 2):
            self.layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads,
                                      dropout=dropout, concat=True))
        
        # 最后一层（仅当层数>1时额外追加一层，输出统一为 hidden_dim）
        if num_layers > 1:
            self.layers.append(GATConv(hidden_dim * heads, hidden_dim, heads=heads,
                                      dropout=dropout, concat=False))
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (N, V, F_in) - 节点特征
            edge_index: (2, E) - 边索引  
            edge_weight: (N, E) - 边权重
        Returns:
            out: (N, V, hidden_dim) - 节点表征
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_weight)
            if i < len(self.layers) - 1:  # 不在最后一层应用激活
                x = F.elu(x)
        
        return x


class Pathway2_GATDecoder(nn.Module):
    """
    通路2: GAT解码器
    支持5频带加权 + CNN注意力 + GAT的完整流水线
    可选：真正的双线性池化模块，显式捕获跨频带交互信息
    """

    def __init__(self,
                 n_channels: int = 7,
                 n_input_channels: int = 3,  # MI, PCC, PLV
                 n_classes: int = 4,
                 emb_dim: int = 128,
                 dropout: float = 0.2,
                 use_5band: bool = True,
                 band_weighting: str = "learnable",  # "learnable" or "mean"
                 metric_weighting: str = "learnable",  # "learnable" or "mean"
                 use_cnn_attention: bool = True,
                 detach_adj: bool = True,
                 gat_hidden_dim: int = 64,
                 gat_heads: int = 4,
                 gat_layers: int = 2,
                 gat_dropout: float = 0.2,
                 node_feature_dim: int = 40,
                 enable_bilinear_pooling_gat: bool = False,
                 bilinear_projection_dim: int = 64,
                 bilinear_pca_components: Optional[int] = None,
                 bilinear_dropout: float = 0.2,
                 use_alternative_node_features: bool = False,
                 # 以下参数保留向后兼容，但不再使用
                 projection_dim: int = 256,
                 pca_components: Optional[int] = 64):
        super(Pathway2_GATDecoder, self).__init__()

        self.n_channels = n_channels
        self.n_input_channels = n_input_channels
        self.n_classes = n_classes
        self.emb_dim = emb_dim
        self.use_5band = use_5band
        self.use_cnn_attention = use_cnn_attention
        self.detach_adj = detach_adj
        self.node_feature_dim = node_feature_dim
        self.use_alternative_node_features = use_alternative_node_features

        # 根据节点特征类型调整维度
        actual_node_dim = 12 if use_alternative_node_features else node_feature_dim

        # 5频带聚合模块
        if use_5band:
            self.band_aggregator = BandAggregator(n_bands=5, weighting=band_weighting)
        else:
            self.band_aggregator = None

        # CNN注意力模块
        if use_cnn_attention:
            self.cnn_attention = BrainAdaptiveAttention(
                n_channels=n_channels,
                input_channels=n_input_channels,  # 添加输入通道数参数
                hidden=64,
                mask_type='left_right',
                enable_se=True
            )
        else:
            self.cnn_attention = None

        # 指标聚合模块
        self.metric_aggregator = MetricAggregator(weighting=metric_weighting)

        # 图构建模块
        self.graph_builder = GraphBuilder(add_self_loops=True, normalize=True)

        # 节点特征处理
        self.node_feature_processor = nn.Sequential(
            nn.Linear(actual_node_dim, actual_node_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(actual_node_dim // 2, max(actual_node_dim // 4, 4))
        ) if actual_node_dim > 0 else None

        processed_node_dim = max(actual_node_dim // 4, 4) if actual_node_dim > 0 else 8

        # 占位节点特征（当没有提供节点特征时使用）
        self.placeholder_node_features = nn.Parameter(torch.randn(n_channels, 8))

        # GAT编码器
        self.gat_encoder = GATEncoder(
            input_dim=processed_node_dim,
            hidden_dim=gat_hidden_dim,
            heads=gat_heads,
            num_layers=gat_layers,
            dropout=gat_dropout
        )

        # 图级读出
        self.readout = nn.Sequential(
            nn.Linear(gat_hidden_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 真正的双线性池化模块（显式捕获跨频带交互）
        self.enable_bilinear_pooling_gat = enable_bilinear_pooling_gat
        if self.enable_bilinear_pooling_gat:
            # 使用真正的 BilinearPool3x5 模块
            self.bilinear_pool = BilinearPool3x5(
                n_channels=n_channels,
                n_metrics=n_input_channels,  # 3 (MI, PCC, PLV)
                n_bands=5,                    # δ, θ, α, β, γ
                projection_dim=bilinear_projection_dim,
                pca_components=bilinear_pca_components,
                dropout=bilinear_dropout
            )
            bilinear_feature_dim = self.bilinear_pool.get_feature_dim()
            logger.info(f"GAT双线性池化已启用: 输出特征维度={bilinear_feature_dim}")

            # 融合后的分类头（GAT嵌入 + 双线性特征）
            self.classifier = nn.Linear(emb_dim + bilinear_feature_dim, n_classes)
        else:
            self.bilinear_pool = None
            # 标准分类头
            self.classifier = nn.Linear(emb_dim, n_classes)

        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, 
                x: torch.Tensor, 
                x_5band: Optional[torch.Tensor] = None,
                node_features: Optional[torch.Tensor] = None,
                return_embedding: bool = False) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 3通道连接矩阵 (N, 3, 7, 7) - 用于非5频带模式
            x_5band: 5频带连接矩阵 (N, 3, 5, 7, 7) - 用于5频带模式
            node_features: 节点特征 (N, 7, node_feature_dim)
            return_embedding: 是否返回嵌入向量
            
        Returns:
            分类logits (N, n_classes) 或 嵌入向量 (N, emb_dim)
        """
        N = x.shape[0] if x is not None else x_5band.shape[0]
        
        # 步骤1: 频带聚合（如果启用5频带）
        if self.use_5band and x_5band is not None:
            x_3chan = self.band_aggregator(x_5band)  # (N, 3, 7, 7)
        else:
            x_3chan = x  # 使用输入的3通道矩阵
        
        # 步骤2: CNN注意力增强（如果启用）
        if self.use_cnn_attention:
            x_3chan = self.cnn_attention(x_3chan)  # (N, 3, 7, 7)
        
        # 步骤3: 指标聚合得到邻接矩阵
        adj = self.metric_aggregator(x_3chan)  # (N, 7, 7)
        
        # 步骤4: 梯度分离（如果启用）
        if self.detach_adj:
            adj = adj.detach()
        
        # 步骤5: 构建图
        edge_index, edge_weight = self.graph_builder(adj)  # (2, E), (N, E)
        
        # 步骤6: 准备节点特征
        if node_features is not None:
            # 使用提供的节点特征
            if self.node_feature_processor is not None:
                node_feats = self.node_feature_processor(node_features)  # (N, 7, processed_dim)
            else:
                node_feats = node_features
        else:
            # 使用占位节点特征
            node_feats = self.placeholder_node_features.unsqueeze(0).expand(N, -1, -1)  # (N, 7, 8)
        
        # 步骤7: GAT编码
        node_embeddings = self.gat_encoder(node_feats, edge_index, edge_weight)  # (N, 7, hidden_dim)
        
        # 步骤8: 图级读出（全局平均池化）
        graph_embedding = torch.mean(node_embeddings, dim=1)  # (N, hidden_dim)
        
        # 步骤9: GAT嵌入
        gat_embedding = self.readout(graph_embedding)  # (N, emb_dim)
        
        # 步骤10: 双线性池化特征（如果启用）
        # 使用真正的双线性池化，显式计算频带间协方差矩阵
        if self.enable_bilinear_pooling_gat and x_5band is not None:
            # 真正的双线性池化：计算每个指标的频带间协方差矩阵
            # 输入: (N, 3, 5, 7, 7) -> 输出: (N, bilinear_feature_dim)
            bilinear_features = self.bilinear_pool(x_5band)
            # 晚期融合：拼接GAT嵌入和双线性特征
            final_embedding = torch.cat([gat_embedding, bilinear_features], dim=1)  # (N, emb_dim + bilinear_dim)
        else:
            final_embedding = gat_embedding  # (N, emb_dim)
        
        if return_embedding:
            return final_embedding
        
        # 步骤11: 分类
        logits = self.classifier(final_embedding)  # (N, n_classes)
        return logits
    
    def get_embedding(self, x: torch.Tensor, x_5band: Optional[torch.Tensor] = None,
                     node_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """获取嵌入向量"""
        return self.forward(x, x_5band, node_features, return_embedding=True)

    def fit_bilinear_pca(self, features_5band: np.ndarray):
        """
        拟合双线性池化模块的PCA（如果启用）

        Args:
            features_5band: 5频带特征数据 (N, 3, 5, 7, 7)
        """
        if not self.enable_bilinear_pooling_gat:
            logger.warning("GAT双线性池化未启用，跳过PCA拟合")
            return

        if self.bilinear_pool.pca_components is None:
            logger.info("未配置PCA组件数，跳过PCA拟合")
            return

        logger.info("开始拟合GAT双线性池化PCA...")

        # 转换为tensor并通过双线性池化模块（不使用PCA）
        device = next(self.parameters()).device
        features_tensor = torch.from_numpy(features_5band).float().to(device)

        # 临时禁用PCA以获取原始特征
        original_pca_fitted = self.bilinear_pool.pca_fitted
        self.bilinear_pool.pca_fitted = False

        with torch.no_grad():
            # 分批处理以避免内存问题
            batch_size = 32
            all_features = []

            for i in range(0, len(features_5band), batch_size):
                batch = features_tensor[i:i+batch_size]
                batch_features = self.bilinear_pool(batch)
                all_features.append(batch_features.cpu().numpy())

            # 拼接所有特征
            concatenated_features = np.vstack(all_features)

        # 恢复PCA状态并拟合
        self.bilinear_pool.pca_fitted = original_pca_fitted
        self.bilinear_pool.fit_pca(concatenated_features)

        logger.info("GAT双线性池化PCA拟合完成")

    def get_interpretability_info(self) -> Dict:
        """获取可解释性信息"""
        info = {}

        # 频带权重
        if self.band_aggregator is not None:
            band_weights = self.band_aggregator.get_band_weights()
            if band_weights is not None:
                info['band_weights'] = band_weights.cpu().numpy()

        # 指标权重
        metric_weights = self.metric_aggregator.get_metric_weights()
        if metric_weights is not None:
            info['metric_weights'] = metric_weights.cpu().numpy()

        # 双线性池化信息
        if self.enable_bilinear_pooling_gat and self.bilinear_pool is not None:
            info['bilinear_pooling_enabled'] = True
            info['bilinear_feature_dim'] = self.bilinear_pool.get_feature_dim()

            # 如果PCA已拟合，添加解释方差信息
            if self.bilinear_pool.pca_fitted and self.bilinear_pool.pca is not None:
                info['bilinear_pca_explained_variance'] = float(
                    self.bilinear_pool.pca.explained_variance_ratio_.sum()
                )
                info['bilinear_pca_components'] = self.bilinear_pool.pca_components
        else:
            info['bilinear_pooling_enabled'] = False

        return info


class Pathway1_TabularMLP(nn.Module):
    """
    通路1: 表格特征MLP (可选，用于端到端训练)
    如果使用sklearn stacking，则不需要此模块
    """
    
    def __init__(self, 
                 input_dim: int,
                 n_classes: int = 4,
                 hidden_dims: list = [256, 128, 64],
                 emb_dim: int = 128,
                 dropout: float = 0.3):
        super(Pathway1_TabularMLP, self).__init__()
        
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.emb_dim = emb_dim
        
        # 构建MLP层
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # 嵌入层和分类层
        self.fc_emb = nn.Linear(prev_dim, emb_dim)
        self.fc_classifier = nn.Linear(emb_dim, n_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 (B, input_dim)
            return_embedding: 是否返回嵌入向量
            
        Returns:
            分类logits (B, n_classes) 或 嵌入向量 (B, emb_dim)
        """
        x = self.feature_extractor(x)  # (B, hidden_dims[-1])
        
        embedding = self.fc_emb(x)  # (B, emb_dim)
        embedding = F.relu(embedding)
        
        if return_embedding:
            return embedding
        
        logits = self.fc_classifier(embedding)  # (B, n_classes)
        return logits
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取嵌入向量"""
        return self.forward(x, return_embedding=True)


class FusionHead(nn.Module):
    """融合头模块"""
    
    def __init__(self, 
                 n_classes: int = 4,
                 fusion_type: str = 'weighted_average',
                 emb_dim: int = 128):
        super(FusionHead, self).__init__()
        
        self.n_classes = n_classes
        self.fusion_type = fusion_type
        self.emb_dim = emb_dim
        
        if fusion_type == 'weighted_average':
            # 可学习的权重参数
            self.pathway1_weight = nn.Parameter(torch.tensor(0.5))
            self.pathway2_weight = nn.Parameter(torch.tensor(0.5))
        
        elif fusion_type == 'mlp_fusion':
            # MLP融合
            self.fusion_mlp = nn.Sequential(
                nn.Linear(n_classes * 2, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, n_classes)
            )
        
        elif fusion_type == 'embedding_fusion':
            # 嵌入级融合
            self.fusion_mlp = nn.Sequential(
                nn.Linear(emb_dim * 2, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, n_classes)
            )
    
    def forward(self, 
                pathway1_output: torch.Tensor, 
                pathway2_output: torch.Tensor) -> torch.Tensor:
        """
        融合两个通路的输出
        
        Args:
            pathway1_output: 通路1输出 (logits或embedding)
            pathway2_output: 通路2输出 (logits或embedding)
            
        Returns:
            融合后的logits (B, n_classes)
        """
        if self.fusion_type == 'weighted_average':
            # 加权平均 (需要输入是概率或logits)
            weights = F.softmax(torch.stack([self.pathway1_weight, self.pathway2_weight]), dim=0)
            fused = weights[0] * pathway1_output + weights[1] * pathway2_output
            
        elif self.fusion_type == 'mlp_fusion':
            # MLP融合logits
            concatenated = torch.cat([pathway1_output, pathway2_output], dim=1)
            fused = self.fusion_mlp(concatenated)
            
        elif self.fusion_type == 'embedding_fusion':
            # 嵌入级融合
            concatenated = torch.cat([pathway1_output, pathway2_output], dim=1)
            fused = self.fusion_mlp(concatenated)
        
        else:
            raise ValueError(f"不支持的融合类型: {self.fusion_type}")
        
        return fused


class DualPathwayModel(nn.Module):
    """双通路完整模型"""
    
    def __init__(self,
                 tabular_input_dim: int,
                 n_channels: int = 7,
                 n_classes: int = 4,
                 emb_dim: int = 128,
                 fusion_type: str = 'weighted_average',
                 use_tabular_mlp: bool = False):
        super(DualPathwayModel, self).__init__()
        
        self.use_tabular_mlp = use_tabular_mlp
        self.fusion_type = fusion_type
        
        # 通路2: 脑网络解码器
        self.pathway2 = Pathway2_BrainNetworkDecoder(
            n_channels=n_channels,
            n_classes=n_classes,
            emb_dim=emb_dim
        )
        
        # 通路1: 表格特征MLP (可选)
        if use_tabular_mlp:
            self.pathway1 = Pathway1_TabularMLP(
                input_dim=tabular_input_dim,
                n_classes=n_classes,
                emb_dim=emb_dim
            )
        
        # 融合头
        self.fusion_head = FusionHead(
            n_classes=n_classes,
            fusion_type=fusion_type,
            emb_dim=emb_dim
        )
    
    def forward(self, 
                tabular_input: Optional[torch.Tensor] = None,
                connectivity_input: Optional[torch.Tensor] = None,
                mode: str = 'fusion') -> torch.Tensor:
        """
        前向传播
        
        Args:
            tabular_input: 表格特征输入 (B, tabular_dim)
            connectivity_input: 连接矩阵输入 (B, 3, H, W)
            mode: 运行模式 ('pathway1', 'pathway2', 'fusion')
            
        Returns:
            分类logits (B, n_classes)
        """
        if mode == 'pathway1':
            if not self.use_tabular_mlp:
                raise ValueError("通路1模式需要启用tabular MLP")
            return self.pathway1(tabular_input)
        
        elif mode == 'pathway2':
            return self.pathway2(connectivity_input)
        
        elif mode == 'fusion':
            # 获取两个通路的输出
            if self.fusion_type == 'embedding_fusion':
                # 嵌入级融合
                pathway1_emb = self.pathway1.get_embedding(tabular_input) if self.use_tabular_mlp else None
                pathway2_emb = self.pathway2.get_embedding(connectivity_input)
                
                if pathway1_emb is None:
                    raise ValueError("嵌入级融合需要启用tabular MLP")
                
                return self.fusion_head(pathway1_emb, pathway2_emb)
            else:
                # logits级融合
                pathway1_logits = self.pathway1(tabular_input) if self.use_tabular_mlp else None
                pathway2_logits = self.pathway2(connectivity_input)
                
                if pathway1_logits is None:
                    raise ValueError("logits级融合需要通路1输出")
                
                return self.fusion_head(pathway1_logits, pathway2_logits)
        
        else:
            raise ValueError(f"不支持的模式: {mode}")


def test_models():
    """测试模型"""
    batch_size = 4
    n_channels = 7
    tabular_dim = 100
    
    # 创建测试数据
    connectivity_input = torch.randn(batch_size, 3, n_channels, n_channels)
    tabular_input = torch.randn(batch_size, tabular_dim)
    
    print("测试通路2模型...")
    pathway2 = Pathway2_BrainNetworkDecoder(n_channels=n_channels)
    output2 = pathway2(connectivity_input)
    print(f"通路2输出形状: {output2.shape}")
    
    print("测试通路1模型...")
    pathway1 = Pathway1_TabularMLP(input_dim=tabular_dim)
    output1 = pathway1(tabular_input)
    print(f"通路1输出形状: {output1.shape}")
    
    print("测试双通路模型...")
    dual_model = DualPathwayModel(
        tabular_input_dim=tabular_dim,
        use_tabular_mlp=True,
        fusion_type='weighted_average'
    )
    
    # 测试不同模式
    output_p1 = dual_model(tabular_input=tabular_input, mode='pathway1')
    output_p2 = dual_model(connectivity_input=connectivity_input, mode='pathway2')
    output_fusion = dual_model(tabular_input=tabular_input, 
                              connectivity_input=connectivity_input, 
                              mode='fusion')
    
    print(f"通路1模式输出: {output_p1.shape}")
    print(f"通路2模式输出: {output_p2.shape}")
    print(f"融合模式输出: {output_fusion.shape}")
    
    print("模型测试完成!")


if __name__ == "__main__":
    test_models()
