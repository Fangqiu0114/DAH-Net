"""
双通路数据加载与预处理工具
支持表格特征与脑功能连接矩阵的对齐加载
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, Dict, Optional, List
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DualPathwayDataLoader:
    """双通路数据加载器"""
    
    def __init__(self, 
                 features_path: str,
                 connectivity_base_path: str,
                 channel_names: List[str] = None,
                 # 5频带连接性数据配置
                 connectivity_5band_path: str = None,
                 enable_5band_loading: bool = False):
        """
        初始化数据加载器
        
        Args:
            features_path: full_dataset.csv路径
            connectivity_base_path: Visual functional connectivity基础路径
            channel_names: EEG通道名称列表
            connectivity_5band_path: 5频带连接性数据路径
            enable_5band_loading: 是否启用5频带数据加载
        """
        self.features_path = features_path
        self.connectivity_base_path = connectivity_base_path
        self.connectivity_5band_path = connectivity_5band_path
        self.enable_5band_loading = enable_5band_loading
        self.channel_names = channel_names or ['CP5', 'P3', 'Pz', 'Cz', 'Fz', 'P4', 'CP6']
        self.n_channels = len(self.channel_names)
        
        # 频带名称
        self.band_names = ['delta', 'theta', 'alpha', 'beta', 'gamma']
        self.n_bands = len(self.band_names)
        
        # 预处理统计量（训练时计算，测试时使用）
        self.matrix_stats = None
        self.matrix_5band_stats = None
        self.feature_scaler = None
        
        logger.info(f"初始化数据加载器: {self.n_channels}通道")
        logger.info(f"通道顺序: {self.channel_names}")
        if enable_5band_loading:
            logger.info(f"启用5频带数据加载: {connectivity_5band_path}")
            logger.info(f"频带顺序: {self.band_names}")
    
    def load_features_and_labels(self) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        加载表格特征和标签
        
        Returns:
            features_df: 包含epoch_id的完整DataFrame
            X_tabular: 数值特征矩阵
            y: 标签数组
        """
        logger.info(f"加载特征文件: {self.features_path}")
        df = pd.read_csv(self.features_path)
        
        # 获取epoch_id（最后一列）
        epoch_ids = df.iloc[:, -1].values
        
        # 获取标签（假设倒数第二列是label，需要根据实际情况调整）
        # 这里需要确认label列的位置
        if 'label' in df.columns:
            y = df['label'].values
        else:
            # 如果没有label列，假设倒数第二列是标签
            y = df.iloc[:, -2].values
        
        # 获取数值特征（只保留数值列，排除非数值列和标识列）
        exclude_cols = ['label', 'subject_id', 'session_name', 'epoch_id']
        
        # 首先排除已知的非数值列
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # 进一步筛选：只保留数值类型的列
        numeric_cols = []
        for col in feature_cols:
            try:
                # 尝试转换为数值类型
                pd.to_numeric(df[col], errors='raise')
                numeric_cols.append(col)
            except (ValueError, TypeError):
                logger.warning(f"跳过非数值列: {col}")
                continue
        
        if not numeric_cols:
            # 如果没有找到明确的数值列，使用位置索引（排除最后2列）
            logger.warning("未找到明确的数值列，使用位置索引")
            X_tabular = df.iloc[:, :-2].select_dtypes(include=[np.number]).values
        else:
            X_tabular = df[numeric_cols].values
        
        logger.info(f"加载完成: {len(df)}个样本, {X_tabular.shape[1]}个特征")
        logger.info(f"标签分布: {np.bincount(y.astype(int))}")
        
        return df, X_tabular, y
    
    def _preprocess_matrix(self, matrix: np.ndarray, matrix_type: str) -> np.ndarray:
        """
        预处理单个连接矩阵
        
        Args:
            matrix: 原始矩阵
            matrix_type: 矩阵类型 ('MI', 'PCC', 'PLV')
            
        Returns:
            预处理后的矩阵
        """
        # 确保矩阵是正确的形状
        if matrix.shape != (self.n_channels, self.n_channels):
            raise ValueError(f"矩阵形状错误: {matrix.shape}, 期望: ({self.n_channels}, {self.n_channels})")
        
        # 对称化
        matrix = 0.5 * (matrix + matrix.T)
        
        # 对角线清零
        np.fill_diagonal(matrix, 0.0)
        
        # 根据矩阵类型进行变换
        if matrix_type == 'PCC':
            # Fisher-z变换
            matrix = np.arctanh(np.clip(matrix, -0.999, 0.999))
        elif matrix_type == 'PLV':
            # logit变换
            eps = 1e-6
            matrix = np.log(np.clip(matrix, eps, 1-eps) / 
                           np.clip(1-matrix, eps, 1-eps))
        elif matrix_type == 'MI':
            # log1p变换
            matrix = np.log1p(np.maximum(matrix, 0))  # 确保非负
        
        return matrix
    
    def load_connectivity_matrices(self, epoch_ids: np.ndarray, 
                                 fit_stats: bool = False) -> Tuple[np.ndarray, List[int]]:
        """
        加载连接矩阵
        
        Args:
            epoch_ids: epoch ID数组
            fit_stats: 是否计算标准化统计量（训练时True）
            
        Returns:
            matrices: 形状为(N, 3, H, W)的矩阵数组
            valid_indices: 有效样本的索引列表
        """
        matrices = []
        valid_indices = []
        
        # 收集所有矩阵用于统计量计算
        all_mi_matrices = []
        all_pcc_matrices = []
        all_plv_matrices = []
        
        for idx, epoch_id in enumerate(epoch_ids):
            try:
                # 构建文件路径（需要推断subject信息）
                mi_matrix, pcc_matrix, plv_matrix = self._load_single_epoch_matrices(epoch_id)
                
                if mi_matrix is not None and pcc_matrix is not None and plv_matrix is not None:
                    # 预处理
                    mi_processed = self._preprocess_matrix(mi_matrix, 'MI')
                    pcc_processed = self._preprocess_matrix(pcc_matrix, 'PCC')
                    plv_processed = self._preprocess_matrix(plv_matrix, 'PLV')
                    
                    if fit_stats:
                        all_mi_matrices.append(mi_processed)
                        all_pcc_matrices.append(pcc_processed)
                        all_plv_matrices.append(plv_processed)
                    
                    # 拼接为3通道矩阵
                    matrix_3d = np.stack([mi_processed, pcc_processed, plv_processed], axis=0)
                    matrices.append(matrix_3d)
                    valid_indices.append(idx)
                    
            except Exception as e:
                logger.warning(f"加载epoch {epoch_id}失败: {e}")
                continue
        
        if not matrices:
            raise ValueError("没有成功加载任何矩阵")
        
        matrices = np.array(matrices)  # (N, 3, H, W)
        
        # 计算或应用标准化统计量
        if fit_stats:
            self._fit_matrix_stats(all_mi_matrices, all_pcc_matrices, all_plv_matrices)
        
        if self.matrix_stats is not None:
            matrices = self._apply_matrix_normalization(matrices)
        
        logger.info(f"成功加载{len(matrices)}个连接矩阵，有效率: {len(valid_indices)}/{len(epoch_ids)}")
        
        return matrices, valid_indices
    
    def _load_single_epoch_matrices(self, epoch_id: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        加载单个epoch的三种连接矩阵
        
        Args:
            epoch_id: epoch标识符
            
        Returns:
            MI, PCC, PLV矩阵的元组
        """
        # 需要从epoch_id推断subject信息
        # 假设epoch_id格式包含subject信息，或者需要遍历所有subject目录
        
        mi_matrix = None
        pcc_matrix = None
        plv_matrix = None
        
        # 遍历所有subject目录寻找对应的epoch文件
        connectivity_path = Path(self.connectivity_base_path)
        
        for subject_dir in connectivity_path.glob("subject_*"):
            if not subject_dir.is_dir():
                continue
                
            # 尝试加载三种矩阵
            mi_file = subject_dir / "MI" / f"{epoch_id}_MI_matrix.csv"
            pcc_file = subject_dir / "PCC" / f"{epoch_id}_PCC_matrix.csv"
            plv_file = subject_dir / "PLV" / f"{epoch_id}_PLV_matrix.csv"
            
            if mi_file.exists() and pcc_file.exists() and plv_file.exists():
                try:
                    mi_matrix = pd.read_csv(mi_file, index_col=0).values
                    pcc_matrix = pd.read_csv(pcc_file, index_col=0).values
                    plv_matrix = pd.read_csv(plv_file, index_col=0).values
                    break
                except Exception as e:
                    logger.warning(f"读取矩阵文件失败 {epoch_id}: {e}")
                    continue
        
        return mi_matrix, pcc_matrix, plv_matrix
    
    def load_5band_connectivity_matrices(self, epoch_ids: np.ndarray, 
                                       fit_stats: bool = False) -> Tuple[Optional[np.ndarray], List[int]]:
        """
        加载5频带连接矩阵
        
        Args:
            epoch_ids: epoch ID数组
            fit_stats: 是否计算标准化统计量（训练时True）
            
        Returns:
            matrices_5band: 形状为(N, 3, 5, H, W)的5频带矩阵数组，如果未启用则返回None
            valid_indices: 有效样本的索引列表
        """
        if not self.enable_5band_loading or self.connectivity_5band_path is None:
            logger.info("5频带数据加载未启用，返回None")
            return None, list(range(len(epoch_ids)))
        
        matrices_5band = []
        valid_indices = []
        
        # 收集所有5频带矩阵用于统计量计算
        all_5band_matrices = []
        
        connectivity_5band_path = Path(self.connectivity_5band_path)
        
        for idx, epoch_id in enumerate(epoch_ids):
            try:
                # 加载单个epoch的5频带矩阵
                matrix_5band = self._load_single_epoch_5band_matrix(epoch_id, connectivity_5band_path)
                
                if matrix_5band is not None:
                    # 预处理5频带矩阵
                    matrix_5band_processed = self._preprocess_5band_matrix(matrix_5band)
                    
                    if fit_stats:
                        all_5band_matrices.append(matrix_5band_processed)
                    
                    matrices_5band.append(matrix_5band_processed)
                    valid_indices.append(idx)
                    
            except Exception as e:
                logger.warning(f"加载5频带epoch {epoch_id}失败: {e}")
                continue
        
        if not matrices_5band:
            logger.warning("没有成功加载任何5频带矩阵")
            return None, []
        
        matrices_5band = np.array(matrices_5band)  # (N, 3, 5, H, W)
        
        # 计算或应用5频带标准化统计量
        if fit_stats:
            self._fit_5band_matrix_stats(all_5band_matrices)
        
        if self.matrix_5band_stats is not None:
            matrices_5band = self._apply_5band_matrix_normalization(matrices_5band)
        
        logger.info(f"成功加载{len(matrices_5band)}个5频带连接矩阵，有效率: {len(valid_indices)}/{len(epoch_ids)}")
        
        return matrices_5band, valid_indices
    
    def _load_single_epoch_5band_matrix(self, epoch_id: str, connectivity_5band_path: Path) -> Optional[np.ndarray]:
        """
        加载单个epoch的5频带连接矩阵
        
        Args:
            epoch_id: epoch标识符，如 "2025-07-09_14-04-30_epoch_0_baseline1_fms0"
            connectivity_5band_path: 5频带连接性数据路径
            
        Returns:
            形状为(3, 5, 7, 7)的5频带矩阵，如果加载失败则返回None
        """
        # 从epoch_id中提取被试信息
        # epoch_id格式: "2025-07-09_14-04-30_epoch_0_baseline1_fms0"
        # 需要找到对应的被试目录和文件
        
        # 遍历所有subject目录寻找对应的epoch文件
        for subject_dir in connectivity_5band_path.glob("subject_*"):
            if not subject_dir.is_dir():
                continue
            
            # 查找匹配的5频带矩阵文件 (MI, PCC, PLV)
            mi_file = subject_dir / f"{epoch_id}_mi.npy"
            pcc_file = subject_dir / f"{epoch_id}_pcc.npy"
            plv_file = subject_dir / f"{epoch_id}_plv.npy"
            
            # 检查所有三个文件是否都存在
            if mi_file.exists() and pcc_file.exists() and plv_file.exists():
                try:
                    # 加载三个指标的5频带矩阵
                    mi_matrix = np.load(mi_file)      # (5, 7, 7)
                    pcc_matrix = np.load(pcc_file)    # (5, 7, 7)
                    plv_matrix = np.load(plv_file)    # (5, 7, 7)
                    
                    # 验证每个矩阵的形状
                    expected_single_shape = (self.n_bands, self.n_channels, self.n_channels)
                    if (mi_matrix.shape == expected_single_shape and 
                        pcc_matrix.shape == expected_single_shape and 
                        plv_matrix.shape == expected_single_shape):
                        
                        # 组合成(3, 5, 7, 7)的矩阵
                        # 按照MI, PCC, PLV的顺序堆叠
                        matrix_5band = np.stack([mi_matrix, pcc_matrix, plv_matrix], axis=0)
                        
                        return matrix_5band
                    else:
                        logger.warning(f"5频带矩阵形状错误 {epoch_id}: MI{mi_matrix.shape}, PCC{pcc_matrix.shape}, PLV{plv_matrix.shape}")
                        continue
                        
                except Exception as e:
                    logger.warning(f"读取5频带矩阵文件失败 {epoch_id}: {e}")
                    continue
        
        return None
    
    def _preprocess_5band_matrix(self, matrix_5band: np.ndarray) -> np.ndarray:
        """
        预处理5频带连接矩阵
        
        Args:
            matrix_5band: 原始5频带矩阵 (3, 5, 7, 7)
            
        Returns:
            预处理后的5频带矩阵 (3, 5, 7, 7)
        """
        M, F, H, W = matrix_5band.shape
        processed_matrix = np.zeros_like(matrix_5band)
        
        # 对每个指标和每个频带分别预处理
        for m in range(M):  # 3个指标
            for f in range(F):  # 5个频带
                matrix_2d = matrix_5band[m, f, :, :]  # (7, 7)
                
                # 根据指标类型进行预处理
                if m == 0:  # PLV (假设顺序是PLV, PCC, MI)
                    processed_matrix[m, f, :, :] = self._preprocess_matrix(matrix_2d, 'PLV')
                elif m == 1:  # PCC
                    processed_matrix[m, f, :, :] = self._preprocess_matrix(matrix_2d, 'PCC')
                elif m == 2:  # MI
                    processed_matrix[m, f, :, :] = self._preprocess_matrix(matrix_2d, 'MI')
        
        return processed_matrix
    
    def _fit_5band_matrix_stats(self, matrices_5band: List[np.ndarray]):
        """计算5频带矩阵标准化统计量"""
        
        # 将所有5频带矩阵按指标和频带分组计算统计量
        all_matrices = np.array(matrices_5band)  # (N, 3, 5, 7, 7)
        
        stats = {}
        metric_names = ['plv', 'pcc', 'mi']
        
        for m, metric_name in enumerate(metric_names):
            for f, band_name in enumerate(self.band_names):
                # 提取当前指标和频带的所有矩阵
                matrices_subset = all_matrices[:, m, f, :, :].flatten()
                
                key_mean = f'{metric_name}_{band_name}_mean'
                key_std = f'{metric_name}_{band_name}_std'
                
                stats[key_mean] = matrices_subset.mean()
                stats[key_std] = matrices_subset.std()
        
        self.matrix_5band_stats = stats
        
        logger.info("5频带矩阵标准化统计量:")
        for key, value in self.matrix_5band_stats.items():
            logger.info(f"  {key}: {value:.4f}")
    
    def _apply_5band_matrix_normalization(self, matrices_5band: np.ndarray) -> np.ndarray:
        """应用5频带矩阵标准化"""
        if self.matrix_5band_stats is None:
            logger.warning("未找到5频带标准化统计量，跳过标准化")
            return matrices_5band
        
        normalized = matrices_5band.copy()
        metric_names = ['plv', 'pcc', 'mi']
        
        for m, metric_name in enumerate(metric_names):
            for f, band_name in enumerate(self.band_names):
                key_mean = f'{metric_name}_{band_name}_mean'
                key_std = f'{metric_name}_{band_name}_std'
                
                if key_mean in self.matrix_5band_stats and key_std in self.matrix_5band_stats:
                    mean_val = self.matrix_5band_stats[key_mean]
                    std_val = self.matrix_5band_stats[key_std]
                    
                    normalized[:, m, f, :, :] = (normalized[:, m, f, :, :] - mean_val) / std_val
        
        return normalized
    
    def _fit_matrix_stats(self, mi_matrices: List[np.ndarray], 
                         pcc_matrices: List[np.ndarray], 
                         plv_matrices: List[np.ndarray]):
        """计算矩阵标准化统计量"""
        
        # 将所有矩阵展平计算统计量
        mi_flat = np.concatenate([m.flatten() for m in mi_matrices])
        pcc_flat = np.concatenate([m.flatten() for m in pcc_matrices])
        plv_flat = np.concatenate([m.flatten() for m in plv_matrices])
        
        self.matrix_stats = {
            'mi_mean': mi_flat.mean(),
            'mi_std': mi_flat.std(),
            'pcc_mean': pcc_flat.mean(),
            'pcc_std': pcc_flat.std(),
            'plv_mean': plv_flat.mean(),
            'plv_std': plv_flat.std()
        }
        
        logger.info("矩阵标准化统计量:")
        for key, value in self.matrix_stats.items():
            logger.info(f"  {key}: {value:.4f}")
    
    def _apply_matrix_normalization(self, matrices: np.ndarray) -> np.ndarray:
        """应用矩阵标准化"""
        if self.matrix_stats is None:
            logger.warning("未找到标准化统计量，跳过标准化")
            return matrices
        
        normalized = matrices.copy()
        
        # 对每个通道分别标准化
        # 通道0: MI
        normalized[:, 0] = (normalized[:, 0] - self.matrix_stats['mi_mean']) / self.matrix_stats['mi_std']
        # 通道1: PCC  
        normalized[:, 1] = (normalized[:, 1] - self.matrix_stats['pcc_mean']) / self.matrix_stats['pcc_std']
        # 通道2: PLV
        normalized[:, 2] = (normalized[:, 2] - self.matrix_stats['plv_mean']) / self.matrix_stats['plv_std']
        
        return normalized
    
    def load_dual_pathway_data(self, train_ratio: float = 0.8, 
                              random_state: int = 42, 
                              stratify: bool = True) -> Dict:
        """
        加载双通路数据并划分训练/测试集
        
        Args:
            train_ratio: 训练集比例
            random_state: 随机种子
            stratify: 是否分层采样
            
        Returns:
            包含训练/测试数据的字典
        """
        from sklearn.model_selection import train_test_split
        
        # 加载特征和标签
        features_df, X_tabular, y = self.load_features_and_labels()
        epoch_ids = features_df.iloc[:, -1].values
        
        # 划分训练/测试集
        if stratify:
            train_idx, test_idx = train_test_split(
                range(len(X_tabular)), 
                test_size=1-train_ratio,
                random_state=random_state,
                stratify=y
            )
        else:
            train_idx, test_idx = train_test_split(
                range(len(X_tabular)), 
                test_size=1-train_ratio,
                random_state=random_state
            )
        
        # 分割数据
        X_train_tab = X_tabular[train_idx]
        X_test_tab = X_tabular[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]
        train_epoch_ids = epoch_ids[train_idx]
        test_epoch_ids = epoch_ids[test_idx]
        
        # 标准化表格特征
        self.feature_scaler = StandardScaler()
        X_train_tab_scaled = self.feature_scaler.fit_transform(X_train_tab)
        X_test_tab_scaled = self.feature_scaler.transform(X_test_tab)
        
        # 加载连接矩阵
        logger.info("加载训练集连接矩阵...")
        train_matrices, train_valid_idx = self.load_connectivity_matrices(train_epoch_ids, fit_stats=True)
        
        logger.info("加载测试集连接矩阵...")
        test_matrices, test_valid_idx = self.load_connectivity_matrices(test_epoch_ids, fit_stats=False)
        
        # 加载5频带连接矩阵（如果启用）
        train_matrices_5band = None
        test_matrices_5band = None
        train_5band_valid_idx = train_valid_idx
        test_5band_valid_idx = test_valid_idx
        
        if self.enable_5band_loading:
            logger.info("加载训练集5频带连接矩阵...")
            train_matrices_5band, train_5band_valid_idx = self.load_5band_connectivity_matrices(
                train_epoch_ids, fit_stats=True)
            
            logger.info("加载测试集5频带连接矩阵...")
            test_matrices_5band, test_5band_valid_idx = self.load_5band_connectivity_matrices(
                test_epoch_ids, fit_stats=False)
            
            # 如果5频带数据加载成功，需要对齐有效索引
            if train_matrices_5band is not None and test_matrices_5band is not None:
                # 取两种数据都有效的样本的交集
                train_valid_idx = list(set(train_valid_idx) & set(train_5band_valid_idx))
                test_valid_idx = list(set(test_valid_idx) & set(test_5band_valid_idx))
                
                # 重新对齐5频带数据
                train_5band_reindex = [train_5band_valid_idx.index(i) for i in train_valid_idx if i in train_5band_valid_idx]
                test_5band_reindex = [test_5band_valid_idx.index(i) for i in test_valid_idx if i in test_5band_valid_idx]
                
                train_matrices_5band = train_matrices_5band[train_5band_reindex]
                test_matrices_5band = test_matrices_5band[test_5band_reindex]
                
                # 重新对齐常规连接矩阵
                train_conn_reindex = [train_valid_idx.index(i) for i in train_valid_idx]
                test_conn_reindex = [test_valid_idx.index(i) for i in test_valid_idx]
                
                train_matrices = train_matrices[train_conn_reindex]
                test_matrices = test_matrices[test_conn_reindex]
        
        # 对齐有效样本
        X_train_tab_aligned = X_train_tab_scaled[train_valid_idx]
        y_train_aligned = y_train[train_valid_idx]
        train_original_idx = [train_idx[i] for i in train_valid_idx]
        
        X_test_tab_aligned = X_test_tab_scaled[test_valid_idx]
        y_test_aligned = y_test[test_valid_idx]
        test_original_idx = [test_idx[i] for i in test_valid_idx]
        
        result = {
            'train': {
                'X_tabular': X_train_tab_aligned,
                'X_connectivity': train_matrices,
                'X_connectivity_5band': train_matrices_5band,
                'y': y_train_aligned,
                'original_indices': train_original_idx
            },
            'test': {
                'X_tabular': X_test_tab_aligned,
                'X_connectivity': test_matrices,
                'X_connectivity_5band': test_matrices_5band,
                'y': y_test_aligned,
                'original_indices': test_original_idx
            },
            'feature_scaler': self.feature_scaler,
            'matrix_stats': self.matrix_stats,
            'matrix_5band_stats': self.matrix_5band_stats,
            'channel_names': self.channel_names,
            'enable_5band_loading': self.enable_5band_loading
        }
        
        logger.info(f"数据加载完成:")
        logger.info(f"  训练集: {len(X_train_tab_aligned)}个样本")
        logger.info(f"  测试集: {len(X_test_tab_aligned)}个样本")
        logger.info(f"  特征维度: {X_train_tab_aligned.shape[1]}")
        logger.info(f"  矩阵形状: {train_matrices.shape}")
        if train_matrices_5band is not None:
            logger.info(f"  5频带矩阵形状: {train_matrices_5band.shape}")

        return result

    def prepare_kfold_data(self, n_splits: int = 5, n_repeats: int = 1,
                           random_state: int = 42) -> Dict:
        """
        准备 K-Fold 交叉验证所需的全量数据

        Args:
            n_splits: K折数
            n_repeats: 重复次数
            random_state: 随机种子

        Returns:
            包含全量数据和折划分索引的字典
        """
        # 加载全部特征和标签
        features_df, X_tabular, y = self.load_features_and_labels()
        epoch_ids = features_df.iloc[:, -1].values

        # 加载全部连接矩阵（使用训练模式计算统计量）
        logger.info("加载全部连接矩阵...")
        all_matrices, valid_indices = self.load_connectivity_matrices(epoch_ids, fit_stats=True)

        # 加载5频带连接矩阵（如果启用）
        all_matrices_5band = None
        if self.enable_5band_loading:
            logger.info("加载全部5频带连接矩阵...")
            all_matrices_5band, valid_5band_indices = self.load_5band_connectivity_matrices(
                epoch_ids, fit_stats=True)

            if all_matrices_5band is not None:
                # 取交集
                valid_indices = list(set(valid_indices) & set(valid_5band_indices))

                # 重新对齐数据
                reindex_5band = [valid_5band_indices.index(i) for i in valid_indices if i in valid_5band_indices]
                all_matrices_5band = all_matrices_5band[reindex_5band]

                reindex_conn = [i for i in range(len(all_matrices)) if i in valid_indices]
                all_matrices = all_matrices[reindex_conn]

        # 对齐有效样本
        X_tabular_aligned = X_tabular[valid_indices]
        y_aligned = y[valid_indices]
        epoch_ids_aligned = epoch_ids[valid_indices]

        # 创建 K-Fold 划分器
        if n_repeats > 1:
            kfold = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                            random_state=random_state)
        else:
            kfold = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                    random_state=random_state)

        # 生成所有折的索引
        fold_indices = list(kfold.split(X_tabular_aligned, y_aligned))

        logger.info(f"K-Fold数据准备完成:")
        logger.info(f"  总样本数: {len(X_tabular_aligned)}")
        logger.info(f"  折数: {n_splits}, 重复次数: {n_repeats}")
        logger.info(f"  总训练轮次: {len(fold_indices)}")
        logger.info(f"  类别分布: {np.bincount(y_aligned.astype(int))}")

        return {
            'X_tabular': X_tabular_aligned,
            'X_connectivity': all_matrices,
            'X_connectivity_5band': all_matrices_5band,
            'y': y_aligned,
            'epoch_ids': epoch_ids_aligned,
            'fold_indices': fold_indices,
            'n_splits': n_splits,
            'n_repeats': n_repeats,
            'channel_names': self.channel_names,
            'enable_5band_loading': self.enable_5band_loading
        }

    def get_fold_data(self, kfold_data: Dict, fold_idx: int) -> Dict:
        """
        获取指定折的训练/验证数据

        Args:
            kfold_data: prepare_kfold_data 返回的数据
            fold_idx: 折索引

        Returns:
            包含该折训练/验证数据的字典
        """
        train_indices, val_indices = kfold_data['fold_indices'][fold_idx]

        X_tabular = kfold_data['X_tabular']
        X_connectivity = kfold_data['X_connectivity']
        X_connectivity_5band = kfold_data['X_connectivity_5band']
        y = kfold_data['y']

        # 分割数据
        X_train_tab = X_tabular[train_indices]
        X_val_tab = X_tabular[val_indices]
        y_train = y[train_indices]
        y_val = y[val_indices]

        X_train_conn = X_connectivity[train_indices]
        X_val_conn = X_connectivity[val_indices]

        X_train_conn_5band = None
        X_val_conn_5band = None
        if X_connectivity_5band is not None:
            X_train_conn_5band = X_connectivity_5band[train_indices]
            X_val_conn_5band = X_connectivity_5band[val_indices]

        # 标准化表格特征（每折重新fit）
        scaler = StandardScaler()
        X_train_tab_scaled = scaler.fit_transform(X_train_tab)
        X_val_tab_scaled = scaler.transform(X_val_tab)

        logger.info(f"Fold {fold_idx}: 训练 {len(train_indices)}, 验证 {len(val_indices)}")
        logger.info(f"  训练集类别分布: {np.bincount(y_train.astype(int))}")
        logger.info(f"  验证集类别分布: {np.bincount(y_val.astype(int))}")

        return {
            'train': {
                'X_tabular': X_train_tab_scaled,
                'X_connectivity': X_train_conn,
                'X_connectivity_5band': X_train_conn_5band,
                'y': y_train,
            },
            'test': {
                'X_tabular': X_val_tab_scaled,
                'X_connectivity': X_val_conn,
                'X_connectivity_5band': X_val_conn_5band,
                'y': y_val,
            },
            'feature_scaler': scaler,
            'matrix_stats': self.matrix_stats,
            'matrix_5band_stats': self.matrix_5band_stats,
            'channel_names': kfold_data['channel_names'],
            'enable_5band_loading': kfold_data['enable_5band_loading']
        }
    
    def save_preprocessing_stats(self, save_path: str):
        """保存预处理统计量"""
        stats = {
            'feature_scaler': self.feature_scaler,
            'matrix_stats': self.matrix_stats,
            'matrix_5band_stats': self.matrix_5band_stats,
            'channel_names': self.channel_names,
            'band_names': self.band_names,
            'enable_5band_loading': self.enable_5band_loading
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(stats, f)
        
        logger.info(f"预处理统计量已保存到: {save_path}")
    
    def load_preprocessing_stats(self, load_path: str):
        """加载预处理统计量"""
        with open(load_path, 'rb') as f:
            stats = pickle.load(f)
        
        self.feature_scaler = stats['feature_scaler']
        self.matrix_stats = stats['matrix_stats']
        self.matrix_5band_stats = stats.get('matrix_5band_stats', None)
        self.channel_names = stats['channel_names']
        self.band_names = stats.get('band_names', ['delta', 'theta', 'alpha', 'beta', 'gamma'])
        self.enable_5band_loading = stats.get('enable_5band_loading', False)
        
        logger.info(f"预处理统计量已从{load_path}加载")

    def build_node_features_from_tabular(self, X_tabular: np.ndarray) -> np.ndarray:
        """
        从280维表格特征中提取每通道的节点特征用于GAT
        
        Args:
            X_tabular: 形状为(N, 280)的表格特征矩阵
            
        Returns:
            X_nodes: 形状为(N, 7, 40)的节点特征矩阵
        """
        # 一些数据导出包含额外的统计列（如连接性统计、标签等），导致总列数>280。
        # 根据 FeatureExt.py 的导出顺序，前280列严格对应“7通道×40特征”的块，且通道顺序为
        # ['Fz','Cz','Pz','P3','P4','CP5','CP6']。因此当列数>280时，优先裁剪前280列使用。
        if X_tabular.shape[1] > 280:
            logger.warning(
                f"检测到表格特征维度为{X_tabular.shape[1]}，超过280。将按导出顺序裁剪前280列用于GAT节点特征。"
            )
            X_tabular = X_tabular[:, :280]
        elif X_tabular.shape[1] < 280:
            raise ValueError(f"期望≥280维特征，实际得到{X_tabular.shape[1]}维")
        
        N = X_tabular.shape[0]
        
        # 特征提取时的通道顺序（来自FeatureExt.py）
        feature_electrodes = ['Fz', 'Cz', 'Pz', 'P3', 'P4', 'CP5', 'CP6']
        
        # 连接矩阵使用的通道顺序（当前类的channel_names）
        connectivity_channels = self.channel_names  # ['CP5', 'P3', 'Pz', 'Cz', 'Fz', 'P4', 'CP6']
        
        # 构建每通道的特征索引（每通道40维）
        def get_channel_feature_indices(ch_idx):
            """获取指定通道在280维向量中的所有特征索引"""
            indices = []
            
            # 1. 时域特征 (3维/通道) - 逐通道排列
            base_time = 0
            indices.extend(range(base_time + 3*ch_idx, base_time + 3*ch_idx + 3))
            
            # 2. 频带功率 (5维/通道) - 按频带循环，每频带7个通道
            base_bp = 21
            for band_idx in range(5):  # Delta, Theta, Alpha, Beta, Gamma
                indices.append(base_bp + band_idx * 7 + ch_idx)
            
            # 3. FFT特征 (3维/通道) - 逐通道排列
            base_fft = 21 + 35
            indices.extend(range(base_fft + 3*ch_idx, base_fft + 3*ch_idx + 3))
            
            # 4. DWT特征 (18维/通道) - 逐通道排列
            base_dwt = 56 + 21
            indices.extend(range(base_dwt + 18*ch_idx, base_dwt + 18*ch_idx + 18))
            
            # 5. WPT特征 (8维/通道) - 逐通道排列
            base_wpt = 77 + 126
            indices.extend(range(base_wpt + 8*ch_idx, base_wpt + 8*ch_idx + 8))
            
            # 6. 熵特征 (2维/通道) - 逐通道排列
            base_ent = 203 + 56
            indices.extend(range(base_ent + 2*ch_idx, base_ent + 2*ch_idx + 2))
            
            # 7. HFD特征 (1维/通道) - 逐通道排列
            base_hfd = 259 + 14
            indices.append(base_hfd + ch_idx)
            
            return indices
        
        # 创建通道名映射（统一大写比较）
        feature_ch_map = {ch.upper(): idx for idx, ch in enumerate(feature_electrodes)}
        
        # 为每个连接矩阵通道构建节点特征
        X_nodes = np.zeros((N, len(connectivity_channels), 40))
        
        for node_idx, conn_ch in enumerate(connectivity_channels):
            conn_ch_upper = conn_ch.upper()
            
            if conn_ch_upper in feature_ch_map:
                feature_ch_idx = feature_ch_map[conn_ch_upper]
                feature_indices = get_channel_feature_indices(feature_ch_idx)
                
                # 验证索引长度
                if len(feature_indices) != 40:
                    logger.warning(f"通道{conn_ch}的特征索引数量异常: {len(feature_indices)}, 期望40")
                    continue
                
                # 提取该通道的40维特征
                X_nodes[:, node_idx, :] = X_tabular[:, feature_indices]
                
            else:
                logger.warning(f"连接矩阵通道{conn_ch}在特征提取通道中未找到，使用零特征")
                # 保持零特征
        
        logger.info(f"成功构建节点特征: {X_nodes.shape}, 通道映射顺序: {connectivity_channels}")
        
        return X_nodes
    
    def build_alternative_node_features(self, X_tabular: np.ndarray, X_connectivity: np.ndarray) -> np.ndarray:
        """
        构建替代的GAT节点特征，减少与表格特征的重叠
        
        策略：
        1. 使用连接性衍生特征而非原始统计特征
        2. 引入图拓扑特征
        3. 使用时序动态特征（如果有原始信号）
        
        Args:
            X_tabular: 表格特征 (N, 280+)
            X_connectivity: 连接矩阵 (N, 3, 7, 7)
            
        Returns:
            X_nodes: 替代节点特征 (N, 7, feature_dim)
        """
        N = X_connectivity.shape[0]
        n_channels = X_connectivity.shape[-1]
        
        # 方案1：基于连接性的节点特征
        node_features_list = []
        
        for ch_idx in range(n_channels):
            ch_features = []
            
            # 1. 节点度特征（每个指标）
            for metric_idx in range(3):  # MI, PCC, PLV
                # 出度：该节点到其他节点的连接强度
                out_degree = np.mean(X_connectivity[:, metric_idx, ch_idx, :], axis=1)  # (N,)
                # 入度：其他节点到该节点的连接强度
                in_degree = np.mean(X_connectivity[:, metric_idx, :, ch_idx], axis=1)   # (N,)
                # 自环强度
                self_loop = X_connectivity[:, metric_idx, ch_idx, ch_idx]  # (N,)
                
                ch_features.extend([out_degree, in_degree, self_loop])
            
            # 2. 节点中心性特征
            # 度中心性（所有指标的平均）
            degree_centrality = np.mean([
                np.sum(X_connectivity[:, m, ch_idx, :], axis=1) + 
                np.sum(X_connectivity[:, m, :, ch_idx], axis=1)
                for m in range(3)
            ], axis=0)  # (N,)
            
            # 3. 局部聚类系数近似
            clustering_coeff = np.mean([
                np.mean(X_connectivity[:, m, ch_idx, :] * X_connectivity[:, m, :, ch_idx], axis=1)
                for m in range(3)
            ], axis=0)  # (N,)
            
            # 4. 跨指标一致性
            metric_consistency = np.std([
                X_connectivity[:, m, ch_idx, ch_idx] for m in range(3)
            ], axis=0)  # (N,)
            
            ch_features.extend([degree_centrality, clustering_coeff, metric_consistency])
            
            # 转换为 (N, feature_dim)
            ch_features_array = np.stack(ch_features, axis=1)  # (N, 12)
            node_features_list.append(ch_features_array)
        
        # 组合所有通道的特征 (N, 7, 12)
        X_nodes_alt = np.stack(node_features_list, axis=1)
        
        logger.info(f"构建替代节点特征: {X_nodes_alt.shape}, 特征维度: 12 (连接性衍生)")
        
        return X_nodes_alt


def test_data_loader():
    """测试数据加载器"""
    features_path = r"d:\Database\OpenBCI_Recordings\ML_Results\Features\full_dataset.csv"
    connectivity_path = r"d:\Database\OpenBCI_Recordings\ML_Results\Visual functional connectivity"
    
    loader = DualPathwayDataLoader(features_path, connectivity_path)
    
    try:
        data = loader.load_dual_pathway_data(train_ratio=0.8, random_state=42)
        print("数据加载测试成功!")
        return data
    except Exception as e:
        print(f"数据加载测试失败: {e}")
        return None


if __name__ == "__main__":
    test_data_loader()
