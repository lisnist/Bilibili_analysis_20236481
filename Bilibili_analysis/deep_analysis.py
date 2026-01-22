import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import re
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import Counter
import time

#机器学习库
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder, RobustScaler
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.manifold import TSNE

#回归模型
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb

#分类模型
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

#评估指标
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score, roc_curve, auc
)

#NLP
import jieba
import jieba.analyse

warnings.filterwarnings('ignore')

#中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class BilibiliMLAnalyzer:
    """
    B站视频分析器
    """

    def __init__(self, data_analyzer=None):
        """
        初始化
        """
        self.data_analyzer = data_analyzer
        self.processed_data = {}
        self.models = {}
        self.results = {}
        self.features = {}
        self.ml_dir = "./analysis_results/machine_learning"
        self.model_dir = "./analysis_results/models"
        self.viz_dir = "./analysis_results/MLvisualizations"

        #创建输出目录
        os.makedirs(self.ml_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)

        #初始化分词器
        try:
            jieba.initialize()
            print("分词器初始化成功")
        except Exception as e:
            print(f"分词器初始化失败: {e}")

    def load_data_from_analyzer(self):
        """从数据分析器加载数据"""
        if self.data_analyzer is None:
            print("无数据分析器实例")
            return False

        if not self.data_analyzer.processed_data:
            print("数据分析器未处理数据，请先运行完整分析流程")
            return False

        self.processed_data = self.data_analyzer.processed_data
        print(f"成功加载 {len(self.processed_data)} 个处理后的数据集")
        return True

    def prepare_features_for_ml(self):
        """
        为机器学习准备特征
        """

        if 'video_data' not in self.processed_data:
            print("缺少视频数据，无法进行特征工程")
            return False

        video_df = self.processed_data['video_data'].copy()
        print(f"原始视频数据形状: {video_df.shape}")
        print(f"原始列: {list(video_df.columns)}")

        #目标变量定义
        self._define_target_variables(video_df)
        #数值特征工程
        numerical_features = self._engineer_numerical_features(video_df)
        #文本特征工程（标题）
        text_features = self._engineer_text_features(video_df)
        #分类特征工程（分区）
        categorical_features = self._engineer_categorical_features(video_df)
        #交互特征
        interaction_features = self._engineer_interaction_features(video_df)
        #质量特征
        quality_features = self._engineer_quality_features(video_df)
        #组合所有特征
        success = self._combine_and_clean_features(
            video_df,
            numerical_features,
            text_features,
            categorical_features,
            interaction_features,
            quality_features
        )

        if success:
            print(f"特征工程完成，总特征数: {self.features['X'].shape[1]}")
            print(f"样本数: {self.features['X'].shape[0]}")

            #检查特征相关性
            self._check_feature_correlations()

            return True
        else:
            return False

    def _define_target_variables(self, df):
        """定义目标变量"""

        #回归目标：播放量（取对数）
        if '播放量' in df.columns:
            df['play_log'] = np.log1p(df['播放量'])

            play_quantiles = df['播放量'].quantile([0.25, 0.75])

            conditions = [
                df['播放量'] <= play_quantiles[0.25],
                (df['播放量'] > play_quantiles[0.25]) & (df['播放量'] <= play_quantiles[0.75]),
                df['播放量'] > play_quantiles[0.75]
            ]
            choices = ['低播放', '中播放', '高播放']
            df['play_category'] = np.select(conditions, choices, default='中播放')

            df['is_popular'] = (df['播放量'] > df['播放量'].quantile(0.75)).astype(int)

            print(f"目标变量定义完成:")
            print(f"  - 播放量对数: play_log (范围: {df['play_log'].min():.2f} - {df['play_log'].max():.2f})")
            print(f"  - 播放类别分布: {dict(df['play_category'].value_counts())}")
            print(f"  - 是否热门分布: {dict(df['is_popular'].value_counts())}")

        #保存
        self.features['y_regression'] = df['play_log'] if 'play_log' in df.columns else None
        self.features['y_classification'] = df['play_category'] if 'play_category' in df.columns else None
        self.features['y_binary'] = df['is_popular'] if 'is_popular' in df.columns else None

    def _engineer_numerical_features(self, df):
        """数值特征工程"""

        numerical_features = pd.DataFrame()

        #基本数值特征（对数变换）
        numeric_cols = ['弹幕量', '评论量', '点赞量', '收藏量', '分享量', '硬币']

        for col in numeric_cols:
            if col in df.columns:
                #原始值
                numerical_features[f'raw_{col}'] = df[col].clip(lower=0)
                #对数变换
                if df[col].min() >= 0:
                    numerical_features[f'log_{col}'] = np.log1p(df[col].clip(lower=0))

        #比率特征
        if '播放量' in df.columns:
            for col in numeric_cols:
                if col in df.columns:
                    #创建比率特征（每万播放的互动量）
                    numerical_features[f'{col}_per_10k_play'] = df[col] / (df['播放量'] / 10000 + 1)

        #归一化的互动指数（不包含播放量）
        interaction_cols = ['弹幕量', '评论量', '点赞量', '收藏量', '分享量']
        available_cols = [col for col in interaction_cols if col in df.columns]

        if len(available_cols) >= 2:
            #使用RobustScaler处理异常值
            from sklearn.preprocessing import RobustScaler

            interaction_data = df[available_cols].fillna(0)

            #clip方法
            for col in available_cols:
                upper_limit = df[col].quantile(0.95)
                interaction_data[col] = interaction_data[col].clip(upper=upper_limit)

            #标准化
            scaler = RobustScaler()
            scaled_interaction = scaler.fit_transform(interaction_data)

            #创建综合互动指数
            weights = {
                '弹幕量': 0.25, '评论量': 0.2, '点赞量': 0.2,
                '收藏量': 0.2, '分享量': 0.15
            }

            interaction_index = np.zeros(len(df))
            for i, col in enumerate(available_cols):
                weight = weights.get(col, 0.2)
                interaction_index += scaled_interaction[:, i] * weight

            numerical_features['interaction_index'] = interaction_index

        #统计特征
        if '作者' in df.columns and len(df['作者'].unique()) > 5:
            author_stats = df.groupby('作者')['弹幕量'].agg(['mean', 'median', 'std']).fillna(0)
            author_stats.columns = [f'author_{col}_danmaku' for col in author_stats.columns]

            #合并到主表
            for col in author_stats.columns:
                numerical_features[col] = df['作者'].map(author_stats[col]).fillna(0)

        print(f"创建了 {numerical_features.shape[1]} 个数值特征")
        return numerical_features

    def _engineer_text_features(self, df):
        """文本特征工程"""

        text_features = pd.DataFrame()

        if '标题_清洗' in df.columns:
            titles = df['标题_清洗'].fillna('').astype(str)

            #基础文本特征
            text_features['title_length'] = titles.str.len()
            text_features['title_word_count'] = titles.str.split().str.len()

            #字符类型特征
            text_features['chinese_char_count'] = titles.str.count('[\u4e00-\u9fff]')
            text_features['english_char_count'] = titles.str.count('[a-zA-Z]')
            text_features['digit_count'] = titles.str.count('\d')
            text_features['special_char_count'] = titles.str.count('[【】\[\]()（）！!？?，,。.、;；:：]')

            #结构特征
            text_features['has_brackets'] = titles.str.contains(r'【|】|\[|\]').astype(int)
            text_features['has_exclamation'] = titles.str.contains(r'!|！').astype(int)
            text_features['has_question'] = titles.str.contains(r'\?|？').astype(int)

            #情感倾向特征
            #随便写的
            positive_words = ['好', '棒', '强', '神', '牛', '精彩', '好看', '有趣', '欢乐', '感动']
            negative_words = ['烂', '差', '槽', '坑', '无聊', '失望', '难受', '垃圾', '无语']

            text_features['positive_score'] = titles.apply(
                lambda x: sum(x.count(word) for word in positive_words)
            )
            text_features['negative_score'] = titles.apply(
                lambda x: sum(x.count(word) for word in negative_words)
            )
            text_features['sentiment_ratio'] = (
                (text_features['positive_score'] + 1) /
                (text_features['negative_score'] + text_features['positive_score'] + 2)
            )

            #标题标签特征
            if '标题标签' in df.columns:
                text_features['tag_count'] = df['标题标签'].apply(
                    lambda x: len(x) if isinstance(x, list) else 0
                )
                text_features['has_tags'] = (text_features['tag_count'] > 0).astype(int)

        print(f"创建了 {text_features.shape[1]} 个文本特征")
        return text_features

    def _engineer_categorical_features(self, df):
        """分类特征工程"""

        categorical_features = pd.DataFrame()

        #分区特征
        if '分区' in df.columns:
            #编码
            partition_counts = df['分区'].value_counts()
            categorical_features['partition_freq'] = df['分区'].map(partition_counts).fillna(0)

            #分区流行度（基于历史数据）
            if '弹幕量' in df.columns:
                #使用分区中位数，减少异常值影响
                partition_median = df.groupby('分区')['弹幕量'].median()
                categorical_features['partition_median_danmaku'] = df['分区'].map(partition_median).fillna(0)

        #保存分区信息用于后续one-hot编码
        if '分区' in df.columns:
            self.features['partition_col'] = df['分区'].fillna('未知')

        print(f"创建了 {categorical_features.shape[1]} 个分类特征")
        return categorical_features

    def _engineer_interaction_features(self, df):
        """交互特征工程"""

        interaction_features = pd.DataFrame()

        #互动指标之间的比率（代替相乘）
        if '弹幕量' in df.columns and '点赞量' in df.columns:
            interaction_features['danmaku_like_ratio'] = (
                np.log1p(df['点赞量'] + 1) /
                (np.log1p(df['弹幕量'] + 1) + 1)
            )

        if '评论量' in df.columns and '收藏量' in df.columns:
            interaction_features['comment_collect_ratio'] = (
                np.log1p(df['收藏量'] + 1) /
                (np.log1p(df['评论量'] + 1) + 1)
            )

        if '弹幕量' in df.columns and '分享量' in df.columns:
            interaction_features['danmaku_share_ratio'] = (
                np.log1p(df['分享量'] + 1) /
                (np.log1p(df['弹幕量'] + 1) + 1)
            )

        #综合互动质量评分
        if all(col in df.columns for col in ['弹幕量', '评论量', '点赞量']):
            #z-score标准化
            from scipy.stats import zscore

            interaction_data = df[['弹幕量', '评论量', '点赞量']].fillna(0)
            #clip
            for col in ['弹幕量', '评论量', '点赞量']:
                upper_limit = interaction_data[col].quantile(0.95)
                interaction_data[col] = interaction_data[col].clip(upper=upper_limit)

            try:
                z_scores = interaction_data.apply(zscore, nan_policy='omit')
                z_scores = z_scores.fillna(0)

                #加权
                weights = [0.4, 0.3, 0.3]
                interaction_features['interaction_quality'] = (
                    z_scores['弹幕量'] * weights[0] +
                    z_scores['评论量'] * weights[1] +
                    z_scores['点赞量'] * weights[2]
                )
            except:
                pass

        print(f"创建了 {interaction_features.shape[1]} 个交互特征")
        return interaction_features

    def _engineer_quality_features(self, df):
        """质量特征工程"""

        quality_features = pd.DataFrame()

        #基于已有的特征创建质量指标
        if '弹幕密度' in df.columns:
            quality_features['danmaku_density'] = df['弹幕密度'].fillna(0)

        if '点赞率' in df.columns:
            quality_features['like_rate'] = df['点赞率'].fillna(0)

        if '收藏率' in df.columns:
            quality_features['collect_rate'] = df['收藏率'].fillna(0)

        if '分享率' in df.columns:
            quality_features['share_rate'] = df['分享率'].fillna(0)

        #综合质量评分
        quality_cols = ['like_rate', 'collect_rate', 'share_rate']
        available_cols = [col for col in quality_cols if col in quality_features.columns]

        if len(available_cols) >= 2:
            #使用百分位数排名
            for col in available_cols:
                quality_features[f'{col}_percentile'] = quality_features[col].rank(pct=True)

            #综合质量分
            quality_features['quality_score'] = quality_features[
                [f'{col}_percentile' for col in available_cols]
            ].mean(axis=1)

        print(f"创建了 {quality_features.shape[1]} 个质量特征")
        return quality_features

    def _combine_and_clean_features(self, df, *feature_dfs):
        """组合所有特征并进行清洗"""
        print("组合所有特征")

        try:
            #组合所有特征
            all_features = pd.concat(feature_dfs, axis=1)
            print(f"初步组合特征数: {all_features.shape[1]}")

            #添加one-hot编码的分区特征
            if 'partition_col' in self.features:
                partition_ohe = pd.get_dummies(
                    self.features['partition_col'],
                    prefix='partition',
                    drop_first=True  # 避免多重共线性
                )
                all_features = pd.concat([all_features, partition_ohe], axis=1)
                print(f"添加分区one-hot编码后特征数: {all_features.shape[1]}")

            #处理缺失值
            all_features = all_features.fillna(0)

            #处理无穷值和极大值
            all_features = all_features.replace([np.inf, -np.inf], 0)

            #移除方差过低的特征
            from sklearn.feature_selection import VarianceThreshold
            selector = VarianceThreshold(threshold=0.01)  # 移除方差<1%的特征
            try:
                all_features_array = selector.fit_transform(all_features)
                selected_columns = all_features.columns[selector.get_support()]
                all_features = pd.DataFrame(all_features_array, columns=selected_columns)
                print(f"移除低方差特征后特征数: {all_features.shape[1]}")
            except:
                print("方差阈值选择失败，跳过此步骤")

            #移除高度相关的特征
            all_features = self._remove_highly_correlated_features(all_features)
            print(f"移除高相关特征后特征数: {all_features.shape[1]}")

            #检查是否还有特征
            if all_features.shape[1] == 0:
                print("警告：所有特征都被移除了，使用原始特征")
                all_features = pd.concat(feature_dfs, axis=1).fillna(0).replace([np.inf, -np.inf], 0)

            #特征缩放（使用RobustScaler处理异常值）
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
            all_features_scaled = scaler.fit_transform(all_features)

            #保存特征
            self.features['X'] = pd.DataFrame(all_features_scaled, columns=all_features.columns)
            self.features['feature_names'] = all_features.columns.tolist()
            self.features['scaler'] = scaler

            #保存原始数据索引
            self.features['original_index'] = df.index

            print(f"特征组合完成，总特征数: {all_features.shape[1]}")
            print(f"特征示例: {all_features.columns.tolist()[:10]}")

            return True

        except Exception as e:
            print(f"特征组合失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _remove_highly_correlated_features(self, df, threshold=0.9):
        """移除高度相关的特征"""

        try:
            #计算相关性矩阵
            corr_matrix = df.corr().abs()

            #选择上三角矩阵
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

            #相关性高于阈值的特征
            to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

            if to_drop:
                print(f"移除 {len(to_drop)} 个高度相关特征: {to_drop[:5]}{'...' if len(to_drop) > 5 else ''}")
                df = df.drop(columns=to_drop)

            return df
        except:
            print("相关性计算失败，跳过此步骤")
            return df

    def _check_feature_correlations(self):
        """检查特征与目标的相关性"""

        if 'X' not in self.features or 'y_regression' not in self.features:
            return

        X = self.features['X']
        y = self.features['y_regression']

        if y is None:
            return

        #计算每个特征与目标的相关性
        correlations = []
        for i, col in enumerate(X.columns):
            try:
                corr = np.corrcoef(X[col], y)[0, 1]
                if not np.isnan(corr):
                    correlations.append((col, abs(corr)))
            except:
                continue

        #排序
        correlations.sort(key=lambda x: x[1], reverse=True)

        print(f"特征与播放量相关性Top-10:")
        for i, (feat, corr) in enumerate(correlations[:10], 1):
            print(f"  {i}. {feat}: {corr:.3f}")

        #保存相关性结果
        self.results['feature_target_correlations'] = dict(correlations[:20])

    def train_regression_models_with_cv(self):
        """
        训练回归模型
        """
        print("训练回归模型")

        if 'X' not in self.features or 'y_regression' not in self.features:
            print("回归数据未准备")
            return

        X = self.features['X']
        y = self.features['y_regression']

        if y is None:
            print("回归目标变量不存在")
            return

        print(f"数据形状: X={X.shape}, y={len(y)}")
        print(f"播放量对数范围: [{y.min():.2f}, {y.max():.2f}]")

        #划分训练集和测试集
        try:
            #分层划分
            y_bins = pd.qcut(y, q=5, labels=False, duplicates='drop')
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42,
                stratify=y_bins if len(set(y_bins)) > 1 else None
            )
        except:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
        print(f"训练集目标范围: [{y_train.min():.2f}, {y_train.max():.2f}]")

        #回归模型定义
        models = {
            '线性回归': LinearRegression(),
            '岭回归': Ridge(alpha=1.0, random_state=42),
            'Lasso回归': Lasso(alpha=0.1, random_state=42, max_iter=5000),
            '随机森林': RandomForestRegressor(
                n_estimators=100, random_state=42,
                max_depth=10, min_samples_split=10,
                min_samples_leaf=5, n_jobs=-1
            ),
            '梯度提升': GradientBoostingRegressor(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                min_samples_split=10, min_samples_leaf=5
            ),
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, verbosity=0
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, verbosity=-1
            )
        }

        #训练和评估模型
        results = {}
        feature_importances = {}

        for name, model in models.items():
            print(f"\n训练 {name}...")

            try:
                #交叉验证
                cv_splits = min(5, len(y_train))
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=cv_splits,
                    scoring='r2',
                    n_jobs=-1
                )

                print(f"  交叉验证R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

                #训练最终模型
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                print(f"  训练时间: {training_time:.2f}秒")

                #预测
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)

                #评估指标
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                test_mae = mean_absolute_error(y_test, y_pred_test)

                #检查过拟合
                overfit_score = train_r2 - test_r2
                overfit_status = "轻微过拟合" if overfit_score > 0.1 else "正常"

                #保存结果
                results[name] = {
                    'model': model,
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std(),
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'overfit_score': overfit_score,
                    'overfit_status': overfit_status,
                    'training_time': training_time,
                    'y_pred_test': y_pred_test,
                    'y_test': y_test.values
                }

                print(f"  训练集R²: {train_r2:.4f}")
                print(f"  测试集R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
                print(f"  过拟合情况: {overfit_status} (差值: {overfit_score:.4f})")

                #保存特征重要性
                if hasattr(model, 'feature_importances_'):
                    importance = pd.Series(
                        model.feature_importances_,
                        index=X.columns
                    ).sort_values(ascending=False)

                    feature_importances[name] = importance

                    print(f"  最重要特征Top-3:")
                    for i, (feat, imp) in enumerate(importance.head(3).items(), 1):
                        print(f"    {i}. {feat}: {imp:.4f}")

            except Exception as e:
                print(f"  训练 {name} 失败: {e}")
                continue

        #保存结果
        self.results['regression'] = results
        self.results['regression_feature_importances'] = feature_importances
        # 基于交叉验证分数和过拟合情况选择
        #选择最佳模型
        if results:
            def model_score(result):
                cv_score = result['cv_r2_mean']
                overfit_penalty = result['overfit_score'] * 0.5
                return cv_score - overfit_penalty

            best_model_name = max(results.items(), key=lambda x: model_score(x[1]))[0]
            best_result = results[best_model_name]

            print(f"\n最佳回归模型: {best_model_name}")
            print(f"  综合得分: {model_score(best_result):.4f}")
            print(f"  交叉验证R²: {best_result['cv_r2_mean']:.4f}")
            print(f"  测试集R²: {best_result['test_r2']:.4f}")
            print(f"  过拟合情况: {best_result['overfit_status']}")

            #保存最佳模型
            self.models['best_regression'] = best_result['model']

            #可视化回归结果
            self._visualize_regression_results(results, X.columns)

        return results

    def train_classification_models_with_cv(self):
        """
        训练分类模型
        """

        if 'X' not in self.features or 'y_classification' not in self.features:
            print("分类数据未准备")
            return

        X = self.features['X']
        y = self.features['y_classification']

        if y is None:
            print("分类目标变量不存在")
            return

        #编码分类标签
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        print(f"类别分布: {dict(zip(le.classes_, np.bincount(y_encoded)))}")

        #使用分层划分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42,
            stratify=y_encoded
        )

        print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")

        #定义分类模型
        models = {
            '逻辑回归': LogisticRegression(
                random_state=42, max_iter=1000,
                C=0.1, class_weight='balanced'
            ),
            '随机森林': RandomForestClassifier(
                n_estimators=100, random_state=42,
                max_depth=10, min_samples_split=10,
                min_samples_leaf=5, class_weight='balanced',
                n_jobs=-1
            ),
            '梯度提升': GradientBoostingClassifier(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                min_samples_split=10, min_samples_leaf=5
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, verbosity=0,
                eval_metric='mlogloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100, random_state=42,
                max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, verbosity=-1,
                class_weight='balanced'
            )
        }

        #训练和评估模型
        results = {}
        feature_importances = {}

        for name, model in models.items():
            print(f"\n训练 {name}...")

            try:
                #交叉验证
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=5, scoring='f1_weighted',
                    n_jobs=-1
                )

                print(f"  交叉验证F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

                #训练模型
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                print(f"  训练时间: {training_time:.2f}秒")

                #预测
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

                #评估指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

                #计算类别特定的指标
                class_report = classification_report(y_test, y_pred,
                                                     target_names=le.classes_,
                                                     output_dict=True,
                                                     zero_division=0)

                #多分类AUC
                if y_pred_proba is not None and len(le.classes_) > 1:
                    try:
                        auc_score = roc_auc_score(y_test, y_pred_proba,
                                                 multi_class='ovr', average='weighted')
                    except:
                        auc_score = None
                else:
                    auc_score = None

                #保存结果
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'auc': auc_score,
                    'cv_f1_mean': cv_scores.mean(),
                    'cv_f1_std': cv_scores.std(),
                    'training_time': training_time,
                    'y_pred': y_pred,
                    'y_test': y_test,
                    'y_pred_proba': y_pred_proba,
                    'class_report': class_report
                }

                print(f"  测试集准确率: {accuracy:.4f}, F1分数: {f1:.4f}")
                if auc_score is not None:
                    print(f"  AUC: {auc_score:.4f}")

                #保存特征重要性
                if hasattr(model, 'feature_importances_'):
                    importance = pd.Series(
                        model.feature_importances_,
                        index=X.columns
                    ).sort_values(ascending=False)

                    feature_importances[name] = importance

                    print(f"  最重要特征Top-3:")
                    for i, (feat, imp) in enumerate(importance.head(3).items(), 1):
                        print(f"    {i}. {feat}: {imp:.4f}")

            except Exception as e:
                print(f"  训练 {name} 失败: {e}")
                continue

        #保存结果
        self.results['classification'] = results
        self.results['classification_feature_importances'] = feature_importances
        self.models['label_encoder'] = le

        #选择最佳模型
        if results:
            #基于交叉验证F1分数选择
            best_model_name = max(results.items(), key=lambda x: x[1]['cv_f1_mean'])[0]
            best_result = results[best_model_name]

            print(f"\n最佳分类模型: {best_model_name}")
            print(f"  交叉验证F1: {best_result['cv_f1_mean']:.4f}")
            print(f"  测试集F1: {best_result['f1']:.4f}")
            print(f"  准确率: {best_result['accuracy']:.4f}")

            #保存最佳模型
            self.models['best_classification'] = best_result['model']

            #可视化分类结果
            self._visualize_classification_results(results, le)

        return results

    def perform_text_analysis(self):
        """
        文本分析
        """

        if 'video_data' not in self.processed_data:
            print("视频数据不存在")
            return

        video_df = self.processed_data['video_data']

        if '标题_清洗' not in video_df.columns:
            print("清洗后的标题列不存在")
            return

        #准备文本数据
        titles = video_df['标题_清洗'].fillna('').astype(str)

        print("TF-IDF分析...")
        self._perform_tfidf_analysis(titles)

        print("词频分析...")
        self._perform_word_frequency_analysis(titles)

        print("标题结构与播放量关系...")
        self._analyze_title_structure_vs_play(titles, video_df)

    def _perform_tfidf_analysis(self, titles):
        """TF-IDF分析"""
        try:
            # 使用简单的词频统计代替TF-IDF
            all_words = []
            for title in titles:
                words = jieba.lcut(title)
                all_words.extend([w for w in words if len(w) > 1])

            #统计词频
            word_counts = Counter(all_words)

            #过滤停用词
            #此处并不全面
            stop_words = set([
                '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都',
                '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会',
                '着', '没有', '看', '好', '自己', '这', '那', '这个', '那个'
            ])

            filtered_counts = {word: count for word, count in word_counts.items()
                              if word not in stop_words and count >= 10}

            #排序
            top_words = sorted(filtered_counts.items(), key=lambda x: x[1], reverse=True)[:30]

            #保存结果
            self.results['word_frequency'] = dict(top_words)

            print(f"  高频词Top-10:")
            for i, (word, count) in enumerate(top_words[:10], 1):
                print(f"    {i}. {word}: {count}次")

            #可视化
            self._visualize_word_frequency(top_words)

        except Exception as e:
            print(f"  TF-IDF分析失败: {e}")

    def _perform_word_frequency_analysis(self, titles):
        """词频分析"""
        try:
            #分词并统计词频
            all_words = []
            for title in titles:
                words = jieba.lcut(title)
                all_words.extend([w for w in words if len(w) > 1])

            #统计词频
            word_counts = Counter(all_words)

            #获取停用词
            stop_words = set([
                '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都',
                '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会',
                '着', '没有', '看', '好', '自己', '这', '那', '这个', '那个'
            ])

            #过滤停用词
            filtered_counts = {word: count for word, count in word_counts.items()
                              if word not in stop_words and count >= 10}

            #排序
            top_words = sorted(filtered_counts.items(), key=lambda x: x[1], reverse=True)[:30]

            print(f"  高频词Top-10:")
            for i, (word, count) in enumerate(top_words[:10], 1):
                print(f"    {i}. {word}: {count}次")

        except Exception as e:
            print(f"  词频分析失败: {e}")

    def _analyze_title_structure_vs_play(self, titles, video_df):
        try:
            if '播放量' not in video_df.columns:
                return

            results = {}

            #分析不同标题长度与播放量的关系
            title_lengths = titles.str.len()
            #使用等宽分箱
            try:
                length_bins = pd.cut(title_lengths, bins=5, labels=['很短', '较短', '中等', '较长', '很长'])
            except:
                #简单的分段
                quartiles = title_lengths.quantile([0.2, 0.4, 0.6, 0.8])
                bins = [0] + quartiles.tolist() + [title_lengths.max()]
                length_bins = pd.cut(title_lengths, bins=bins, labels=['很短', '较短', '中等', '较长', '很长'])

            length_stats = video_df.groupby(length_bins)['播放量'].agg(['mean', 'count', 'median'])
            results['length_vs_play'] = length_stats.to_dict()

            print(f"  标题长度与播放量关系:")
            for length_type in ['很短', '较短', '中等', '较长', '很长']:
                if length_type in length_stats.index:
                    stats = length_stats.loc[length_type]
                    print(f"    {length_type}: 平均播放量={stats['mean']:.0f}, 样本数={stats['count']}")

            #分析是否包含特殊符号
            for symbol, pattern in [('【】', r'【.*】'), ('[]', r'\[.*\]'), ('！', r'！'), ('？', r'？')]:
                has_symbol = titles.str.contains(pattern)
                if has_symbol.any():
                    symbol_stats = video_df.groupby(has_symbol)['播放量'].mean()

                    if len(symbol_stats) == 2:
                        results[f'has_{symbol}'] = {
                            'with': float(symbol_stats[True]),
                            'without': float(symbol_stats[False]),
                            'ratio': float(symbol_stats[True] / symbol_stats[False])
                        }

                        print(f"  包含{symbol}: 平均播放量={symbol_stats[True]:.0f}")
                        print(f"  不包含{symbol}: 平均播放量={symbol_stats[False]:.0f}")
                        print(f"  比率: {symbol_stats[True]/symbol_stats[False]:.2f}")

            #保存结果
            self.results['title_structure_analysis'] = results

            #可视化
            self._visualize_title_structure_analysis(results)

        except Exception as e:
            print(f"  标题结构分析失败: {e}")

    def perform_advanced_analysis(self):

        print("综合特征重要性分析...")
        self._analyze_comprehensive_feature_importance()

        print("洞察提取...")
        self._extract_business_insights()

    def _analyze_comprehensive_feature_importance(self):
        """综合特征重要性分析"""
        try:
            feature_importance_dict = {}

            #收集所有模型的特征重要性
            if 'regression_feature_importances' in self.results:
                for model_name, importance in self.results['regression_feature_importances'].items():
                    for feat, imp in importance.items():
                        if feat not in feature_importance_dict:
                            feature_importance_dict[feat] = []
                        feature_importance_dict[feat].append(imp)

            if 'classification_feature_importances' in self.results:
                for model_name, importance in self.results['classification_feature_importances'].items():
                    for feat, imp in importance.items():
                        if feat not in feature_importance_dict:
                            feature_importance_dict[feat] = []
                        feature_importance_dict[feat].append(imp)

            #计算平均重要性
            avg_importance = {}
            for feat, imps in feature_importance_dict.items():
                if imps:  # 确保列表不为空
                    avg_importance[feat] = np.mean(imps)

            #排序
            sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)

            print(f"  综合特征重要性Top-10:")
            for i, (feat, imp) in enumerate(sorted_features[:10], 1):
                print(f"    {i}. {feat}: {imp:.4f}")

            #保存结果
            self.results['comprehensive_feature_importance'] = dict(sorted_features)

        except Exception as e:
            print(f"  综合特征重要性分析失败: {e}")

    def _extract_business_insights(self):
        """提取业务洞察"""

        insights = []

        #从回归分析中
        if 'regression' in self.results:
            reg_results = self.results['regression']
            if reg_results:
                best_reg = max(reg_results.items(), key=lambda x: x[1]['test_r2'])
                best_name, best_result = best_reg

        #从分类分析中
        if 'classification' in self.results:
            cls_results = self.results['classification']
            if cls_results:
                best_cls = max(cls_results.items(), key=lambda x: x[1]['f1'])
                best_name, best_result = best_cls


        #从特征重要性中
        if 'comprehensive_feature_importance' in self.results:
            top_features = list(self.results['comprehensive_feature_importance'].keys())[:5]
            insights.append(f"最重要的预测特征包括：{', '.join(top_features)}")

        #从文本分析中
        if 'title_structure_analysis' in self.results:
            structure_results = self.results['title_structure_analysis']
            if 'length_vs_play' in structure_results:
                #找到最佳标题长度
                length_stats = structure_results['length_vs_play']['mean']
                if length_stats:
                    best_length = max(length_stats.items(), key=lambda x: x[1])
                    insights.append(f"最佳标题长度类型：{best_length[0]}（平均播放量：{best_length[1]:.0f}）")

        #保存洞察
        self.results['business_insights'] = insights

        print(f"  提取到 {len(insights)} 条业务洞察:")
        for i, insight in enumerate(insights, 1):
            print(f"    {i}. {insight}")


    def _visualize_regression_results(self, results, feature_names):
        """可视化"""
        try:
            model_names = list(results.keys())
            test_r2_scores = [results[name]['test_r2'] for name in model_names]

            plt.figure(figsize=(12, 8))

            bars = plt.barh(model_names, test_r2_scores, color='steelblue', alpha=0.8)
            plt.title('回归模型测试集R²分数', fontsize=16, fontweight='bold')
            plt.xlabel('R²分数', fontsize=12)
            plt.xlim(0, 1)

            for bar in bars:
                width = bar.get_width()
                plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{width:.3f}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/regression_model_comparison.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            print("回归结果可视化完成")

        except Exception as e:
            print(f"回归结果可视化失败: {e}")

    def _visualize_classification_results(self, results, label_encoder):
        """可视化分类结果"""
        try:
            model_names = list(results.keys())
            f1_scores = [results[name]['f1'] for name in model_names]

            plt.figure(figsize=(12, 8))

            bars = plt.barh(model_names, f1_scores, color='lightgreen', alpha=0.8)
            plt.title('分类模型测试集F1分数', fontsize=16, fontweight='bold')
            plt.xlabel('F1分数', fontsize=12)
            plt.xlim(0, 1)

            for bar in bars:
                width = bar.get_width()
                plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{width:.3f}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/classification_model_comparison.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

            print("分类结果可视化完成")

        except Exception as e:
            print(f"分类结果可视化失败: {e}")

    def _visualize_word_frequency(self, top_words):
        """可视化词频"""
        try:
            plt.figure(figsize=(12, 8))

            words = [w[0] for w in top_words[:15]]
            counts = [w[1] for w in top_words[:15]]

            bars = plt.barh(words[::-1], counts[::-1], color='lightcoral', alpha=0.8)
            plt.title('标题高频词Top-15', fontsize=16, fontweight='bold')
            plt.xlabel('出现次数', fontsize=12)

            for bar in bars:
                width = bar.get_width()
                plt.text(width + 1, bar.get_y() + bar.get_height() / 2,
                        f'{int(width)}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/word_frequency.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"词频可视化失败: {e}")

    def _visualize_title_structure_analysis(self, results):
        """可视化标题结构分析"""
        try:
            if 'length_vs_play' not in results:
                return

            length_stats = results['length_vs_play']

            plt.figure(figsize=(10, 6))

            length_types = ['很短', '较短', '中等', '较长', '很长']
            play_means = [length_stats['mean'].get(t, 0) for t in length_types]

            bars = plt.bar(length_types, play_means, color='steelblue', alpha=0.7)
            plt.xlabel('标题长度类型', fontsize=12)
            plt.ylabel('平均播放量', fontsize=12)
            plt.title('标题长度与播放量关系', fontsize=14, fontweight='bold')

            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{height:.0f}', ha='center', va='bottom', fontsize=10)

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/title_structure_analysis.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"标题结构分析可视化失败: {e}")

    def generate_final_report(self):
        """生成最终分析报告"""
        print("\n" + "=" * 60)
        print("生成最终分析报告")
        print("=" * 60)

        report_path = f'{self.ml_dir}/final_analysis_report.txt'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("深度分析报告\n")

            if 'regression' in self.results:
                results = self.results['regression']
                if results:
                    # 找到最佳模型
                    best_model = max(results.items(),
                                    key=lambda x: x[1]['test_r2'] - x[1]['overfit_score'] * 0.5)
                    best_name, best_result = best_model

                    f.write(f"  最佳回归模型: {best_name}\n")
                    f.write(f"  测试集R²: {best_result['test_r2']:.4f}\n")
                    f.write(f"  交叉验证R²: {best_result['cv_r2_mean']:.4f}\n")
                    f.write(f"  测试集RMSE: {best_result['test_rmse']:.4f}\n")
                    f.write(f"  过拟合情况: {best_result['overfit_status']}\n\n")

                    f.write("  所有模型表现:\n")
                    for name, result in results.items():
                        f.write(f"    • {name}: 测试集R²={result['test_r2']:.4f}, 过拟合分数={result['overfit_score']:.4f}\n")
                    f.write("\n")

            f.write("分类分析结果：\n")
            f.write("-" * 40 + "\n")
            if 'classification' in self.results:
                results = self.results['classification']
                if results:
                    best_model = max(results.items(), key=lambda x: x[1]['f1'])
                    best_name, best_result = best_model

                    f.write(f"  最佳分类模型: {best_name}\n")
                    f.write(f"  测试集F1分数: {best_result['f1']:.4f}\n")
                    f.write(f"  测试集准确率: {best_result['accuracy']:.4f}\n")
                    f.write(f"  交叉验证F1: {best_result['cv_f1_mean']:.4f}\n\n")

            f.write("关键特征分析\n")
            f.write("-" * 40 + "\n")
            if 'comprehensive_feature_importance' in self.results:
                top_features = list(self.results['comprehensive_feature_importance'].items())[:10]
                f.write("  最重要的10个特征:\n")
                for i, (feat, imp) in enumerate(top_features, 1):
                    f.write(f"    {i}. {feat}: {imp:.4f}\n")
                f.write("\n")

            f.write("文本分析发现\n")
            f.write("-" * 40 + "\n")
            if 'word_frequency' in self.results:
                top_words = list(self.results['word_frequency'].items())[:10]
                f.write("  标题高频词Top-10:\n")
                for i, (word, count) in enumerate(top_words, 1):
                    f.write(f"    {i}. {word}: {count}次\n")
                f.write("\n")

            f.write("洞察与建议\n")
            f.write("-" * 40 + "\n")
            if 'business_insights' in self.results:
                f.write("  主要洞察:\n")
                for insight in self.results['business_insights']:
                    f.write(f"    • {insight}\n")
                f.write("\n")

            if 'optimization_recommendations' in self.results:
                recs = self.results['optimization_recommendations']
                f.write("  优化建议:\n")
                for category, recommendations in recs.items():
                    if recommendations:
                        f.write(f"    {category}:\n")
                        for rec in recommendations:
                            f.write(f"      - {rec}\n")
                f.write("\n")

        print(f"报告已保存: {report_path}")

    def run_analysis(self):

        try:
            start_time = time.time()

            if not self.load_data_from_analyzer():
                return False

            if not self.prepare_features_for_ml():
                return False

            print("回归分析")
            regression_results = self.train_regression_models_with_cv()

            if not regression_results:
                print("回归分析失败，跳过后续步骤")
                return False

            print("分类分析")
            classification_results = self.train_classification_models_with_cv()

            print("文本分析")
            self.perform_text_analysis()

            print("高级分析")
            self.perform_advanced_analysis()

            self.generate_final_report()

            end_time = time.time()
            total_time = end_time - start_time

            return True

        except Exception as e:
            print(f"\n分析流程出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():

    required_files = ['data_loader.py', 'data_analysis.py']
    for file in required_files:
        if not os.path.exists(file):
            return

    try:
        from data_loader import DataLoader
        from data_analysis import DataAnalyzer

        loader = DataLoader("./")
        datasets = loader.load_all_datasets()

        if not datasets or len(datasets) == 0:
            print("数据加载失败")
            return

        print(f"成功加载 {len(datasets)} 个数据集")

        analyzer = DataAnalyzer(loader)
        analyzer.load_datasets_from_loader()
        analyzer.run_full_analysis()

        #机器学习分析
        print("\n深度学习分析")
        ml_analyzer = BilibiliMLAnalyzer(analyzer)
        success = ml_analyzer.run_analysis()

    except Exception as e:
        print(f"\nerror: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()