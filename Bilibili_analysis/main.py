import pandas as pd
import numpy as np
import re
import jieba
import jieba.analyse
import os
import json
from collections import Counter
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

#机器学习库
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans, DBSCAN
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

#深度学习库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

#NLP
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModel
from gensim.models import Word2Vec, FastText
from gensim.models.phrases import Phrases, Phraser

#可视化
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.graph_objects as go
import plotly.express as px

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class BilibiliVideoAnalyzer:


    def __init__(self, video_df: pd.DataFrame = None, up_df: pd.DataFrame = None, social_df: pd.DataFrame = None):

        self.video_df = video_df
        self.up_df = up_df
        self.social_df = social_df


        self.processed_data = {}
        self.features = {}
        self.models = {}
        self.results = {}

        self.hot_words = {}
        self.word_vectors = None


        jieba.initialize()

    def preprocess_video_data(self, df: pd.DataFrame) -> pd.DataFrame:

        video_df = df.copy()

        for col in video_df.columns:
            if video_df[col].isnull().any():
                if video_df[col].dtype == 'object':
                    video_df[col] = video_df[col].fillna('')
                else:
                    video_df[col] = video_df[col].fillna(0)

        numeric_cols = ['播放量', '弹幕量', '评论量', '硬币', '点赞量', '分享量', '收藏量']
        for col in numeric_cols:
            if col in video_df.columns:
                video_df[col] = pd.to_numeric(video_df[col], errors='coerce').fillna(0)

        if '标题' in video_df.columns:
            def clean_title(title):
                if isinstance(title, str):
                    # 移除HTML标签
                    title = re.sub(r'<[^>]+>', '', title)
                    # 移除特殊字符
                    title = re.sub(r'[^\w\u4e00-\u9fff\s【】\[\]()（）！!？?，,。.、;；:：]', '', title)
                    return title.strip()
                return str(title)

            video_df['标题_清洗'] = video_df['标题'].apply(clean_title)

            def extract_tags(title):
                if isinstance(title, str):
                    tags = re.findall(r'【(.*?)】|\[(.*?)\]|《(.*?)》', title)
                    tags = [tag for group in tags for tag in group if tag]
                    return tags
                return []

            video_df['标题标签'] = video_df['标题'].apply(extract_tags)

        if '播放量' in video_df.columns:

            bins = [0, 10000, 100000, 1000000, float('inf')]
            labels = ['低播放量', '中播放量', '高播放量', '爆款']
            video_df['播放量类别'] = pd.cut(video_df['播放量'], bins=bins, labels=labels, right=False)

            video_df['播放量_log'] = np.log1p(video_df['播放量'])

        if all(col in video_df.columns for col in ['播放量', '弹幕量', '评论量', '点赞量', '分享量', '收藏量']):

            weights = {'弹幕量': 0.2, '评论量': 0.15, '点赞量': 0.25, '分享量': 0.15, '收藏量': 0.25}
            video_df['互动指数'] = 0
            for col, weight in weights.items():
                if video_df[col].max() > 0:
                    normalized = video_df[col] / video_df[col].max()
                    video_df['互动指数'] += normalized * weight * 100


            video_df['弹幕率'] = video_df['弹幕量'] / (video_df['播放量'] + 1) * 100
            video_df['点赞率'] = video_df['点赞量'] / (video_df['播放量'] + 1) * 100
            video_df['收藏率'] = video_df['收藏量'] / (video_df['播放量'] + 1) * 100


        if '作者' in video_df.columns and self.up_df is not None:

            author_fans = {}
            for idx, row in self.up_df.iterrows():
                if 'name' in row and 'fans' in row:
                    author_fans[str(row['name'])] = row['fans']

            video_df['作者粉丝数'] = video_df['作者'].map(author_fans).fillna(0)

        print(f"视频数据预处理完成，形状: {video_df.shape}")
        return video_df

    def build_hot_word_library(self, top_n: int = 500):

        if self.video_df is None or '标题_清洗' not in self.video_df.columns:
            print("没有可用的标题数据")
            return

        all_titles = ' '.join(self.video_df['标题_清洗'].astype(str).tolist())


        try:

            keywords = jieba.analyse.extract_tags(all_titles, topK=top_n*2, withWeight=True)
            self.hot_words['tfidf_keywords'] = dict(keywords)


            textrank_keywords = jieba.analyse.textrank(all_titles, topK=top_n, withWeight=True)
            self.hot_words['textrank_keywords'] = dict(textrank_keywords)

            print(f"TF-IDF关键词数量: {len(self.hot_words['tfidf_keywords'])}")
            print(f"TextRank关键词数量: {len(self.hot_words['textrank_keywords'])}")

        except Exception as e:
            print(f"使用jieba提取关键词失败: {e}")

            words = re.findall(r'[\u4e00-\u9fff]{2,}', all_titles)
            word_counts = Counter(words)
            self.hot_words['simple_freq'] = dict(word_counts.most_common(top_n))


        if '分区' in self.video_df.columns:
            partition_keywords = {}
            for partition in self.video_df['分区'].unique():
                partition_titles = ' '.join(
                    self.video_df[self.video_df['分区'] == partition]['标题_清洗'].astype(str).tolist()
                )
                try:
                    keywords = jieba.analyse.extract_tags(partition_titles, topK=50, withWeight=True)
                    partition_keywords[partition] = dict(keywords)
                except:
                    words = re.findall(r'[\u4e00-\u9fff]{2,}', partition_titles)
                    word_counts = Counter(words)
                    partition_keywords[partition] = dict(word_counts.most_common(50))

            self.hot_words['partition_keywords'] = partition_keywords


        if '播放量类别' in self.video_df.columns:
            level_keywords = {}
            for level in self.video_df['播放量类别'].unique():
                level_titles = ' '.join(
                    self.video_df[self.video_df['播放量类别'] == level]['标题_清洗'].astype(str).tolist()
                )
                try:
                    keywords = jieba.analyse.extract_tags(level_titles, topK=50, withWeight=True)
                    level_keywords[str(level)] = dict(keywords)
                except:
                    words = re.findall(r'[\u4e00-\u9fff]{2,}', level_titles)
                    word_counts = Counter(words)
                    level_keywords[str(level)] = dict(word_counts.most_common(50))

            self.hot_words['level_keywords'] = level_keywords


        self._save_hot_words()

        return self.hot_words

    def _save_hot_words(self):

        hot_words_path = "./analysis_results/hot_words.json"
        os.makedirs(os.path.dirname(hot_words_path), exist_ok=True)


        serializable_hot_words = {}
        for key, value in self.hot_words.items():
            if isinstance(value, dict):
                serializable_hot_words[key] = {
                    k: (float(v) if isinstance(v, (np.float32, np.float64)) else v)
                    for k, v in value.items()
                }

        with open(hot_words_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_hot_words, f, indent=2, ensure_ascii=False)

        print(f"热门词库已保存到: {hot_words_path}")

    def extract_text_features(self, df: pd.DataFrame):

        if '标题_清洗' not in df.columns:
            print("没有可用的标题数据")
            return None


        tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.7
        )

        tfidf_features = tfidf_vectorizer.fit_transform(df['标题_清洗'])
        self.features['tfidf_vectorizer'] = tfidf_vectorizer
        self.features['tfidf_features'] = tfidf_features


        count_vectorizer = CountVectorizer(
            max_features=500,
            ngram_range=(1, 2),
            min_df=3
        )

        count_features = count_vectorizer.fit_transform(df['标题_清洗'])
        self.features['count_vectorizer'] = count_vectorizer
        self.features['count_features'] = count_features


        df['标题长度'] = df['标题_清洗'].apply(len)
        df['标题词数'] = df['标题_清洗'].apply(lambda x: len(jieba.lcut(x)))


        if self.hot_words and 'tfidf_keywords' in self.hot_words:
            top_words = list(self.hot_words['tfidf_keywords'].keys())[:100]
            for word in top_words[:20]:  # 只取前20个热门词
                df[f'包含_{word}'] = df['标题_清洗'].apply(lambda x: 1 if word in x else 0)


        print(f"文本特征提取完成，TF-IDF特征形状: {tfidf_features.shape}")

        return df

    def extract_numerical_features(self, df: pd.DataFrame):

        if '分区' in df.columns:
            le = LabelEncoder()
            df['分区编码'] = le.fit_transform(df['分区'])
            self.features['partition_encoder'] = le


        author_features = []
        if '作者粉丝数' in df.columns:
            author_features.append('作者粉丝数')


        time_features = []


        interaction_features = []
        if '弹幕率' in df.columns:
            interaction_features.append('弹幕率')
        if '点赞率' in df.columns:
            interaction_features.append('点赞率')
        if '收藏率' in df.columns:
            interaction_features.append('收藏率')
        if '互动指数' in df.columns:
            interaction_features.append('互动指数')


        text_stat_features = []
        if '标题长度' in df.columns:
            text_stat_features.append('标题长度')
        if '标题词数' in df.columns:
            text_stat_features.append('标题词数')


        numerical_features = author_features + time_features + interaction_features + text_stat_features

        if numerical_features:
            self.features['numerical_features'] = numerical_features
            print(f"数值特征: {numerical_features}")

        return df

    def prepare_classification_data(self):

        if self.video_df is None or '播放量类别' not in self.video_df.columns:
            print("没有可用的播放量类别数据")
            return None

        df = self.video_df.copy()

        df = self.extract_text_features(df)
        df = self.extract_numerical_features(df)


        print("检查类别分布...")
        class_counts = df['播放量类别'].value_counts()
        print(f"原始类别分布:\n{class_counts}")

        min_samples_per_class = 5  # 设置最小样本数
        for cls, count in class_counts.items():
            if count < min_samples_per_class:
                print(f"类别 '{cls}' 只有 {count} 个样本，进行合并处理")


        if '播放量' in df.columns:

            quantiles = df['播放量'].quantile([0.25, 0.5, 0.75, 0.95]).values

            def recategorize_play_count(play_count):
                if play_count < quantiles[0]:
                    return '低播放量'
                elif play_count < quantiles[1]:
                    return '中低播放量'
                elif play_count < quantiles[2]:
                    return '中高播放量'
                elif play_count < quantiles[3]:
                    return '高播放量'
                else:
                    return '爆款'

            df['播放量类别_新'] = df['播放量'].apply(recategorize_play_count)

            new_class_counts = df['播放量类别_新'].value_counts()
            print(f"新类别分布:\n{new_class_counts}")


            y = df['播放量类别_新'].values
        else:
            y = df['播放量类别'].values

        X_features = []


        if 'tfidf_features' in self.features:
            X_features.append(self.features['tfidf_features'])

        if 'numerical_features' in self.features:
            numerical_data = df[self.features['numerical_features']].values
            if 'tfidf_features' in self.features:
                from scipy.sparse import hstack
                if isinstance(self.features['tfidf_features'], np.ndarray):
                    X = np.hstack([self.features['tfidf_features'].toarray(), numerical_data])
                else:
                    X = hstack([self.features['tfidf_features'], numerical_data])
            else:
                X = numerical_data
        else:
            if 'tfidf_features' in self.features:
                X = self.features['tfidf_features'].toarray()
            else:
                X = np.zeros((len(df), 1))

        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        self.features['target_encoder'] = le

        unique_classes, class_counts = np.unique(y_encoded, return_counts=True)
        print(f"编码后类别分布:")
        for cls, count in zip(unique_classes, class_counts):
            print(f"  类别 {cls}: {count} 个样本")

        if np.min(class_counts) < 2:
            print("警告：仍有类别样本数少于2，使用非分层抽样")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=None
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )



        return X_train, X_test, y_train, y_test, df

    def prepare_regression_data(self):

        if self.video_df is None or '播放量_log' not in self.video_df.columns:
            print("没有可用的播放量数据")
            return None

        df = self.video_df.copy()

        df = self.extract_text_features(df)
        df = self.extract_numerical_features(df)

        X_features = []

        if 'tfidf_features' in self.features:
            X_features.append(self.features['tfidf_features'])

        if 'numerical_features' in self.features:
            numerical_data = df[self.features['numerical_features']].values
            if 'tfidf_features' in self.features:
                from scipy.sparse import hstack
                if isinstance(self.features['tfidf_features'], np.ndarray):
                    X = np.hstack([self.features['tfidf_features'].toarray(), numerical_data])
                else:
                    X = hstack([self.features['tfidf_features'], numerical_data])
            else:
                X = numerical_data
        else:
            if 'tfidf_features' in self.features:
                X = self.features['tfidf_features'].toarray()
            else:
                X = np.zeros((len(df), 1))

        y = df['播放量_log'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"回归数据准备完成")
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        return X_train, X_test, y_train, y_test, df

    def train_classification_models(self, X_train, X_test, y_train, y_test):
        models = {}
        results = {}

        print("\n训练随机森林分类器...")
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

        rf_model.fit(X_train, y_train)
        models['random_forest'] = rf_model

        y_pred = rf_model.predict(X_test)
        results['random_forest'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted')
        }

        print("\n训练XGBoost分类器...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        xgb_model.fit(X_train, y_train)
        models['xgboost'] = xgb_model

        y_pred = xgb_model.predict(X_test)
        results['xgboost'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted')
        }

        print("\n训练神经网络分类器...")
        if isinstance(X_train, np.ndarray):
            X_train_nn = X_train
            X_test_nn = X_test
        else:
            X_train_nn = X_train.toarray()
            X_test_nn = X_test.toarray()

        input_dim = X_train_nn.shape[1]
        output_dim = len(np.unique(y_train))

        nn_model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=64,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42
        )

        nn_model.fit(X_train_nn, y_train)
        models['neural_network'] = nn_model

        y_pred = nn_model.predict(X_test_nn)
        results['neural_network'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted')
        }

        print("\n训练集成分类器...")
        from sklearn.ensemble import VotingClassifier

        voting_clf = VotingClassifier(
            estimators=[
                ('rf', rf_model),
                ('xgb', xgb_model),
                ('nn', nn_model)
            ],
            voting='soft'
        )

        voting_clf.fit(X_train_nn, y_train)
        models['ensemble'] = voting_clf

        y_pred = voting_clf.predict(X_test_nn)
        results['ensemble'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted')
        }

        self.models['classification'] = models
        self.results['classification'] = results

        self._print_classification_results(results)

        return models, results

    def _print_classification_results(self, results):
        print("\n" + "="*60)
        print("分类模型性能比较")
        print("="*60)

        for model_name, metrics in results.items():
            print(f"\n{model_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")

    def train_regression_models(self, X_train, X_test, y_train, y_test):
        models = {}
        results = {}

        if not isinstance(X_train, np.ndarray):
            X_train = X_train.toarray()
            X_test = X_test.toarray()

        print("\n训练随机森林回归器...")
        rf_regressor = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

        rf_regressor.fit(X_train, y_train)
        models['random_forest_reg'] = rf_regressor

        y_pred = rf_regressor.predict(X_test)
        results['random_forest_reg'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mae': np.mean(np.abs(y_test - y_pred))
        }

        print("\n训练XGBoost回归器...")
        xgb_regressor = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        xgb_regressor.fit(X_train, y_train)
        models['xgboost_reg'] = xgb_regressor

        y_pred = xgb_regressor.predict(X_test)
        results['xgboost_reg'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mae': np.mean(np.abs(y_test - y_pred))
        }

        print("\n训练神经网络回归器...")
        nn_regressor = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=64,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42
        )

        nn_regressor.fit(X_train, y_train)
        models['neural_network_reg'] = nn_regressor

        y_pred = nn_regressor.predict(X_test)
        results['neural_network_reg'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mae': np.mean(np.abs(y_test - y_pred))
        }

        self.models['regression'] = models
        self.results['regression'] = results

        self._print_regression_results(results)

        return models, results

    def _print_regression_results(self, results):
        print("\n" + "="*60)
        print("回归模型性能比较")
        print("="*60)

        for model_name, metrics in results.items():
            print(f"\n{model_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")

    def analyze_feature_importance(self, model_name='random_forest'):

        if 'classification' not in self.models or model_name not in self.models['classification']:
            print(f"模型 {model_name} 不存在")
            return

        model = self.models['classification'][model_name]

        if hasattr(model, 'feature_importances_'):

            importances = model.feature_importances_

            feature_names = []

            if 'tfidf_vectorizer' in self.features:
                tfidf_features = self.features['tfidf_vectorizer'].get_feature_names_out()
                feature_names.extend(tfidf_features)

            if 'numerical_features' in self.features:
                feature_names.extend(self.features['numerical_features'])

            if len(importances) > len(feature_names):
                importances = importances[:len(feature_names)]
            elif len(importances) < len(feature_names):
                feature_names = feature_names[:len(importances)]

            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            })

            importance_df = importance_df.sort_values('importance', ascending=False)

            self._plot_feature_importance(importance_df.head(20), model_name)

            return importance_df

        return None

    def _plot_feature_importance(self, importance_df, model_name):

        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(importance_df)), importance_df['importance'].values)
        plt.yticks(range(len(importance_df)), importance_df['feature'].values)
        plt.xlabel('特征重要性')
        plt.title(f'{model_name} - 特征重要性 Top 20')
        plt.gca().invert_yaxis()

        for i, (bar, importance) in enumerate(zip(bars, importance_df['importance'].values)):
            plt.text(importance + 0.001, i, f'{importance:.4f}', va='center')

        plt.tight_layout()
        plt.savefig(f'./analysis_results/feature_importance_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()

    def predict_video_popularity(self, title: str, partition: str = None):

        if 'classification' not in self.models or 'ensemble' not in self.models['classification']:
            print("请先训练模型")
            return

        input_data = self._prepare_prediction_input(title, partition)

        if input_data is None:
            return

        model = self.models['classification']['ensemble']

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        if 'target_encoder' in self.features:
            label = self.features['target_encoder'].inverse_transform([prediction])[0]
        else:
            label = f"类别_{prediction}"

        result = {
            '标题': title,
            '分区': partition,
            '预测类别': label,
            '类别概率': {
                self.features['target_encoder'].inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
        }

        suggestions = self._generate_title_suggestions(title, partition, label, probabilities)
        result['优化建议'] = suggestions


        for category, prob in result['类别概率'].items():
            print(f"  {category}: {prob:.2%}")

        print("\n优化建议:")
        for i, suggestion in enumerate(suggestions, 1):
            print(f"{i}. {suggestion}")

        return result

    def _prepare_prediction_input(self, title: str, partition: str = None):

        title_clean = re.sub(r'<[^>]+>', '', title)
        title_clean = re.sub(r'[^\w\u4e00-\u9fff\s【】\[\]()（）！!？?，,。.、;；:：]', '', title_clean).strip()

        temp_df = pd.DataFrame({
            '标题_清洗': [title_clean],
            '分区': [partition if partition else '未知']
        })

        if 'tfidf_vectorizer' in self.features:
            tfidf_features = self.features['tfidf_vectorizer'].transform(temp_df['标题_清洗'])
        else:
            print("TF-IDF向量器未找到")
            return None

        numerical_features = []

        if 'partition_encoder' in self.features:
            try:
                partition_encoded = self.features['partition_encoder'].transform([partition])[0]
                temp_df['分区编码'] = partition_encoded
            except:
                temp_df['分区编码'] = -1
        else:
            temp_df['分区编码'] = 0

        temp_df['标题长度'] = len(title_clean)
        temp_df['标题词数'] = len(jieba.lcut(title_clean))

        numerical_cols = []
        if '标题长度' in temp_df.columns:
            numerical_cols.append('标题长度')
        if '标题词数' in temp_df.columns:
            numerical_cols.append('标题词数')
        if '分区编码' in temp_df.columns:
            numerical_cols.append('分区编码')

        if numerical_cols:
            numerical_data = temp_df[numerical_cols].values
        else:
            numerical_data = np.zeros((1, 1))

        from scipy.sparse import hstack
        if isinstance(tfidf_features, np.ndarray):
            X = np.hstack([tfidf_features.toarray(), numerical_data])
        else:
            X = hstack([tfidf_features, numerical_data])

        expected_dim = self.models['classification']['ensemble'].n_features_in_
        if X.shape[1] < expected_dim:

            padding = np.zeros((1, expected_dim - X.shape[1]))
            X = np.hstack([X.toarray() if hasattr(X, 'toarray') else X, padding])
        elif X.shape[1] > expected_dim:
            #截断
            X = X[:, :expected_dim]

        return X

    def _generate_title_suggestions(self, title: str, partition: str, predicted_label: str, probabilities: np.ndarray):

        suggestions = []


    def train_deep_learning_model(self, X_train, X_test, y_train, y_test, input_dim, num_classes):

        torch.manual_seed(42)
        np.random.seed(42)


        if hasattr(X_train, 'toarray'):
            X_train = X_train.toarray()
            X_test = X_test.toarray()

        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)

        #创建数据集和数据加载器
        batch_size = 64

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        class BilibiliDeepNet(nn.Module):
            def __init__(self, input_dim, num_classes):
                super(BilibiliDeepNet, self).__init__()

                self.model = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),

                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),

                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.2),

                    nn.Linear(64, 32),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.2),

                    nn.Linear(32, num_classes)
                )

            def forward(self, x):
                return self.model(x)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {device}")

        model = BilibiliDeepNet(input_dim, num_classes).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
        )

        num_epochs = 100
        patience = 10
        best_loss = float('inf')
        patience_counter = 0

        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []


        for epoch in range(num_epochs):
            model.train()
            epoch_train_loss = 0.0
            correct_train = 0
            total_train = 0

            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                epoch_train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_train += batch_y.size(0)
                correct_train += (predicted == batch_y).sum().item()

            train_accuracy = correct_train / total_train
            train_losses.append(epoch_train_loss / len(train_loader))
            train_accuracies.append(train_accuracy)

            model.eval()
            epoch_val_loss = 0.0
            correct_val = 0
            total_val = 0

            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)

                    epoch_val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total_val += batch_y.size(0)
                    correct_val += (predicted == batch_y).sum().item()

            val_accuracy = correct_val / total_val
            val_losses.append(epoch_val_loss / len(test_loader))
            val_accuracies.append(val_accuracy)

            scheduler.step(epoch_val_loss)

            if epoch_val_loss < best_loss:
                best_loss = epoch_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), './models/best_deep_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"早停触发，第 {epoch + 1} 轮")
                    break

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], "
                      f"训练损失: {train_losses[-1]:.4f}, 训练准确率: {train_accuracy:.4f}, "
                      f"验证损失: {val_losses[-1]:.4f}, 验证准确率: {val_accuracy:.4f}")

        model.load_state_dict(torch.load('./models/best_deep_model.pth'))

        model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())

        from sklearn.metrics import accuracy_score
        test_accuracy = accuracy_score(all_labels, all_predictions)

        print(f"\n深度学习模型测试准确率: {test_accuracy:.4f}")

        self.models['deep_learning'] = model

        history = {
            'loss': train_losses,
            'val_loss': val_losses,
            'accuracy': train_accuracies,
            'val_accuracy': val_accuracies
        }

        self._plot_training_history(history)

        return model, history

    def _plot_training_history(self, history):
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(history['loss'], label='训练损失')
        ax1.plot(history['val_loss'], label='验证损失')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.set_title('训练损失曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(history['accuracy'], label='训练准确率')
        ax2.plot(history['val_accuracy'], label='验证准确率')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('准确率')
        ax2.set_title('训练准确率曲线')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('./analysis_results/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def create_word_embeddings(self):

        if self.video_df is None or '标题_清洗' not in self.video_df.columns:
            print("没有可用的标题数据")
            return

        corpus = []
        for title in self.video_df['标题_清洗']:
            if isinstance(title, str):
                words = jieba.lcut(title)
                corpus.append(words)

        print("\n训练Word2Vec模型...")
        word2vec_model = Word2Vec(
            sentences=corpus,
            vector_size=100,
            window=5,
            min_count=5,
            workers=4,
            epochs=10
        )

        self.models['word2vec'] = word2vec_model

        word2vec_model.save("./analysis_results/word2vec.model")

        print(f"Word2Vec模型训练完成，词汇表大小: {len(word2vec_model.wv)}")

        if len(word2vec_model.wv) > 0:
            try:
                sample_words = ['鬼畜', '教程', '美食', '游戏']
                for word in sample_words:
                    if word in word2vec_model.wv:
                        similar_words = word2vec_model.wv.most_similar(word, topn=5)
                        print(f"\n与'{word}'相似的词:")
                        for similar_word, similarity in similar_words:
                            print(f"  {similar_word}: {similarity:.3f}")
            except:
                pass

        return word2vec_model

    def visualize_hot_words(self):
        """可视化热门词库"""
        import matplotlib.pyplot as plt
        from wordcloud import WordCloud

        if not self.hot_words:
            print("热门词库未构建")
            return

        font_paths = [
            "C:/Windows/Fonts/simhei.ttf",  #黑体
            "C:/Windows/Fonts/simkai.ttf",  #楷体
            "C:/Windows/Fonts/simsun.ttc",  #宋体
            "C:/Windows/Fonts/msyh.ttc",  #微软雅黑
        ]
        font_path = None
        for path in font_paths:
            if os.path.exists(path):
                font_path = path
                print(f"使用字体: {font_path}")
                break

        if font_path is None:
            for font_file in os.listdir('.'):
                if font_file.lower().endswith(('.ttf', '.ttc', '.otf')):
                    font_path = font_file
                    print(f"使用当前目录字体: {font_path}")
                    break

        if 'tfidf_keywords' in self.hot_words:
            wordcloud = WordCloud(
                font_path=font_path,  # 关键：指定中文字体路径
                width=800,
                height=400,
                background_color='white',
                max_words=100,
                colormap='viridis',
                contour_width=1,
                contour_color='steelblue'
            ).generate_from_frequencies(self.hot_words['tfidf_keywords'])

            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.title('B站视频标题热门词云（总体）', fontsize=16)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig('./analysis_results/hot_words_wordcloud.png', dpi=300, bbox_inches='tight')
            plt.show()

        if 'partition_keywords' in self.hot_words:
            partitions = list(self.hot_words['partition_keywords'].keys())[:5]

            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()

            for idx, partition in enumerate(partitions):
                if idx >= len(axes):
                    break

                words = list(self.hot_words['partition_keywords'][partition].keys())[:10]
                values = list(self.hot_words['partition_keywords'][partition].values())[:10]

                axes[idx].barh(range(len(words)), values)
                axes[idx].set_yticks(range(len(words)))
                axes[idx].set_yticklabels(words)
                axes[idx].invert_yaxis()
                axes[idx].set_title(f'{partition}分区热门词')

            plt.suptitle('各分区热门词Top10', fontsize=16)
            plt.tight_layout()
            plt.savefig('./analysis_results/partition_hot_words.png', dpi=300, bbox_inches='tight')
            plt.show()

        if 'level_keywords' in self.hot_words:
            self._visualize_level_keywords_comparison()

    def _visualize_level_keywords_comparison(self):
        import matplotlib.pyplot as plt
        import numpy as np

        level_data = self.hot_words['level_keywords']
        levels = list(level_data.keys())

        top_keywords_by_level = {}
        for level in levels:
            keywords = list(level_data[level].keys())[:5]
            top_keywords_by_level[level] = keywords

        all_keywords = set()
        for keywords in top_keywords_by_level.values():
            all_keywords.update(keywords)
        all_keywords = list(all_keywords)

        heatmap_data = []
        for level in levels:
            row = []
            for keyword in all_keywords:
                if keyword in level_data[level]:
                    value = level_data[level][keyword]
                    row.append(value)
                else:
                    row.append(0)
            heatmap_data.append(row)

        heatmap_data = np.array(heatmap_data)

        plt.figure(figsize=(12, 8))
        plt.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        plt.colorbar(label='关键词权重')
        plt.xticks(range(len(all_keywords)), all_keywords, rotation=45, ha='right')
        plt.yticks(range(len(levels)), levels)
        plt.xlabel('关键词')
        plt.ylabel('播放量级别')
        plt.title('不同播放量级别的关键词权重热力图')
        plt.tight_layout()
        plt.savefig('./analysis_results/level_keywords_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_model_comparison(self):
        if 'classification' not in self.results:
            return

        import matplotlib.pyplot as plt
        import numpy as np

        results = self.results['classification']
        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']

        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))

        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

        colors = ['b', 'g', 'r', 'y', 'c']
        for idx, (model_name, model_results) in enumerate(results.items()):
            values = [model_results[metric] for metric in metrics]
            values.append(values[0])
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[idx % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.capitalize() for m in metrics])
        ax.set_ylim(0, 1)
        ax.set_title('分类模型性能雷达图对比', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        plt.tight_layout()
        plt.savefig('./analysis_results/model_performance_radar.png', dpi=300, bbox_inches='tight')
        plt.show()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            values = [results[model][metric] for model in models]
            bars = ax.bar(models, values, color=plt.cm.Set3(np.arange(len(models))))
            ax.set_title(f'{metric.capitalize()} 对比', fontsize=12)
            ax.set_ylabel(metric.capitalize())
            ax.set_ylim(0, 1)
            ax.tick_params(axis='x', rotation=45)

            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9)

        plt.suptitle('分类模型性能详细对比', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('./analysis_results/model_performance_bars.png', dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_prediction_distribution(self):
        if self.video_df is None or '播放量类别' not in self.video_df.columns:
            print("没有播放量类别数据，跳过预测分布可视化")
            return

        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns

        play_category_col = '播放量类别_新' if '播放量类别_新' in self.video_df.columns else '播放量类别'

        #真实类别分布
        true_dist = self.video_df[play_category_col].value_counts()
        #预测类别分布
        if 'classification' in self.models and 'ensemble' in self.models['classification']:
            classification_data = self.prepare_classification_data()
            if classification_data:
                X_train, X_test, y_train, y_test, df = classification_data

                model = self.models['classification']['ensemble']
                y_pred = model.predict(X_test)

                le = self.features['target_encoder']
                y_pred_labels = le.inverse_transform(y_pred)

                pred_dist = pd.Series(y_pred_labels).value_counts()

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

                colors = plt.cm.Paired(range(len(true_dist)))
                wedges1, texts1, autotexts1 = ax1.pie(true_dist.values, labels=true_dist.index,
                                                      autopct='%1.1f%%', startangle=90, colors=colors)
                ax1.set_title('真实播放量类别分布', fontsize=14)

                wedges2, texts2, autotexts2 = ax2.pie(pred_dist.values, labels=pred_dist.index,
                                                      autopct='%1.1f%%', startangle=90, colors=colors)
                ax2.set_title('模型预测类别分布', fontsize=14)

                plt.suptitle('真实vs预测类别分布对比', fontsize=16, fontweight='bold')
                plt.tight_layout()
                plt.savefig('./analysis_results/prediction_distribution.png', dpi=300, bbox_inches='tight')
                plt.show()

                if set(true_dist.index) == set(pred_dist.index):
                    from sklearn.metrics import confusion_matrix
                    import pandas as pd

                    y_true_labels = le.inverse_transform(y_test)

                    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_)
                    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)

                    plt.figure(figsize=(10, 8))
                    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': '样本数量'})
                    plt.title('混淆矩阵热力图', fontsize=14, fontweight='bold')
                    plt.xlabel('预测标签')
                    plt.ylabel('真实标签')
                    plt.tight_layout()
                    plt.savefig('./analysis_results/confusion_matrix_heatmap.png', dpi=300, bbox_inches='tight')
                    plt.show()

    def run_full_analysis(self):


        if self.video_df is not None:
            print("\n1. 预处理视频数据...")
            self.video_df = self.preprocess_video_data(self.video_df)
            self.processed_data['video'] = self.video_df

        print("\n2. 构建热门词库...")
        self.build_hot_word_library()

        print("\n2.1 可视化热门词库...")
        self.visualize_hot_words()

        print("\n3. 准备分类数据...")
        classification_data = self.prepare_classification_data()

        if classification_data:
            X_train_cls, X_test_cls, y_train_cls, y_test_cls, df_cls = classification_data

            print("\n4. 训练分类模型...")
            self.train_classification_models(X_train_cls, X_test_cls, y_train_cls, y_test_cls)

            print("\n4.1 可视化模型性能对比...")
            self.visualize_model_comparison()

            print("\n5. 分析特征重要性...")
            self.analyze_feature_importance()

        print("\n6. 准备回归数据...")
        regression_data = self.prepare_regression_data()

        if regression_data:
            X_train_reg, X_test_reg, y_train_reg, y_test_reg, df_reg = regression_data

            print("\n7. 训练回归模型...")
            self.train_regression_models(X_train_reg, X_test_reg, y_train_reg, y_test_reg)

        print("\n8. 创建词向量模型...")
        self.create_word_embeddings()

        if 'classification' in self.models:
            print("\n9. 可视化预测结果分布...")
            self.visualize_prediction_distribution()



# 主程序
if __name__ == "__main__":

    from data_loader import DataLoader

    loader = DataLoader("./")
    datasets = loader.load_all_datasets()

    analyzer = BilibiliVideoAnalyzer(
        video_df=datasets.get('video_data'),
        up_df=datasets.get('up_data'),
        social_df=datasets.get('social_media_data')
    )

    analyzer.run_full_analysis()

    import pickle
    import os

    os.makedirs("./models", exist_ok=True)

    with open("./models/bilibili_analyzer.pkl", "wb") as f:
        pickle.dump(analyzer, f)

    print("模型已保存到 ./models/bilibili_analyzer.pkl")