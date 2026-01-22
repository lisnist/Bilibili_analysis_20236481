# app.py
import sys
import os
import pickle
import json
import numpy as np
import pandas as pd
import re
import jieba
from typing import Dict, List, Tuple, Any
import warnings

warnings.filterwarnings('ignore')


class BilibiliVideoPredictor:


    def __init__(self, model_dir: str = "./models", data_dir: str = "./"):

        self.model_dir = model_dir
        self.data_dir = data_dir

        self.models = {}
        self.vectorizers = {}
        self.hot_words = {}
        self.partition_info = {}

        self._load_models()
        self._load_hot_words()
        self._load_partition_data()

        jieba.initialize()

    def _load_models(self):
        try:

            if os.path.exists(os.path.join(self.model_dir, 'bilibili_analyzer.pkl')):
                with open(os.path.join(self.model_dir, 'bilibili_analyzer.pkl'), 'rb') as f:
                    self.models['classifier'] = pickle.load(f)

            if os.path.exists(os.path.join(self.model_dir, 'feature_engineer.pkl')):
                with open(os.path.join(self.model_dir, 'feature_engineer.pkl'), 'rb') as f:
                    self.models['feature_engineer'] = pickle.load(f)

        except Exception as e:
            print(f"模型加载失败: {e}")

    def _load_hot_words(self):
        hot_words_path = "./analysis_results/hot_words.json"
        if os.path.exists(hot_words_path):
            with open(hot_words_path, 'r', encoding='utf-8') as f:
                self.hot_words = json.load(f)

    def _load_partition_data(self):
        results_path = "./analysis_results/analysis_results.json"
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)

            if 'video_data_analysis' in results:
                video_results = results['video_data_analysis']
                if 'partition_analysis' in video_results:
                    self.partition_info = video_results['partition_analysis']

    def clean_title(self, title: str) -> str:
        if not isinstance(title, str):
            return ""

        title = re.sub(r'<[^>]+>', '', title)
        title = re.sub(r'[^\w\u4e00-\u9fff\s【】\[\]()（）！!？?，,。.、;；:：]', '', title)
        return title.strip()

    def extract_title_features(self, title: str) -> Dict[str, Any]:
        features = {}

        features['title_length'] = len(title)
        features['title_word_count'] = len(jieba.lcut(title))

        features['has_brackets'] = 1 if '【' in title or '】' in title else 0
        features['has_square_brackets'] = 1 if '[' in title or ']' in title else 0

        emotional_words = ['爆笑', '泪目', '震撼', '超燃', '神作', '必看', '教程', '干货', '揭秘']
        features['emotional_score'] = sum(1 for word in emotional_words if word in title)

        question_words = ['？', '?', '为什么', '如何', '怎样', '怎么']
        features['has_question'] = 1 if any(word in title for word in question_words) else 0

        return features

    def predict_hot_probability(self, title: str, partition: str = None) -> Dict[str, Any]:

        result = {
            'title': title,
            'partition': partition,
            'hot_probability': 0.0,
            'predicted_category': '未知',
            'category_probabilities': {},
            'title_features': {},
            'optimization_suggestions': [],
            'recommended_keywords': []
        }

        try:

            cleaned_title = self.clean_title(title)

            title_features = self.extract_title_features(cleaned_title)
            result['title_features'] = title_features

            partition_analysis = {}
            if partition and partition in self.partition_info:
                partition_analysis = self.partition_info[partition]
                result['partition_analysis'] = {
                    'video_count': partition_analysis.get('视频数', 0),
                    'avg_plays': partition_analysis.get('平均播放量', 0),
                    'avg_interaction': partition_analysis.get('平均互动指数', 0)
                }

            title_score = self._evaluate_title_with_hot_words(cleaned_title, partition)
            result['title_score'] = title_score

            hot_prob = self._calculate_hot_probability(title_features, title_score, partition_analysis)
            result['hot_probability'] = hot_prob

            category = self._determine_category(hot_prob)
            result['predicted_category'] = category

            result['category_probabilities'] = self._generate_category_probabilities(hot_prob)

            suggestions, keywords = self._generate_optimization_suggestions(
                cleaned_title, title_features, partition, hot_prob
            )
            result['optimization_suggestions'] = suggestions
            result['recommended_keywords'] = keywords

            return result

        except Exception as e:
            print(f"预测过程中出错: {e}")
            return result

    def _evaluate_title_with_hot_words(self, title: str, partition: str = None) -> float:
        score = 0.0

        if not self.hot_words:
            return score

        if 'tfidf_keywords' in self.hot_words:
            for keyword, weight in self.hot_words['tfidf_keywords'].items():
                if keyword in title:
                    score += float(weight) * 10

        if partition and 'partition_keywords' in self.hot_words:
            if partition in self.hot_words['partition_keywords']:
                partition_keywords = self.hot_words['partition_keywords'][partition]
                for keyword, weight in partition_keywords.items():
                    if keyword in title:
                        score += float(weight) * 15

        if 'level_keywords' in self.hot_words:
            for level in ['高播放量', '爆款']:
                if level in self.hot_words['level_keywords']:
                    level_keywords = self.hot_words['level_keywords'][level]
                    for keyword, weight in level_keywords.items():
                        if keyword in title:
                            score += float(weight) * 20

        score = min(100, score / 10)

        return score

    def _calculate_hot_probability(self, title_features: Dict, title_score: float,
                                   partition_analysis: Dict) -> float:

        base_prob = 0.3

        title_len = title_features.get('title_length', 0)
        if 15 <= title_len <= 30:
            base_prob += 0.2
        elif title_len > 40:
            base_prob -= 0.1

        emotional_score = title_features.get('emotional_score', 0)
        base_prob += min(0.2, emotional_score * 0.05)

        if title_features.get('has_question', 0):
            base_prob += 0.05

        if title_features.get('has_brackets', 0):
            base_prob += 0.05

        base_prob += (title_score / 100) * 0.3

        if partition_analysis:
            avg_plays = partition_analysis.get('avg_plays', 0)
            if avg_plays > 100000:
                base_prob += 0.1
            elif avg_plays < 10000:
                base_prob -= 0.05

        return max(0.0, min(1.0, base_prob))

    def _determine_category(self, hot_prob: float) -> str:
        if hot_prob >= 0.7:
            return '爆款'
        elif hot_prob >= 0.5:
            return '高播放'
        elif hot_prob >= 0.3:
            return '中播放量'
        else:
            return '低播放'

    def _generate_category_probabilities(self, hot_prob: float) -> Dict[str, float]:
        return {
            '爆款潜力': hot_prob * 0.8,
            '高播放量': hot_prob * 0.9 - hot_prob * 0.3,
            '中等播放量': (1 - hot_prob) * 0.6,
            '低播放量': (1 - hot_prob) * 0.4
        }

    def _generate_optimization_suggestions(self, title: str, title_features: Dict,
                                           partition: str, hot_prob: float) -> Tuple[List[str], List[str]]:
        suggestions = []
        keywords = []
        keywords = list(set(keywords))

        return suggestions, keywords

    def analyze_multiple_titles(self, titles: List[str], partition: str = None) -> pd.DataFrame:

        results = []

        return pd.DataFrame(results)


def main():

    predictor = BilibiliVideoPredictor()

    if predictor.partition_info:
        partitions = list(predictor.partition_info.keys())
        for i, partition in enumerate(partitions[:20], 1):
            print(f"  {i:2d}. {partition}")

    while True:
        print("1. 预测单个视频标题")

        choice = input("\n请选择操作 (1-4): ").strip()

        if choice == '1':
            print("\n请输入视频标题:")
            title = input("标题: ").strip()

            print("\n请选择分区（直接输入分区名称，或按Enter跳过）:")
            partition = input("分区: ").strip()

            if not title:
                print("标题不能为空")
                continue

            if partition:
                print(f"   分区: {partition}")

            result = predictor.predict_hot_probability(title, partition if partition else None)

            print(f"标题: {result['title']}")
            if partition:
                print(f"分区: {result['partition']}")
            print(f"热门概率: {result['hot_probability']:.1%}")
            print(f"预测类别: {result['predicted_category']}")

            print(f"\n类别概率分布:")
            for category, prob in result['category_probabilities'].items():
                print(f"  {category}: {prob:.1%}")

            print(f"\n标题特征:")
            for feature, value in result['title_features'].items():
                print(f"  {feature}: {value}")




if __name__ == "__main__":
    main()