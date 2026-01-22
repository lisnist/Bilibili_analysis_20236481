import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import json
from collections import Counter
import jieba
import jieba.analyse
from wordcloud import WordCloud
import matplotlib.font_manager as fm
from scipy import stats

warnings.filterwarnings('ignore')

#避免乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DataAnalyzer:
    """
    数据分析器
    """

    def __init__(self, data_loader=None):
        self.data_loader = data_loader
        self.datasets = {}
        self.analysis_results = {}
        self.processed_data = {}
        self.viz_dir = "./analysis_results/visualizations"
        self.results_dir = "./analysis_results"

        #创建输出目录
        os.makedirs(self.viz_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        #初始化分词器
        try:
            jieba.initialize()
            print("分词器初始化成功")
        except:
            print("分词器初始化失败，将使用简单分词方法")

    def load_datasets_from_loader(self):
        """加载数据集"""
        if self.data_loader is None:
            print("无数据加载器")
            return False

        self.datasets = self.data_loader.datasets
        print(f"成功加载 {len(self.datasets)} 个数据集")
        return True

    def load_datasets_directly(self, data_dict: Dict[str, pd.DataFrame]):
        """直接加载数据集"""
        self.datasets = data_dict
        print(f"成功加载 {len(self.datasets)} 个数据集")

    def check_column_exists(self, df: pd.DataFrame, column_name: str) -> bool:
        """检查列是否存在"""
        return column_name in df.columns

    def preprocess_up_data(self, df: pd.DataFrame) -> pd.DataFrame:

        print("预处理UP主数据")
        print(f"原始数据形状: {df.shape}")
        print(f"原始列: {list(df.columns)}")

        #创建副本以避免修改原始数据
        up_df = df.copy()

        #处理缺失值 - 只处理存在的列
        print("缺失值统计:")
        existing_columns = []
        for col in up_df.columns:
            missing = up_df[col].isnull().sum()
            if missing > 0:
                print(f"  {col}: {missing} 个缺失值 ({missing/len(up_df)*100:.2f}%)")
            existing_columns.append(col)

        #处理特定列的缺失值（如果存在）
        if 'sex' in existing_columns:
            up_df['sex'] = up_df['sex'].fillna('unknown')
            up_df['sex'] = up_df['sex'].astype(str)

        if 'sign' in existing_columns:
            up_df['sign'] = up_df['sign'].fillna('')
            up_df['sign'] = up_df['sign'].astype(str)

        #处理数值型列的缺失值
        numeric_columns = ['level', 'vip_type', 'vip_status', 'vip_role',
                          'archive', 'fans', 'friend', 'like_num', 'is_senior']

        for col in numeric_columns:
            if col in existing_columns:
                if up_df[col].isnull().any():
                    #使用中位数填充数值型缺失值
                    median_val = up_df[col].median()
                    up_df[col] = up_df[col].fillna(median_val)
                    print(f"  {col}: 使用中位数 {median_val} 填充 {up_df[col].isnull().sum()} 个缺失值")

        #数据类型转换
        if 'uid' in existing_columns:
            up_df['uid'] = up_df['uid'].astype(str)

        if 'name' in existing_columns:
            up_df['name'] = up_df['name'].astype(str)

        if 'avatar' in existing_columns:
            up_df['avatar'] = up_df['avatar'].astype(str)

        #创建新特征
        #粉丝影响力等级
        if 'fans' in existing_columns:
            try:
                up_df['fans_level'] = pd.cut(
                    up_df['fans'],
                    bins=[-1, 1000, 10000, 100000, 1000000, float('inf')],
                    labels=['微小', '小型', '中型', '大型', '顶级']
                )
            except Exception as e:
                print(f"创建粉丝等级失败: {e}")
                up_df['fans_level'] = '未知'

        #活跃度特征
        if 'archive' in existing_columns and 'fans' in existing_columns:
            try:
                up_df['activity_ratio'] = up_df['archive'] / (up_df['fans'] + 1)
            except:
                up_df['activity_ratio'] = 0

        #社交网络特征
        if 'friend' in existing_columns and 'fans' in existing_columns:
            try:
                up_df['social_density'] = up_df['friend'] / (up_df['fans'] + 1)
            except:
                up_df['social_density'] = 0

        #UP主类型（基于粉丝数和投稿数）
        if 'fans' in existing_columns and 'archive' in existing_columns:
            try:
                conditions = [
                    (up_df['fans'] > 100000) & (up_df['archive'] > 100),
                    (up_df['fans'] > 10000) & (up_df['archive'] > 50),
                    (up_df['fans'] > 1000) & (up_df['archive'] > 10),
                    (up_df['fans'] <= 1000)
                ]
                choices = ['专业创作者', '活跃创作者', '普通创作者', '新手创作者']
                up_df['creator_type'] = np.select(conditions, choices, default='普通创作者')
            except:
                up_df['creator_type'] = '未知'

        print(f"预处理完成，新数据形状: {up_df.shape}")
        new_cols = set(up_df.columns) - set(df.columns)
        if new_cols:
            print(f"新增列: {new_cols}")

        return up_df

    def preprocess_video_data(self, df: pd.DataFrame) -> pd.DataFrame:

        print("预处理视频数据")
        print(f"原始数据形状: {df.shape}")
        print(f"原始列: {list(df.columns)}")

        #创建副本以避免修改原始数据
        video_df = df.copy()

        #处理缺失值
        print("缺失值统计:")
        existing_columns = []
        for col in video_df.columns:
            missing = video_df[col].isnull().sum()
            if missing > 0:
                print(f"  {col}: {missing} 个缺失值 ({missing/len(video_df)*100:.2f}%)")
            existing_columns.append(col)

        #处理所有列的缺失值
        for col in existing_columns:
            if video_df[col].isnull().any():
                if video_df[col].dtype == 'object':
                    video_df[col] = video_df[col].fillna('')
                else:
                    video_df[col] = video_df[col].fillna(0)

        #数据类型转换
        #确保数值列是数值类型
        numeric_cols = ['排名', '播放量', '弹幕量', '评论量', '硬币',
                       '点赞量', '分享量', '收藏量']

        for col in numeric_cols:
            if col in existing_columns:
                try:
                    video_df[col] = pd.to_numeric(video_df[col], errors='coerce')
                    # 填充转换失败的值
                    video_df[col] = video_df[col].fillna(0)
                except Exception as e:
                    print(f"转换列 {col} 失败: {e}")

        #文本处理
        if '标题' in existing_columns:
            #清理标题中的HTML标签
            def clean_title(title):
                if isinstance(title, str):
                    #移除HTML标签
                    title = re.sub(r'<[^>]+>', '', title)
                    #移除特殊字符但保留中文、英文、数字和常见标点
                    title = re.sub(r'[^\w\u4e00-\u9fff\s【】\[\]()（）！!？?，,。.、;；:：]', '', title)
                    return title.strip()
                return str(title)

            video_df['标题_清洗'] = video_df['标题'].apply(clean_title)

        #创建新特征
        #视频互动指数（加权综合评分）
        interaction_features = []
        if '播放量' in existing_columns:
            interaction_features.append(('播放量', 0.3))
        if '弹幕量' in existing_columns:
            interaction_features.append(('弹幕量', 0.2))
        if '评论量' in existing_columns:
            interaction_features.append(('评论量', 0.15))
        if '点赞量' in existing_columns:
            interaction_features.append(('点赞量', 0.15))
        if '收藏量' in existing_columns:
            interaction_features.append(('收藏量', 0.1))
        if '分享量' in existing_columns:
            interaction_features.append(('分享量', 0.1))

        if interaction_features:
            video_df['互动指数'] = 0
            for col, weight in interaction_features:
                # 归一化处理
                if video_df[col].max() > 0:
                    normalized = video_df[col] / video_df[col].max()
                    video_df['互动指数'] += normalized * weight * 100
            print(f"使用 {len(interaction_features)} 个互动特征计算互动指数")

        #弹幕密度（每万播放的弹幕数）
        if '弹幕量' in existing_columns and '播放量' in existing_columns:
            video_df['弹幕密度'] = video_df['弹幕量'] / (video_df['播放量'] / 10000 + 1)

        #点赞率、收藏率、分享率
        if '播放量' in existing_columns:
            if '点赞量' in existing_columns:
                video_df['点赞率'] = video_df['点赞量'] / (video_df['播放量'] + 1) * 100
            if '收藏量' in existing_columns:
                video_df['收藏率'] = video_df['收藏量'] / (video_df['播放量'] + 1) * 100
            if '分享量' in existing_columns:
                video_df['分享率'] = video_df['分享量'] / (video_df['播放量'] + 1) * 100

        #视频质量评分
        quality_features = []
        if '点赞率' in video_df.columns:
            quality_features.append(('点赞率', 0.4))
        if '收藏率' in video_df.columns:
            quality_features.append(('收藏率', 0.3))
        if '分享率' in video_df.columns:
            quality_features.append(('分享率', 0.3))

        if quality_features:
            video_df['质量评分'] = 0
            for col, weight in quality_features:
                video_df['质量评分'] += video_df[col] * weight

        #提取标题中的关键词
        if '标题' in existing_columns:
            def extract_tags(title):
                if isinstance(title, str):
                    #匹配【】或[]内的内容
                    tags = re.findall(r'【(.*?)】|\[(.*?)\]', title)
                    #展平列表并过滤空值
                    tags = [tag for pair in tags for tag in pair if tag]
                    return tags
                return []

            video_df['标题标签'] = video_df['标题'].apply(extract_tags)

        print(f"预处理完成，新数据形状: {video_df.shape}")
        new_cols = set(video_df.columns) - set(df.columns)
        if new_cols:
            print(f"新增列: {new_cols}")

        return video_df

    def preprocess_social_media_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:

        print("预处理社交媒体数据")
        print(f"原始数据形状: {df.shape}")
        print(f"原始列: {list(df.columns)}")

        #创建副本以避免修改原始数据
        social_df = df.copy()

        #处理缺失值
        print("缺失值统计:")
        existing_columns = []
        for col in social_df.columns:
            missing = social_df[col].isnull().sum()
            if missing > 0:
                print(f"  {col}: {missing} 个缺失值 ({missing/len(social_df)*100:.2f}%)")
            existing_columns.append(col)

        #填充文本列的空值
        text_cols = ['content_description', 'hashtags', 'comments_text',
                    'content_category', 'language']

        for col in text_cols:
            if col in existing_columns:
                social_df[col] = social_df[col].fillna('')

        #填充数值列的空值
        numeric_cols = ['views', 'likes', 'shares', 'comments_count',
                       'follower_count', 'content_length']

        for col in numeric_cols:
            if col in existing_columns:
                social_df[col] = social_df[col].fillna(0)

        #数据类型转换
        #转换日期列
        if 'post_date' in existing_columns:
            try:
                social_df['post_date'] = pd.to_datetime(social_df['post_date'], errors='coerce')
            except:
                print("日期转换失败，保持原样")

        #提取B站数据
        bilibili_df = pd.DataFrame()
        if 'platform' in existing_columns:
            bilibili_mask = social_df['platform'] == 'Bilibili'
            bilibili_df = social_df[bilibili_mask].copy()
            print(f"提取到 {len(bilibili_df)} 条B站数据")

        #创建跨平台特征
        #互动率
        if all(col in existing_columns for col in ['views', 'likes', 'shares', 'comments_count']):
            social_df['互动率'] = (social_df['likes'] + social_df['shares'] + social_df['comments_count']) / (social_df['views'] + 1) * 100

        #内容类型映射
        if 'content_category' in existing_columns:
            content_mapping = {
                'beauty': '美妆', 'lifestyle': '生活', 'gaming': '游戏',
                'tech': '科技', 'food': '美食', 'travel': '旅行',
                'fashion': '时尚', 'education': '教育', 'entertainment': '娱乐',
                'music': '音乐', 'sports': '体育'
            }

            def map_category(cat):
                if isinstance(cat, str):
                    cat_lower = cat.lower()
                    for eng, chi in content_mapping.items():
                        if eng in cat_lower:
                            return chi
                return '其他'

            social_df['内容类别_中文'] = social_df['content_category'].apply(map_category)

        print(f"预处理完成，总数据: {social_df.shape}")

        return social_df, bilibili_df

    def analyze_up_data(self, up_df: pd.DataFrame) -> Dict[str, Any]:
        """
        分析UP主数据
        """
        results = {}

        try:
            #基础统计信息
            results['basic_stats'] = {
                'total_up': len(up_df),
                'data_columns': list(up_df.columns)
            }

            #添加可用的统计信息
            if 'sex' in up_df.columns:
                results['basic_stats']['gender_dist'] = up_df['sex'].value_counts().to_dict()

            if 'level' in up_df.columns:
                results['basic_stats']['level_dist'] = up_df['level'].value_counts().sort_index().to_dict()

            if 'vip_type' in up_df.columns:
                results['basic_stats']['vip_dist'] = up_df['vip_type'].value_counts().to_dict()

            if 'is_senior' in up_df.columns:
                results['basic_stats']['senior_up'] = int(up_df['is_senior'].sum())

            print(f"UP主总数: {results['basic_stats']['total_up']}")
            if 'gender_dist' in results['basic_stats']:
                print(f"性别分布: {results['basic_stats']['gender_dist']}")
            if 'senior_up' in results['basic_stats']:
                print(f"高级UP主数量: {results['basic_stats']['senior_up']}")

            #粉丝分布分析
            if 'fans' in up_df.columns:
                fans_stats = up_df['fans'].describe()
                results['fans_distribution'] = {
                    'mean': float(fans_stats['mean']),
                    'median': float(fans_stats['50%']),
                    'std': float(fans_stats['std']),
                    'min': float(fans_stats['min']),
                    'max': float(fans_stats['max']),
                    'q1': float(fans_stats['25%']),
                    'q3': float(fans_stats['75%'])
                }
                print(f"平均粉丝数: {results['fans_distribution']['mean']:.0f}")

            #粉丝级别分布
            if 'fans_level' in up_df.columns:
                results['fans_level_dist'] = up_df['fans_level'].value_counts().to_dict()
                print(f"粉丝级别分布: {results['fans_level_dist']}")

            #创作者类型分布
            if 'creator_type' in up_df.columns:
                results['creator_type_dist'] = up_df['creator_type'].value_counts().to_dict()
                print(f"创作者类型分布: {results['creator_type_dist']}")

            #相关性分析
            numeric_cols = [col for col in ['level', 'archive', 'fans', 'friend', 'like_num']
                          if col in up_df.columns]

            if len(numeric_cols) >= 2:
                correlation = up_df[numeric_cols].corr()
                results['correlation_matrix'] = correlation.to_dict()
                print(f"计算了 {len(numeric_cols)} 个数值列的相关性")

            #签名分析（提取关键词）
            if 'sign' in up_df.columns:
                all_signs = ' '.join(up_df['sign'].astype(str).tolist())

                try:
                    keywords = jieba.analyse.extract_tags(all_signs, topK=20, withWeight=True)
                    results['sign_keywords'] = dict(keywords)
                    print(f"提取到 {len(keywords)} 个签名关键词")
                except Exception as e:
                    print(f"使用jieba提取关键词失败: {e}")
                    # 使用简单词频统计
                    words = re.findall(r'[\u4e00-\u9fff]+', all_signs)
                    word_counts = Counter(words)
                    results['sign_keywords'] = dict(word_counts.most_common(20))

            #高级UP主特征分析
            if 'is_senior' in up_df.columns and 'fans' in up_df.columns:
                senior_up = up_df[up_df['is_senior'] == 1]
                if not senior_up.empty:
                    results['senior_up_stats'] = {
                        'count': len(senior_up),
                        'avg_fans': float(senior_up['fans'].mean()) if 'fans' in senior_up.columns else 0,
                        'avg_archive': float(senior_up['archive'].mean()) if 'archive' in senior_up.columns else 0,
                        'avg_level': float(senior_up['level'].mean()) if 'level' in senior_up.columns else 0
                    }
                    print(f"高级UP主平均粉丝数: {results['senior_up_stats']['avg_fans']:.0f}")

            #粉丝数分布统计
            if 'fans' in up_df.columns:
                results['fans_percentiles'] = {
                    'top_10%': float(up_df['fans'].quantile(0.9)),
                    'top_25%': float(up_df['fans'].quantile(0.75)),
                    'median': float(up_df['fans'].median()),
                    'bottom_25%': float(up_df['fans'].quantile(0.25)),
                    'bottom_10%': float(up_df['fans'].quantile(0.1))
                }

            print("UP主数据分析完成")

        except Exception as e:
            print(f"UP主数据分析出错: {str(e)}")
            import traceback
            traceback.print_exc()

        return results

    def analyze_video_data(self, video_df: pd.DataFrame) -> Dict[str, Any]:
        """
        分析视频数据
        """
        results = {}

        try:
            #基础统计信息
            results['basic_stats'] = {
                'total_videos': len(video_df),
                'data_columns': list(video_df.columns)
            }

            if '作者' in video_df.columns:
                results['basic_stats']['unique_authors'] = video_df['作者'].nunique()

            if '分区' in video_df.columns:
                results['basic_stats']['unique_partitions'] = video_df['分区'].nunique()

            print(f"视频总数: {results['basic_stats']['total_videos']}")
            if 'unique_authors' in results['basic_stats']:
                print(f"作者数: {results['basic_stats']['unique_authors']}")
            if 'unique_partitions' in results['basic_stats']:
                print(f"分区数: {results['basic_stats']['unique_partitions']}")

            #分区热度分析
            if '分区' in video_df.columns:
                #使用可用的指标进行分析
                agg_dict = {'标题': 'count'}  #视频数

                if '播放量' in video_df.columns:
                    agg_dict['播放量'] = ['sum', 'mean', 'median']

                if '互动指数' in video_df.columns:
                    agg_dict['互动指数'] = 'mean'

                if '点赞率' in video_df.columns:
                    agg_dict['点赞率'] = 'mean'

                if '弹幕密度' in video_df.columns:
                    agg_dict['弹幕密度'] = 'mean'

                partition_stats = video_df.groupby('分区').agg(agg_dict)

                #重命名列
                new_columns = []
                for col in partition_stats.columns:
                    if col[1] == '':
                        new_columns.append(col[0])
                    else:
                        new_columns.append(f"{col[1]}_{col[0]}" if col[1] else col[0])

                partition_stats.columns = new_columns

                #重命名已知的列
                column_mapping = {
                    '标题': '视频数',
                    'sum_播放量': '总播放量',
                    'mean_播放量': '平均播放量',
                    'median_播放量': '播放量中位数',
                    'mean_互动指数': '平均互动指数',
                    'mean_点赞率': '平均点赞率',
                    'mean_弹幕密度': '平均弹幕密度'
                }

                partition_stats = partition_stats.rename(columns=column_mapping)

                #排序
                if '总播放量' in partition_stats.columns:
                    partition_stats = partition_stats.sort_values('总播放量', ascending=False)

                results['partition_analysis'] = partition_stats.to_dict('index')
                print(f"分析了 {len(partition_stats)} 个分区")

            #热门视频特征分析（前10%）
            if '播放量' in video_df.columns and len(video_df) > 10:
                try:
                    top_percentile = 0.1
                    top_threshold = video_df['播放量'].quantile(1 - top_percentile)
                    top_videos = video_df[video_df['播放量'] >= top_threshold]

                    results['top_videos_analysis'] = {
                        'threshold': float(top_threshold),
                        'count': len(top_videos),
                        'percentage': len(top_videos) / len(video_df) * 100
                    }

                    #添加可用的指标
                    if '弹幕密度' in video_df.columns:
                        results['top_videos_analysis']['avg_danmaku_density'] = float(top_videos['弹幕密度'].mean())

                    if '点赞率' in video_df.columns:
                        results['top_videos_analysis']['avg_like_rate'] = float(top_videos['点赞率'].mean())

                    if '质量评分' in video_df.columns:
                        results['top_videos_analysis']['avg_quality_score'] = float(top_videos['质量评分'].mean())

                    if '播放量' in video_df.columns:
                        results['top_videos_analysis']['avg_play'] = float(top_videos['播放量'].mean())

                    print(f"热门视频（前10%）数量: {results['top_videos_analysis']['count']}")
                except Exception as e:
                    print(f"热门视频分析失败: {e}")

            #标题关键词分析
            if '标题_清洗' in video_df.columns:
                all_titles = ' '.join(video_df['标题_清洗'].astype(str).tolist())

                try:
                    keywords = jieba.analyse.extract_tags(all_titles, topK=30, withWeight=True)
                    results['title_keywords'] = dict(keywords)
                    print(f"提取到 {len(keywords)} 个标题关键词")
                except Exception as e:
                    print(f"使用jieba提取标题关键词失败: {e}")
                    # 使用简单词频统计
                    words = re.findall(r'[\u4e00-\u9fff]+', all_titles)
                    word_counts = Counter(words)
                    results['title_keywords'] = dict(word_counts.most_common(30))

            #互动指标相关性分析
            interaction_cols = []
            for col in ['播放量', '弹幕量', '评论量', '点赞量', '收藏量', '分享量']:
                if col in video_df.columns:
                    interaction_cols.append(col)

            if len(interaction_cols) >= 2:
                try:
                    interaction_corr = video_df[interaction_cols].corr()
                    results['interaction_correlation'] = interaction_corr.to_dict()
                    print(f"计算了 {len(interaction_cols)} 个互动指标的相关性")
                except Exception as e:
                    print(f"相关性分析失败: {e}")

            #播放量分布分析
            if '播放量' in video_df.columns:
                play_stats = video_df['播放量'].describe()
                results['play_distribution'] = {
                    'mean': float(play_stats['mean']),
                    'median': float(play_stats['50%']),
                    'std': float(play_stats['std']),
                    'min': float(play_stats['min']),
                    'max': float(play_stats['max']),
                    'q1': float(play_stats['25%']),
                    'q3': float(play_stats['75%'])
                }
                print(f"平均播放量: {results['play_distribution']['mean']:.0f}")

            #标题标签分析
            if '标题标签' in video_df.columns:
                all_tags = []
                for tags in video_df['标题标签']:
                    if isinstance(tags, list):
                        all_tags.extend(tags)

                tag_counts = Counter(all_tags)
                results['title_tags'] = dict(tag_counts.most_common(20))
                print(f"提取到 {len(tag_counts)} 个标题标签")

            #分区与互动关系分析
            if '分区' in video_df.columns and '互动指数' in video_df.columns:
                partition_interaction = video_df.groupby('分区')['互动指数'].agg(['mean', 'std', 'count']).round(2)
                results['partition_interaction'] = partition_interaction.sort_values('mean', ascending=False).to_dict('index')

            #播放量分段分析
            if '播放量' in video_df.columns:
                try:
                    # 创建播放量分段
                    bins = [0, 1000, 10000, 100000, 1000000, 10000000, float('inf')]
                    labels = ['<1k', '1k-10k', '10k-100k', '100k-1M', '1M-10M', '>10M']

                    if video_df['播放量'].max() > 0:
                        video_df['播放量分段'] = pd.cut(video_df['播放量'], bins=bins, labels=labels)
                        play_segment_counts = video_df['播放量分段'].value_counts().to_dict()
                        results['play_segment_distribution'] = play_segment_counts
                except Exception as e:
                    print(f"播放量分段分析失败: {e}")

            print("视频数据分析完成")

        except Exception as e:
            print(f"视频数据分析出错: {str(e)}")
            import traceback
            traceback.print_exc()

        return results

    def analyze_social_media_data(self, social_df: pd.DataFrame, bilibili_df: pd.DataFrame) -> Dict[str, Any]:
        """
        分析社交媒体数据
        """
        results = {}

        try:
            # 平台分布
            if 'platform' in social_df.columns:
                results['platform_dist'] = social_df['platform'].value_counts().to_dict()
                print(f"平台分布: {results['platform_dist']}")

            #B站平台分析
            if not bilibili_df.empty:
                results['bilibili_analysis'] = {
                    'total_posts': len(bilibili_df)
                }

                if 'content_category' in bilibili_df.columns:
                    results['bilibili_analysis']['content_categories'] = bilibili_df['content_category'].value_counts().to_dict()

                if 'views' in bilibili_df.columns:
                    results['bilibili_analysis']['avg_views'] = float(bilibili_df['views'].mean())

                if '互动率' in bilibili_df.columns:
                    results['bilibili_analysis']['avg_interaction_rate'] = float(bilibili_df['互动率'].mean())

                print(f"B站内容数: {results['bilibili_analysis']['total_posts']}")

            #内容类型分析（跨平台）
            if 'content_category' in social_df.columns:
                category_stats = social_df.groupby('content_category').size().to_dict()
                results['category_distribution'] = category_stats
                print(f"内容类型数: {len(category_stats)}")

            #赞助内容分析
            if 'is_sponsored' in social_df.columns:
                sponsored_stats = social_df['is_sponsored'].value_counts().to_dict()
                results['sponsored_distribution'] = sponsored_stats
                print(f"赞助内容分布: {sponsored_stats}")

            #语言分布
            if 'language' in social_df.columns:
                results['language_dist'] = social_df['language'].value_counts().to_dict()

            #热门话题标签分析（hashtags）
            if 'hashtags' in social_df.columns:
                all_hashtags = []
                for tags in social_df['hashtags'].astype(str):
                    if tags and tags.lower() != 'nan':
                        # 分割逗号分隔的标签
                        tag_list = [tag.strip() for tag in tags.split(',') if tag.strip()]
                        all_hashtags.extend(tag_list)

                hashtag_counts = Counter(all_hashtags)
                results['popular_hashtags'] = dict(hashtag_counts.most_common(20))
                print(f"提取到 {len(hashtag_counts)} 个话题标签")

            #跨平台互动率对比
            if 'platform' in social_df.columns and '互动率' in social_df.columns:
                platform_interaction = social_df.groupby('platform')['互动率'].agg(['mean', 'count']).round(2)
                results['platform_interaction_comparison'] = platform_interaction.sort_values('mean', ascending=False).to_dict('index')

            print("社交媒体数据分析完成")

        except Exception as e:
            print(f"社交媒体数据分析出错: {str(e)}")
            import traceback
            traceback.print_exc()

        return results

    def create_visualizations(self):
        """
        创建可视化图表
        """
        print("\n" + "="*60)
        print("开始创建可视化图表")
        print("="*60)

        try:
            #UP主数据可视化
            if 'up_data_analysis' in self.analysis_results:
                self._visualize_up_data(self.analysis_results['up_data_analysis'])

            #视频数据可视化
            if 'video_data_analysis' in self.analysis_results:
                self._visualize_video_data(self.analysis_results['video_data_analysis'])

            #社交媒体数据可视化
            if 'social_media_analysis' in self.analysis_results:
                self._visualize_social_media_data(self.analysis_results['social_media_analysis'])

            print(f"可视化图表已保存到: {self.viz_dir}")

        except Exception as e:
            print(f"创建可视化图表失败: {str(e)}")

    def _visualize_up_data(self, results: Dict[str, Any]):
        """可视化UP主数据"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('B站UP主数据分析', fontsize=16, fontweight='bold')

            #粉丝级别分布图
            ax1 = axes[0, 0]
            if 'fans_level_dist' in results and results['fans_level_dist']:
                levels = list(results['fans_level_dist'].keys())
                counts = list(results['fans_level_dist'].values())

                #过滤无效的级别
                valid_indices = [i for i, level in enumerate(levels) if str(level) != 'nan']
                levels = [levels[i] for i in valid_indices]
                counts = [counts[i] for i in valid_indices]

                if levels and counts:
                    bars = ax1.bar(levels, counts, color='steelblue', alpha=0.8)
                    ax1.set_title('UP主粉丝级别分布', fontsize=14, fontweight='bold')
                    ax1.set_xlabel('粉丝级别', fontsize=12)
                    ax1.set_ylabel('UP主数量', fontsize=12)
                    ax1.tick_params(axis='x', rotation=45)

                    #在柱子上方添加数值
                    for bar in bars:
                        height = bar.get_height()
                        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                f'{int(height)}', ha='center', va='bottom', fontsize=10)

            #性别分布饼图
            ax2 = axes[0, 1]
            if 'basic_stats' in results and 'gender_dist' in results['basic_stats']:
                gender_data = results['basic_stats']['gender_dist']
                if gender_data:
                    labels = list(gender_data.keys())
                    sizes = list(gender_data.values())

                    #过滤无效数据
                    valid_data = [(label, size) for label, size in zip(labels, sizes)
                                 if str(label).lower() != 'nan']

                    if valid_data:
                        labels, sizes = zip(*valid_data)
                        wedges, texts, autotexts = ax2.pie(sizes, labels=labels, autopct='%1.1f%%',
                                                         startangle=90, colors=['lightcoral', 'lightblue', 'lightgreen'])
                        ax2.set_title('UP主性别分布', fontsize=14, fontweight='bold')

                        #文本
                        for autotext in autotexts:
                            autotext.set_color('white')
                            autotext.set_fontweight('bold')

            #创作者类型分布
            ax3 = axes[1, 0]
            if 'creator_type_dist' in results and results['creator_type_dist']:
                creator_data = results['creator_type_dist']
                types = list(creator_data.keys())
                counts = list(creator_data.values())

                #过滤无效类型
                valid_indices = [i for i, t in enumerate(types) if str(t).lower() != 'nan']
                types = [types[i] for i in valid_indices]
                counts = [counts[i] for i in valid_indices]

                if types and counts:
                    colors = plt.cm.Set3(np.linspace(0, 1, len(types)))
                    bars = ax3.barh(types, counts, color=colors, alpha=0.8)
                    ax3.set_title('创作者类型分布', fontsize=14, fontweight='bold')
                    ax3.set_xlabel('数量', fontsize=12)

                    #添加数值
                    for bar in bars:
                        width = bar.get_width()
                        ax3.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                                f'{int(width)}', ha='left', va='center', fontsize=10)

            #签名关键词词云
            ax4 = axes[1, 1]
            if 'sign_keywords' in results and results['sign_keywords']:
                try:
                    # 创建词云
                    wordcloud = WordCloud(
                        font_path=None,
                        width=800,
                        height=400,
                        background_color='white',
                        max_words=50,
                        colormap='viridis',
                        contour_width=1,
                        contour_color='steelblue'
                    ).generate_from_frequencies(results['sign_keywords'])

                    ax4.imshow(wordcloud, interpolation='bilinear')
                    ax4.set_title('UP主签名关键词词云', fontsize=14, fontweight='bold')
                    ax4.axis('off')
                except Exception as e:
                    ax4.text(0.5, 0.5, '词云生成失败', ha='center', va='center',
                           fontsize=12, transform=ax4.transAxes)
                    ax4.axis('off')

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/up_data_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            print("UP主数据可视化完成")

        except Exception as e:
            print(f"UP主数据可视化失败: {str(e)}")

    def _visualize_video_data(self, results: Dict[str, Any]):
        """可视化视频数据"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))
            fig.suptitle('B站视频数据分析', fontsize=16, fontweight='bold')

            #各分区视频数量
            ax1 = axes[0, 0]
            if 'partition_analysis' in results and results['partition_analysis']:
                partitions = list(results['partition_analysis'].keys())[:10]  # 取前10个分区
                video_counts = []

                for partition in partitions:
                    if '视频数' in results['partition_analysis'][partition]:
                        video_counts.append(results['partition_analysis'][partition]['视频数'])
                    else:
                        #尝试其他可能的列名
                        for key in results['partition_analysis'][partition].keys():
                            if '标题' in key or 'count' in key.lower():
                                video_counts.append(results['partition_analysis'][partition][key])
                                break
                        else:
                            video_counts.append(0)

                if video_counts and any(video_counts):
                    bars = ax1.barh(partitions[::-1], video_counts[::-1], color='skyblue', alpha=0.8)
                    ax1.set_title('各分区视频数量（Top 10）', fontsize=14, fontweight='bold')
                    ax1.set_xlabel('视频数量', fontsize=12)

                    #在柱子右侧添加数值
                    for bar in bars:
                        width = bar.get_width()
                        ax1.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                                f'{int(width)}', ha='left', va='center', fontsize=10)

            #各分区总播放量
            ax2 = axes[0, 1]
            if 'partition_analysis' in results and results['partition_analysis']:
                partitions = list(results['partition_analysis'].keys())[:10]
                total_plays = []

                for partition in partitions:
                    play_keys = [k for k in results['partition_analysis'][partition].keys()
                                if '播放量' in k or 'play' in k.lower()]
                    if play_keys:
                        #优先使用总播放量
                        for key in ['总播放量', 'sum_播放量', '播放量_sum']:
                            if key in results['partition_analysis'][partition]:
                                total_plays.append(results['partition_analysis'][partition][key])
                                break
                        else:
                            total_plays.append(results['partition_analysis'][partition][play_keys[0]])
                    else:
                        total_plays.append(0)

                if total_plays and any(total_plays):
                    #转换为百万单位
                    total_plays_m = [p/1000000 for p in total_plays]
                    bars = ax2.barh(partitions[::-1], total_plays_m[::-1], color='lightgreen', alpha=0.8)
                    ax2.set_title('各分区总播放量（Top 10，单位：百万）', fontsize=14, fontweight='bold')
                    ax2.set_xlabel('总播放量（百万）', fontsize=12)

                    #在柱子右侧添加数值
                    for bar in bars:
                        width = bar.get_width()
                        ax2.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                                f'{width:.1f}M', ha='left', va='center', fontsize=10)

            #各分区平均播放量
            ax3 = axes[0, 2]
            if 'partition_analysis' in results and results['partition_analysis']:
                partitions = list(results['partition_analysis'].keys())[:10]
                avg_plays = []

                for partition in partitions:
                    avg_keys = [k for k in results['partition_analysis'][partition].keys()
                               if '平均' in k or 'mean' in k.lower() or 'avg' in k.lower()]
                    if avg_keys:
                        avg_plays.append(results['partition_analysis'][partition][avg_keys[0]])
                    else:
                        avg_plays.append(0)

                if avg_plays and any(avg_plays):
                    #转换为千单位
                    avg_plays_k = [p/1000 if p > 1000 else p for p in avg_plays]
                    unit = '千' if max(avg_plays) > 1000 else ''

                    bars = ax3.barh(partitions[::-1], avg_plays_k[::-1], color='lightcoral', alpha=0.8)
                    ax3.set_title(f'各分区平均播放量（Top 10，单位：{unit}）', fontsize=14, fontweight='bold')
                    ax3.set_xlabel(f'平均播放量（{unit}）', fontsize=12)

                    #在柱子右侧添加数值
                    for bar in bars:
                        width = bar.get_width()
                        ax3.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                                f'{width:.0f}{unit}', ha='left', va='center', fontsize=10)

            #互动指标相关性热力图
            ax4 = axes[1, 0]
            if 'interaction_correlation' in results and results['interaction_correlation']:
                try:
                    corr_matrix = pd.DataFrame(results['interaction_correlation'])

                    #创建热力图
                    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                               center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax4)
                    ax4.set_title('互动指标相关性热力图', fontsize=14, fontweight='bold')

                    #调整标签
                    ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha='right')
                    ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0)
                except Exception as e:
                    ax4.text(0.5, 0.5, '相关性热力图生成失败', ha='center', va='center',
                           fontsize=12, transform=ax4.transAxes)
                    ax4.axis('off')

            #标题关键词词云
            ax5 = axes[1, 1]
            if 'title_keywords' in results and results['title_keywords']:
                try:
                    wordcloud = WordCloud(
                        font_path=None,
                        width=800,
                        height=400,
                        background_color='white',
                        max_words=50,
                        colormap='plasma',
                        contour_width=1,
                        contour_color='darkred'
                    ).generate_from_frequencies(results['title_keywords'])

                    ax5.imshow(wordcloud, interpolation='bilinear')
                    ax5.set_title('视频标题关键词词云', fontsize=14, fontweight='bold')
                    ax5.axis('off')
                except Exception as e:
                    ax5.text(0.5, 0.5, '词云生成失败', ha='center', va='center',
                           fontsize=12, transform=ax5.transAxes)
                    ax5.axis('off')

            #播放量分布箱线图
            ax6 = axes[1, 2]
            if 'play_distribution' in results and results['play_distribution']:
                try:
                    #创建模拟数据用于箱线图
                    stats_data = [[
                        results['play_distribution']['min'],
                        results['play_distribution']['q1'],
                        results['play_distribution']['median'],
                        results['play_distribution']['q3'],
                        results['play_distribution']['max']
                    ]]

                    bp = ax6.boxplot(stats_data, patch_artist=True, labels=['播放量'])

                    #美化箱线图
                    colors = ['lightblue', 'lightgreen']
                    for patch, color in zip(bp['boxes'], colors):
                        patch.set_facecolor(color)

                    ax6.set_title('播放量分布箱线图', fontsize=14, fontweight='bold')
                    ax6.set_ylabel('播放量', fontsize=12)

                    #添加统计值标注
                    stats_text = f"中位数: {results['play_distribution']['median']:.0f}\n"
                    stats_text += f"平均值: {results['play_distribution']['mean']:.0f}\n"
                    stats_text += f"标准差: {results['play_distribution']['std']:.0f}"

                    ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
                           fontsize=10, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                except Exception as e:
                    ax6.text(0.5, 0.5, '箱线图生成失败', ha='center', va='center',
                           fontsize=12, transform=ax6.transAxes)
                    ax6.axis('off')

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/video_data_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            #创建额外的图表：分区互动指数对比
            if 'partition_analysis' in results and results['partition_analysis']:
                self._create_partition_interaction_chart(results)

            print("视频数据可视化完成")

        except Exception as e:
            print(f"视频数据可视化失败: {str(e)}")
            import traceback
            traceback.print_exc()

    def _create_partition_interaction_chart(self, results: Dict[str, Any]):
        """创建分区互动指数对比图"""
        try:
            if 'partition_analysis' not in results:
                return

            fig, ax = plt.subplots(figsize=(12, 8))

            partitions = []
            interaction_scores = []

            for partition, stats in results['partition_analysis'].items():
                #查找互动指数
                for key in ['平均互动指数', 'mean_互动指数', '互动指数_mean']:
                    if key in stats:
                        partitions.append(partition)
                        interaction_scores.append(stats[key])
                        break

            if partitions and interaction_scores:
                #排序
                sorted_data = sorted(zip(partitions, interaction_scores), key=lambda x: x[1], reverse=True)
                partitions, interaction_scores = zip(*sorted_data)

                #取前15个
                if len(partitions) > 15:
                    partitions = partitions[:15]
                    interaction_scores = interaction_scores[:15]

                colors = plt.cm.viridis(np.linspace(0, 1, len(partitions)))
                bars = ax.barh(partitions[::-1], interaction_scores[::-1], color=colors, alpha=0.8)

                ax.set_title('各分区互动指数对比（Top 15）', fontsize=16, fontweight='bold')
                ax.set_xlabel('平均互动指数', fontsize=12)
                ax.set_ylabel('分区', fontsize=12)

                #在柱子右侧添加数值
                for bar in bars:
                    width = bar.get_width()
                    ax.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                           f'{width:.1f}', ha='left', va='center', fontsize=10)

                plt.tight_layout()
                plt.savefig(f'{self.viz_dir}/partition_interaction_comparison.png',
                          dpi=300, bbox_inches='tight', facecolor='white')
                plt.close()

                print("创建了分区互动指数对比图")

        except Exception as e:
            print(f"创建分区互动指数对比图失败: {str(e)}")

    def _visualize_social_media_data(self, results: Dict[str, Any]):
        """可视化社交媒体数据"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('社交媒体数据分析', fontsize=16, fontweight='bold')

            #平台分布饼图
            ax1 = axes[0, 0]
            if 'platform_dist' in results and results['platform_dist']:
                platforms = list(results['platform_dist'].keys())
                counts = list(results['platform_dist'].values())

                if platforms and counts:
                    #过滤无效平台
                    valid_data = [(p, c) for p, c in zip(platforms, counts) if str(p).lower() != 'nan']

                    if valid_data:
                        platforms, counts = zip(*valid_data)

                        #如果平台太多，只显示前8个，其他合并为"其他"
                        if len(platforms) > 8:
                            top_platforms = platforms[:7]
                            top_counts = counts[:7]
                            other_count = sum(counts[7:])

                            platforms = list(top_platforms) + ['其他']
                            counts = list(top_counts) + [other_count]

                        colors = plt.cm.Set3(np.linspace(0, 1, len(platforms)))
                        wedges, texts, autotexts = ax1.pie(counts, labels=platforms, autopct='%1.1f%%',
                                                          startangle=90, colors=colors)
                        ax1.set_title('社交媒体平台分布', fontsize=14, fontweight='bold')

                        #文本
                        for autotext in autotexts:
                            autotext.set_color('white')
                            autotext.set_fontweight('bold')

            #B站内容类别分布
            ax2 = axes[0, 1]
            if 'bilibili_analysis' in results and 'content_categories' in results['bilibili_analysis']:
                categories = list(results['bilibili_analysis']['content_categories'].keys())
                cat_counts = list(results['bilibili_analysis']['content_categories'].values())

                if categories and cat_counts:
                    #过滤无效类别
                    valid_data = [(c, cnt) for c, cnt in zip(categories, cat_counts)
                                 if str(c).lower() != 'nan']

                    if valid_data:
                        categories, cat_counts = zip(*valid_data)

                        if len(categories) > 10:
                            categories = categories[:10]
                            cat_counts = cat_counts[:10]

                        colors = plt.cm.Pastel1(np.linspace(0, 1, len(categories)))
                        bars = ax2.barh(categories[::-1], cat_counts[::-1], color=colors, alpha=0.8)
                        ax2.set_title('B站内容类别分布（Top 10）', fontsize=14, fontweight='bold')
                        ax2.set_xlabel('内容数量', fontsize=12)

                        #在柱子右侧添加数值
                        for bar in bars:
                            width = bar.get_width()
                            ax2.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                                    f'{int(width)}', ha='left', va='center', fontsize=10)

            #赞助内容分布
            ax3 = axes[1, 0]
            if 'sponsored_distribution' in results and results['sponsored_distribution']:
                sponsored_types = list(results['sponsored_distribution'].keys())
                type_counts = list(results['sponsored_distribution'].values())

                if sponsored_types and type_counts:
                    #转换布尔值为文本
                    sponsored_types = ['赞助内容' if str(t).lower() == 'true' else '非赞助内容'
                                     for t in sponsored_types]

                    colors = ['lightcoral', 'lightblue']
                    bars = ax3.bar(sponsored_types, type_counts, color=colors, alpha=0.8)
                    ax3.set_title('赞助内容分布', fontsize=14, fontweight='bold')
                    ax3.set_ylabel('内容数量', fontsize=12)

                    #在柱子上方添加数值
                    for bar in bars:
                        height = bar.get_height()
                        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                f'{int(height)}', ha='center', va='bottom', fontsize=10)

            #热门话题标签
            ax4 = axes[1, 1]
            if 'popular_hashtags' in results and results['popular_hashtags']:
                hashtags = list(results['popular_hashtags'].keys())[:10]
                hashtag_counts = list(results['popular_hashtags'].values())[:10]

                if hashtags and hashtag_counts:
                    colors = plt.cm.tab20c(np.linspace(0, 1, len(hashtags)))
                    bars = ax4.barh(hashtags[::-1], hashtag_counts[::-1], color=colors, alpha=0.8)
                    ax4.set_title('热门话题标签（Top 10）', fontsize=14, fontweight='bold')
                    ax4.set_xlabel('使用次数', fontsize=12)

                    #在柱子右侧添加数值
                    for bar in bars:
                        width = bar.get_width()
                        ax4.text(width + 0.1, bar.get_y() + bar.get_height()/2.,
                                f'{int(width)}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(f'{self.viz_dir}/social_media_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            print("社交媒体数据可视化完成")

        except Exception as e:
            print(f"社交媒体数据可视化失败: {str(e)}")

    def save_analysis_results(self):
        """保存分析结果"""
        try:
            #保存分析结果到JSON文件
            results_path = os.path.join(self.results_dir, "analysis_results.json")

            #转换不可序列化的对象
            serializable_results = {}
            for key, value in self.analysis_results.items():
                serializable_results[key] = self._make_serializable(value)

            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False)

            print(f"分析结果已保存到: {results_path}")

            #保存处理后的数据
            if self.processed_data:
                processed_dir = os.path.join(self.results_dir, "processed_data")
                os.makedirs(processed_dir, exist_ok=True)

                for name, df in self.processed_data.items():
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        file_path = os.path.join(processed_dir, f"{name}.csv")
                        df.to_csv(file_path, index=False, encoding='utf-8')
                        print(f"保存处理后的数据: {file_path}")

        except Exception as e:
            print(f"保存分析结果失败: {str(e)}")

    def _make_serializable(self, obj):
        """将对象转换为可JSON序列化的格式"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        elif isinstance(obj, (pd.Timestamp, datetime)):
            return obj.isoformat()
        else:
            return obj

    def generate_analysis_report(self):
        """生成分析报告"""
        print("分析报告")


        try:
            report_path = os.path.join(self.results_dir, "analysis_report.txt")

            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("B站视频播放数据分析报告\n")

                #UP主数据分析结果
                if 'up_data_analysis' in self.analysis_results:
                    f.write("UP主数据分析结果\n")

                    up_results = self.analysis_results['up_data_analysis']

                    f.write(f"UP主总数: {up_results.get('basic_stats', {}).get('total_up', 'N/A')}\n")

                    if 'senior_up' in up_results.get('basic_stats', {}):
                        f.write(f"高级UP主数量: {up_results['basic_stats']['senior_up']}\n")

                    if 'gender_dist' in up_results.get('basic_stats', {}):
                        f.write(f"性别分布: {up_results['basic_stats']['gender_dist']}\n")

                    if 'fans_distribution' in up_results:
                        f.write(f"平均粉丝数: {up_results['fans_distribution'].get('mean', 0):.0f}\n")
                        f.write(f"粉丝中位数: {up_results['fans_distribution'].get('median', 0):.0f}\n")

                    if 'fans_level_dist' in up_results:
                        f.write(f"粉丝级别分布: {up_results['fans_level_dist']}\n")

                    if 'creator_type_dist' in up_results:
                        f.write(f"创作者类型分布: {up_results['creator_type_dist']}\n")

                    if 'sign_keywords' in up_results:
                        f.write(f"签名关键词Top10: {list(up_results['sign_keywords'].keys())[:10]}\n")

                    if 'senior_up_stats' in up_results:
                        f.write(f"高级UP主平均粉丝数: {up_results['senior_up_stats'].get('avg_fans', 0):.0f}\n")
                        if 'avg_archive' in up_results['senior_up_stats']:
                            f.write(f"高级UP主平均投稿数: {up_results['senior_up_stats']['avg_archive']:.0f}\n")

                    f.write("\n")

                # 视频数据分析结果
                if 'video_data_analysis' in self.analysis_results:
                    f.write("视频数据分析结果\n")
                    f.write("-"*40 + "\n")

                    video_results = self.analysis_results['video_data_analysis']

                    f.write(f"视频总数: {video_results.get('basic_stats', {}).get('total_videos', 'N/A')}\n")

                    if 'unique_authors' in video_results.get('basic_stats', {}):
                        f.write(f"作者数: {video_results['basic_stats']['unique_authors']}\n")

                    if 'unique_partitions' in video_results.get('basic_stats', {}):
                        f.write(f"分区数: {video_results['basic_stats']['unique_partitions']}\n")

                    if 'play_distribution' in video_results:
                        f.write(f"平均播放量: {video_results['play_distribution'].get('mean', 0):.0f}\n")
                        f.write(f"播放量中位数: {video_results['play_distribution'].get('median', 0):.0f}\n")

                    # 分区热度Top5
                    if 'partition_analysis' in video_results:
                        f.write("分区热度Top5（按总播放量）:\n")
                        partition_analysis = video_results['partition_analysis']

                        # 按总播放量排序
                        sorted_partitions = []
                        for partition, stats in partition_analysis.items():
                            # 查找总播放量
                            total_play_key = None
                            for key in ['总播放量', 'sum_播放量', '播放量_sum']:
                                if key in stats:
                                    total_play_key = key
                                    break

                            if total_play_key:
                                sorted_partitions.append((partition, stats[total_play_key]))

                        sorted_partitions.sort(key=lambda x: x[1], reverse=True)

                        for i, (partition, total_play) in enumerate(sorted_partitions[:5], 1):
                            f.write(f"   {i}. {partition}: {total_play:.0f} 播放\n")

                    # 热门视频特征
                    if 'top_videos_analysis' in video_results:
                        top_stats = video_results['top_videos_analysis']
                        f.write(f"热门视频（前10%）特征:\n")
                        f.write(f"   - 数量: {top_stats.get('count', 0)}\n")
                        f.write(f"   - 占比: {top_stats.get('percentage', 0):.1f}%\n")

                        if 'avg_play' in top_stats:
                            f.write(f"   - 平均播放量: {top_stats['avg_play']:.0f}\n")

                        if 'avg_danmaku_density' in top_stats:
                            f.write(f"   - 平均弹幕密度: {top_stats['avg_danmaku_density']:.2f}\n")

                        if 'avg_like_rate' in top_stats:
                            f.write(f"   - 平均点赞率: {top_stats['avg_like_rate']:.2f}%\n")

                        if 'avg_quality_score' in top_stats:
                            f.write(f"   - 平均质量评分: {top_stats['avg_quality_score']:.2f}\n")

                    if 'title_keywords' in video_results:
                        f.write(f"标题关键词Top10: {list(video_results['title_keywords'].keys())[:10]}\n")

                    if 'title_tags' in video_results:
                        f.write(f"标题标签Top5: {list(video_results['title_tags'].keys())[:5]}\n")

                    f.write("\n")

                #社交媒体数据分析结果
                if 'social_media_analysis' in self.analysis_results:
                    f.write("社交媒体数据分析结果\n")
                    f.write("-"*40 + "\n")

                    social_results = self.analysis_results['social_media_analysis']

                    if 'platform_dist' in social_results:
                        f.write(f"1. 平台分布: {social_results['platform_dist']}\n")

                    if 'bilibili_analysis' in social_results:
                        bili_stats = social_results['bilibili_analysis']
                        f.write(f"2. B站平台分析:\n")
                        f.write(f"   - B站内容总数: {bili_stats.get('total_posts', 0)}\n")

                        if 'avg_views' in bili_stats:
                            f.write(f"   - 平均观看量: {bili_stats['avg_views']:.0f}\n")

                        if 'avg_interaction_rate' in bili_stats:
                            f.write(f"   - 平均互动率: {bili_stats['avg_interaction_rate']:.2f}%\n")

                    if 'popular_hashtags' in social_results:
                        f.write(f"3. 热门话题标签Top10: {list(social_results['popular_hashtags'].keys())[:10]}\n")

                    f.write("\n")

                #总结与洞察
                f.write("主要发现\n")
                f.write("-"*40 + "\n")

                insights = []

                #视频数据洞察
                if 'video_data_analysis' in self.analysis_results:
                    video_results = self.analysis_results['video_data_analysis']

                    #找出最高互动的分区
                    if 'partition_analysis' in video_results:
                        partition_stats = video_results['partition_analysis']
                        if partition_stats:
                            #查找平均互动指数最高的分区
                            top_partition = None
                            top_interaction = -1

                            for partition, stats in partition_stats.items():
                                #查找互动指数
                                for key in ['平均互动指数', 'mean_互动指数', '互动指数_mean']:
                                    if key in stats:
                                        if stats[key] > top_interaction:
                                            top_interaction = stats[key]
                                            top_partition = partition
                                        break

                            if top_partition:
                                insights.append(f"互动指数最高的分区是 '{top_partition}'，平均互动指数为 {top_interaction:.2f}")

                    #热门视频特征
                    if 'top_videos_analysis' in video_results:
                        top_stats = video_results['top_videos_analysis']
                        if 'avg_like_rate' in top_stats and 'play_distribution' in video_results:
                            avg_like_rate = top_stats['avg_like_rate']
                            overall_avg_like = video_results['play_distribution']['mean']
                            insights.append(f"热门视频（前10%）的平均点赞率为 {avg_like_rate:.2f}%")

                #UP主数据洞察
                if 'up_data_analysis' in self.analysis_results:
                    up_results = self.analysis_results['up_data_analysis']

                    #UP主特征
                    if 'creator_type_dist' in up_results:
                        creator_dist = up_results['creator_type_dist']
                        if creator_dist:
                            most_common = max(creator_dist.items(), key=lambda x: x[1])
                            total_up = up_results.get('basic_stats', {}).get('total_up', 1)
                            percentage = most_common[1] / total_up * 100
                            insights.append(f"最常见的创作者类型是 '{most_common[0]}'，占总数的 {percentage:.1f}%")

                #社交媒体洞察
                if 'social_media_analysis' in self.analysis_results:
                    social_results = self.analysis_results['social_media_analysis']

                    #B站平台表现
                    if 'platform_dist' in social_results:
                        platform_dist = social_results['platform_dist']
                        if 'Bilibili' in platform_dist:
                            total_posts = sum(platform_dist.values())
                            bilibili_share = platform_dist['Bilibili'] / total_posts * 100 if total_posts > 0 else 0
                            insights.append(f"在所有社交媒体平台中，B站内容占比 {bilibili_share:.1f}%")

                #通用洞察
                if 'video_data_analysis' in self.analysis_results:
                    video_results = self.analysis_results['video_data_analysis']
                    if 'play_distribution' in video_results:
                        mean_play = video_results['play_distribution']['mean']
                        median_play = video_results['play_distribution']['median']

                        if mean_play > median_play * 1.5:
                            insights.append("播放量分布呈现右偏态，少数视频获得了极高的播放量")
                        else:
                            insights.append("播放量分布相对均匀")

                #写入
                if insights:
                    for i, insight in enumerate(insights, 1):
                        f.write(f"{insight}\n")
                else:
                    f.write("未能提取到显著特征。\n")

            print(f"分析报告：{report_path}")

        except Exception as e:
            print(f"生成分析报告失败: {str(e)}")


    def run_full_analysis(self):
        """运行完整的分析流程"""
        print("开始完整的数据分析流程")
        print("="*60)

        try:
            #检查是否已加载数据
            if not self.datasets:
                print("未加载数据")
                return

            #预处理数据
            self.processed_data = {}

            if 'up_data' in self.datasets and not self.datasets['up_data'].empty:
                print("\n预处理UP主数据")
                self.processed_data['up_data'] = self.preprocess_up_data(self.datasets['up_data'])

            if 'video_data' in self.datasets and not self.datasets['video_data'].empty:
                print("\n预处理视频数据")
                self.processed_data['video_data'] = self.preprocess_video_data(self.datasets['video_data'])

            if 'social_media_data' in self.datasets and not self.datasets['social_media_data'].empty:
                print("\n预处理社交媒体数据")
                social_data, bilibili_data = self.preprocess_social_media_data(self.datasets['social_media_data'])
                self.processed_data['social_media_data'] = social_data
                self.processed_data['bilibili_social_data'] = bilibili_data

            #分析数据
            self.analysis_results = {}

            if 'up_data' in self.processed_data:
                print("\n分析UP主数据")
                self.analysis_results['up_data_analysis'] = self.analyze_up_data(self.processed_data['up_data'])

            if 'video_data' in self.processed_data:
                print("\n分析视频数据")
                self.analysis_results['video_data_analysis'] = self.analyze_video_data(self.processed_data['video_data'])

            if 'social_media_data' in self.processed_data:
                print("\n分析社交媒体数据")
                self.analysis_results['social_media_analysis'] = self.analyze_social_media_data(
                    self.processed_data['social_media_data'],
                    self.processed_data.get('bilibili_social_data', pd.DataFrame())
                )

            #创建可视化
            print("\n创建可视化图表")
            self.create_visualizations()

            #保存分析结果
            print("\n保存分析结果")
            self.save_analysis_results()

            #生成分析报告
            print("\n分析报告")
            self.generate_analysis_report()


            #打印关键发现摘要
            self._print_key_findings()

        except Exception as e:
            print(f"数据分析流程出错: {str(e)}")
            import traceback
            traceback.print_exc()

    def _print_key_findings(self):
        """打印关键发现摘要"""
        print("\n摘要:")

        #视频数据关键发现
        if 'video_data_analysis' in self.analysis_results:
            video_results = self.analysis_results['video_data_analysis']

            #热门分区
            if 'partition_analysis' in video_results:
                partitions = video_results['partition_analysis']
                if partitions:
                    #查找总播放量最高的分区
                    top_partition = None
                    top_play = -1

                    for partition, stats in partitions.items():
                        #查找总播放量
                        for key in ['总播放量', 'sum_播放量', '播放量_sum']:
                            if key in stats:
                                if stats[key] > top_play:
                                    top_play = stats[key]
                                    top_partition = partition
                                break

                    if top_partition:
                        print(f"最热门分区: {top_partition} (总播放量: {top_play:.0f})")

        #UP主数据关键发现
        if 'up_data_analysis' in self.analysis_results:
            up_results = self.analysis_results['up_data_analysis']

            #UP主规模分布
            if 'fans_level_dist' in up_results:
                print(f"UP主粉丝级别分布: {up_results['fans_level_dist']}")

            #创作者类型
            if 'creator_type_dist' in up_results:
                if up_results['creator_type_dist']:
                    most_common_type = max(up_results['creator_type_dist'].items(), key=lambda x: x[1])
                    print(f"最常见的创作者类型: {most_common_type[0]} ({most_common_type[1]}人)")

        #社交媒体关键发现
        if 'social_media_analysis' in self.analysis_results:
            social_results = self.analysis_results['social_media_analysis']

            #平台分布
            if 'platform_dist' in social_results:
                if 'Bilibili' in social_results['platform_dist']:
                    bilibili_count = social_results['platform_dist']['Bilibili']
                    total = sum(social_results['platform_dist'].values())
                    print(f"B站内容在社交媒体中占比: {bilibili_count/total*100:.1f}%")






if __name__ == "__main__":
    #测试用
    print("数据分析模块")
    # 测试数据分析器
    #analyzer = test_analysis()
    from data_loader import DataLoader
    loader = DataLoader("./")
    datasets = loader.load_all_datasets()
    bilibili_social_data = loader.get_bilibili_only_social_data()
    analyzer = DataAnalyzer(loader)
    if analyzer.load_datasets_from_loader():
        print("数据已加载")
    else:
        print("加载失败，尝试直接加载")
        analyzer.load_datasets_directly(datasets)
    #分析流程
    analyzer.run_full_analysis()
    if analyzer.analysis_results:
        # 数据分析
        if 'video_data_analysis' in analyzer.analysis_results:
            video_results = analyzer.analysis_results['video_data_analysis']

            if 'basic_stats' in video_results:
                print(f"视频总数: {video_results['basic_stats'].get('total_videos', 'N/A')}")

            if 'play_distribution' in video_results:
                mean_play = video_results['play_distribution'].get('mean', 0)
                print(f"平均播放量: {mean_play:,.0f}")

            if 'partition_analysis' in video_results:
                partition_count = len(video_results['partition_analysis'])
                print(f"分析的分区数量: {partition_count}")

        if 'up_data_analysis' in analyzer.analysis_results:
            up_results = analyzer.analysis_results['up_data_analysis']

            if 'basic_stats' in up_results:
                print(f"UP主总数: {up_results['basic_stats'].get('total_up', 'N/A')}")

            if 'fans_distribution' in up_results:
                avg_fans = up_results['fans_distribution'].get('mean', 0)
                print(f"UP主平均粉丝数: {avg_fans:,.0f}")
    else:
        print("无分析结果")