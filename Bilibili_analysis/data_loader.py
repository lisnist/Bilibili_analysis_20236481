import pandas as pd
import numpy as np
import warnings
import os
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
import json

warnings.filterwarnings('ignore')


@dataclass
class DatasetInfo:
    """数据集信息类"""
    name: str
    shape: Tuple[int, int]
    columns: list
    missing_values: Dict[str, int]
    dtypes: Dict[str, str]
    description: str


class DataLoader:
    """
    数据加载器
    """

    def __init__(self, base_path: str = "./"):

        self.base_path = base_path
        self.datasets = {}
        self.dataset_info = {}

    def load_bilibili_up_data(self, file_name: str = "bilibili-10k.csv") -> pd.DataFrame:

        try:
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']

            for encoding in encodings:
                try:
                    df = pd.read_csv(os.path.join(self.base_path, file_name), encoding=encoding)
                    print(f"以 {encoding} 编码加载 {file_name}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                #错误处理
                df = pd.read_csv(os.path.join(self.base_path, file_name), encoding='utf-8', errors='replace')
                print(f"错误处理加载-{file_name}")

            #存储数据集
            self.datasets['up_data'] = df

            #计算并存储数据集信息
            self._store_dataset_info(df, 'up_data', 'B站UP主信息数据集')

            return df

        except FileNotFoundError:
            print(f"Error: 未找到文件 {file_name}")
            return pd.DataFrame()
        except Exception as e:
            print(f"加载 {file_name} : {str(e)}")
            return pd.DataFrame()

    def load_bilibili_video_data(self, file_name: str = "BiliBili_data.csv") -> pd.DataFrame:

        try:
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']

            for encoding in encodings:
                try:
                    df = pd.read_csv(os.path.join(self.base_path, file_name), encoding=encoding)
                    print(f"以 {encoding} 编码加载 {file_name}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                #错误处理
                df = pd.read_csv(os.path.join(self.base_path, file_name), encoding='utf-8', errors='replace')
                print(f"错误处理加载 {file_name}")

            #存储数据集
            self.datasets['video_data'] = df

            #计算并存储数据集信息
            self._store_dataset_info(df, 'video_data', 'B站视频播放数据')

            return df

        except FileNotFoundError:
            print(f"Error: 未找到文件 {file_name}")
            return pd.DataFrame()
        except Exception as e:
            print(f"加载 {file_name} : {str(e)}")
            return pd.DataFrame()

    def load_social_media_data(self, file_name: str = "social_media_dataset.csv") -> pd.DataFrame:

        try:
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']

            for encoding in encodings:
                try:
                    df = pd.read_csv(os.path.join(self.base_path, file_name), encoding=encoding)
                    print(f"以 {encoding} 编码加载 {file_name}")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                #错误处理
                df = pd.read_csv(os.path.join(self.base_path, file_name), encoding='utf-8', errors='replace')
                print(f"错误处理加载 {file_name}")

            #存储数据集
            self.datasets['social_media_data'] = df

            #计算并存储数据集信息
            self._store_dataset_info(df, 'social_media_data', '社交媒体数据')

            return df

        except FileNotFoundError:
            print(f"Error: 未找到文件 {file_name}")
            return pd.DataFrame()
        except Exception as e:
            print(f"加载 {file_name} : {str(e)}")
            return pd.DataFrame()

    def _store_dataset_info(self, df: pd.DataFrame, key: str, description: str) -> None:
        """
        存储数据集的信息
        """
        #计算缺失值数量
        missing_values = {col: int(df[col].isnull().sum()) for col in df.columns}

        #获取数据类型
        dtypes = {col: str(df[col].dtype) for col in df.columns}

        #创建数据集信息对象
        info = DatasetInfo(
            name=key,
            shape=df.shape,
            columns=list(df.columns),
            missing_values=missing_values,
            dtypes=dtypes,
            description=description
        )

        self.dataset_info[key] = info

    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        加载所有数据集
        Returns:
        --------
        Dict[str, pd.DataFrame]
            包含所有数据集的字典
        """
        print("加载数据集")

        #加载UP主数据
        self.load_bilibili_up_data()

        #加载视频数据
        self.load_bilibili_video_data()

        #加载媒体数据
        self.load_social_media_data()

        print("数据集加载完成!")

        return self.datasets

    def get_dataset_summary(self) -> Dict[str, Dict[str, Any]]:
        """
        获取所有数据集的摘要信息
        Returns:
        --------
        Dict[str, Dict[str, Any]]
            数据集摘要信息
        """
        summary = {}

        for key, info in self.dataset_info.items():
            summary[key] = {
                'description': info.description,
                'shape': info.shape,
                'num_rows': info.shape[0],
                'num_cols': info.shape[1],
                'missing_values_total': sum(info.missing_values.values()),
                'columns': info.columns,
                'missing_values_by_column': info.missing_values,
                'dtypes': info.dtypes
            }

        return summary

    def display_dataset_info(self) -> None:
        """显示所有数据集的详细信息"""
        print("数据集详细信息")

        for i, (key, info) in enumerate(self.dataset_info.items(), 1):
            print(f"\n{i}. {info.description} ({key})")
            print(f"   形状: {info.shape[0]} 行 × {info.shape[1]} 列")
            print(f"   总缺失值数量: {sum(info.missing_values.values())}")
            print(f"   列名: {', '.join(info.columns)}")

            #显示每列的缺失值和数据类型
            print(f"\n   各列详情:")
            for col in info.columns:
                missing = info.missing_values[col]
                dtype = info.dtypes[col]
                missing_percent = (missing / info.shape[0]) * 100 if info.shape[0] > 0 else 0
                print(f"     - {col}: {dtype}, 缺失值: {missing} ({missing_percent:.2f}%)")

    def get_bilibili_only_social_data(self) -> pd.DataFrame:
        """
        从社交媒体数据中筛选出B站平台的数据
        Returns:
        --------
        pd.DataFrame
            仅包含B站平台的社交媒体数据
        """
        if 'social_media_data' not in self.datasets:
            print("社交媒体数据尚未加载")
            return pd.DataFrame()

        df = self.datasets['social_media_data']

        #筛选B站平台数据
        bilibili_data = df[df['platform'] == 'Bilibili'].copy()

        #存储筛选后的数据
        self.datasets['bilibili_social_data'] = bilibili_data

        #更新数据集信息
        self._store_dataset_info(bilibili_data, 'bilibili_social_data', 'B站平台社交媒体数据')

        print(f"从社交媒体数据中筛选出 {len(bilibili_data)} 条B站数据")

        return bilibili_data

    def save_datasets_to_disk(self, output_dir: str = "./processed_data") -> None:
        """
        将加载的数据集保存到磁盘（为后续处理做准备）
        Parameters:
        -----------
        output_dir : str, default "./processed_data"
            输出目录
        """
        #输出目录
        os.makedirs(output_dir, exist_ok=True)

        #每个数据集
        for key, df in self.datasets.items():
            output_path = os.path.join(output_dir, f"{key}.csv")
            df.to_csv(output_path, index=False, encoding='utf-8')
            print(f"已保存 {key} 到 {output_path}")

        #保存数据集信息
        info_path = os.path.join(output_dir, "dataset_info.json")
        summary = self.get_dataset_summary()

        #转换不可JSON序列化的对象
        serializable_summary = {}
        for key, data in summary.items():
            serializable_summary[key] = {}
            for sub_key, value in data.items():
                if isinstance(value, (np.integer, np.int64)):
                    serializable_summary[key][sub_key] = int(value)
                elif isinstance(value, (np.floating, np.float64)):
                    serializable_summary[key][sub_key] = float(value)
                elif isinstance(value, np.ndarray):
                    serializable_summary[key][sub_key] = value.tolist()
                else:
                    serializable_summary[key][sub_key] = value

        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_summary, f, indent=2, ensure_ascii=False)


def test_data_loader():
    """测试数据加载器"""
    print("测试数据加载器...")

    #创建数据加载器实例
    loader = DataLoader()

    #加载所有数据集
    datasets = loader.load_all_datasets()

    #显示数据集信息
    loader.display_dataset_info()

    #获取数据集摘要
    summary = loader.get_dataset_summary()

    #筛选B站社交媒体数据
    bilibili_social_data = loader.get_bilibili_only_social_data()

    #保存数据集到磁盘
    loader.save_datasets_to_disk()

    return loader, datasets


if __name__ == "__main__":
    #测试
    print("数据加载模块")

    #测试数据加载器
    loader, datasets = test_data_loader()

    #显示加载的数据集键名
    print(f"\n已加载的数据集键名: {list(datasets.keys())}")

    #显示每个数据集的前几行
    for key, df in datasets.items():
        if not df.empty:
            print(f"\n{key} 数据集前5行:")
            print(df.head(5))
            print(f"{key} 数据形状: {df.shape}")