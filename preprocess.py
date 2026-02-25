#!/usr/bin/env python3
"""
数据预处理流水线：加载数据 → 文本处理 → 构建向量数据库
"""

import sys
from pathlib import Path
from typing import Optional
import argparse

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.logging import get_logger
from src.data_loader import run as load_data
from src.text_processor import run as process_text
from src.vector_store import build_from_chunks

# 使用项目统一的日志模块
logger = get_logger(__name__)


class PreprocessPipeline:
    """数据预处理流水线"""

    def __init__(self, config: Optional[dict] = None):
        """
        初始化预处理流水线

        Args:
            config: 配置参数，可选
        """
        self.config = config or {}

    def run_data_loader(self) -> bool:
        """运行数据加载模块"""
        try:
            logger.info("开始数据加载...")
            load_data()
            logger.info("数据加载完成")
            return True
        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            return False

    def run_text_processor(self) -> bool:
        """运行文本处理模块"""
        try:
            logger.info("开始文本处理...")
            process_text()
            logger.info("文本处理完成")
            return True
        except Exception as e:
            logger.error(f"文本处理失败: {e}")
            return False

    def run_vector_store(self,
                         use_hnsw: bool = True,
                         clear_existing: bool = True) -> bool:
        """运行向量存储构建模块"""
        try:
            logger.info("开始构建向量数据库...")
            build_from_chunks(
                use_hnsw=use_hnsw,
                clear_existing=clear_existing
            )
            logger.info("向量数据库构建完成")
            return True
        except Exception as e:
            logger.error(f"向量数据库构建失败: {e}")
            return False

    def run_pipeline(self,
                     steps: list = None,
                     use_hnsw: bool = True,
                     clear_existing: bool = True) -> bool:
        """
        运行完整的预处理流水线

        Args:
            steps: 要执行的步骤列表，默认执行所有步骤
                 可选: ['data_loader', 'text_processor', 'vector_store']
            use_hnsw: 是否启用 HNSW 索引
            clear_existing: 是否清除已存在的向量数据库

        Returns:
            bool: 是否全部成功
        """
        if steps is None:
            steps = ['data_loader', 'text_processor', 'vector_store']

        step_functions = {
            'data_loader': self.run_data_loader,
            'text_processor': self.run_text_processor,
            'vector_store': lambda: self.run_vector_store(
                use_hnsw=use_hnsw,
                clear_existing=clear_existing
            )
        }

        logger.info(f"开始执行预处理流水线，步骤: {steps}")
        logger.info(f"HNSW 索引: {'启用' if use_hnsw else '禁用'}")
        logger.info(f"清除已有向量库: {'是' if clear_existing else '否'}")

        for step in steps:
            if step not in step_functions:
                logger.error(f"未知的步骤: {step}")
                return False

            logger.info(f"执行步骤: {step}")
            if not step_functions[step]():
                logger.error(f"步骤 {step} 执行失败，终止流水线")
                return False

        logger.info("预处理流水线全部执行完成！")
        return True


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='RAG 数据预处理流水线')

    parser.add_argument(
        '--steps',
        nargs='+',
        choices=['data_loader', 'text_processor', 'vector_store'],
        default=['data_loader', 'text_processor', 'vector_store'],
        help='指定要执行的步骤（默认执行全部）'
    )

    parser.add_argument(
        '--no-hnsw',
        action='store_true',
        help='禁用 HNSW 索引（使用默认索引）'
    )

    parser.add_argument(
        '--no-clear',
        action='store_true',
        help='不清除已存在的向量数据库（增量添加）'
    )

    parser.add_argument(
        '--config',
        type=str,
        help='配置文件路径'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 加载配置（如果有）
    config = {}
    if args.config:
        try:
            import json
            with open(args.config, 'r', encoding='utf-8') as f:
                config = json.load(f)
            logger.info(f"已加载配置文件: {args.config}")
        except Exception as e:
            logger.warning(f"配置文件加载失败: {e}")

    # 创建流水线并运行
    pipeline = PreprocessPipeline(config)

    success = pipeline.run_pipeline(
        steps=args.steps,
        use_hnsw=not args.no_hnsw,  # 如果指定了 --no-hnsw，则禁用
        clear_existing=not args.no_clear  # 如果指定了 --no-clear，则不清除
    )

    if success:
        logger.info("预处理流水线执行成功！")
        return 0
    else:
        logger.error("预处理流水线执行失败！")
        return 1


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logger.info("用户中断执行")
        sys.exit(130)
    except Exception as e:
        logger.error(f"预处理脚本发生未预期错误: {e}")
        sys.exit(1)
