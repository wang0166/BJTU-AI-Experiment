"""一次生成当前可完成的全部图表（缺 C/D 文件的 3 张不在列表内）。"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TASKS = [
    ("fig01_class_distribution", "FIG-01 八类总体分布与三集合分布"),
    ("fig02_vgg_curves", "FIG-02 VGG11-BN 训练/验证曲线"),
    ("fig03_resnet_curves", "FIG-03 ResNet18 训练/验证曲线"),
    ("fig04_valid_accuracy_compare", "FIG-04 两模型验证准确率对照"),
    ("fig05_model_comparison", "FIG-05 测试集模型对比与泛化落差"),
    ("fig06_seed_variance", "FIG-06 多种子均值±标准差"),
    ("fig07_resnet_sensitivity", "FIG-07 ResNet18 调参敏感性"),
    ("fig08_vgg_sensitivity", "FIG-08 VGG11-BN 调参敏感性"),
    ("fig09_confusion_matrix", "FIG-09 混淆矩阵"),
    ("fig10_per_class_metrics", "FIG-10 每类 Precision/Recall/F1"),
    ("fig11_efficiency", "FIG-11 效率对比"),
    ("fig14_leakage_comparison", "FIG-14 泄漏对比"),
]


def main() -> None:
    failed = []
    for module_name, title in TASKS:
        print(f"\n[{title}]")
        try:
            importlib.import_module(module_name).main()
        except Exception as error:  # 单图失败不阻断其余图
            failed.append((module_name, repr(error)))
            print(f"  FAILED: {error!r}")
    print("\n完成" if not failed else f"\n{len(failed)} 个失败：{failed}")


if __name__ == "__main__":
    main()
