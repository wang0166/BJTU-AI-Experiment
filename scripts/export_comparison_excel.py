"""Build the Pre comparison workbook for VGG11-BN and ResNet18."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments_paddle/experiment_registry.csv"
FINAL_TEST = ROOT / "experiments_paddle/final_test"
OUTPUT = ROOT / "docs/VGG11-BN与ResNet18_实验对比.xlsx"

FONT_NAME = "Microsoft YaHei"
TITLE_FONT = Font(name=FONT_NAME, size=16, bold=True, color="FFFFFF")
HEADER_FONT = Font(name=FONT_NAME, size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name=FONT_NAME, size=10)
BODY_BOLD_FONT = Font(name=FONT_NAME, size=10, bold=True)
NOTE_FONT = Font(name=FONT_NAME, size=10, color="1F3864")

TITLE_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FILL = PatternFill("solid", fgColor="2F75B5")
NOTE_FILL = PatternFill("solid", fgColor="DDEBF7")
BASELINE_FILL = PatternFill("solid", fgColor="FFF2CC")
FINAL_FILL = PatternFill("solid", fgColor="E2EFDA")
BEST_FILL = PatternFill("solid", fgColor="C6EFCE")

THIN = Side(style="thin", color="B4C6E7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

FINAL_IDS = {"d_r18_unweighted_ce", "vgg_t03_adamw"}
ORDER = [
    "resnet18_baseline",
    "r18_sgd_lr_010",
    "r18_sgd_lr_003",
    "r18_sgd_lr_001",
    "r18_adamw_lr_0001",
    "r18_width_32",
    "r18_three_stages",
    "r18_gelu",
    "r18_silu",
    "d_r18_no_augmentation",
    "d_r18_unweighted_ce",
    "vgg_baseline",
    "vgg_t01_lr_010",
    "vgg_t02_lr_001",
    "vgg_t03_adamw",
    "vgg_t04_label_smoothing",
    "vgg_t05_unweighted_ce",
]

CONFIG_TEXT = {
    "resnet18_baseline": "基线",
    "r18_sgd_lr_010": "学习率 0.05→0.10",
    "r18_sgd_lr_003": "学习率 0.05→0.03",
    "r18_sgd_lr_001": "学习率 0.05→0.01",
    "r18_adamw_lr_0001": "优化器+学习率：SGD 0.05→AdamW 0.001",
    "r18_width_32": "基础宽度 64→32",
    "r18_three_stages": "残差阶段 4→3",
    "r18_gelu": "激活函数 ReLU→GELU",
    "r18_silu": "激活函数 ReLU→SiLU",
    "d_r18_no_augmentation": "关闭训练增强",
    "d_r18_unweighted_ce": "损失：加权交叉熵→普通交叉熵",
    "vgg_baseline": "基线",
    "vgg_t01_lr_010": "学习率 0.05→0.10",
    "vgg_t02_lr_001": "学习率 0.05→0.01",
    "vgg_t03_adamw": "优化器+学习率：SGD 0.05→AdamW 0.001",
    "vgg_t04_label_smoothing": "加权交叉熵 + Label Smoothing 0.1",
    "vgg_t05_unweighted_ce": "损失：加权交叉熵→普通交叉熵",
}

NOTES = {
    "r18_adamw_lr_0001": "组合变量：优化器与学习率同时改变",
    "d_r18_no_augmentation": "对照：损失仍为加权交叉熵",
    "d_r18_unweighted_ce": "最终配置（按验证 Macro-F1 选型）；仅改变损失函数",
    "vgg_t03_adamw": "最终配置（按验证 Macro-F1 选型）；组合变量：优化器与学习率同时改变",
    "vgg_t04_label_smoothing": "加权交叉熵 + 标签平滑 0.1",
    "vgg_t05_unweighted_ce": "仅改变类别加权策略",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_name(config: dict) -> str:
    return "VGG11-BN" if config["model"]["model_name"] == "vgg11_bn" else "ResNet18"


def network_text(config: dict) -> str:
    model = config["model"]
    if model["model_name"] == "vgg11_bn":
        return "VGG11-BN（GAP 头，Dropout=0.5）"
    changes: list[str] = []
    if model.get("base_width", 64) != 64:
        changes.append(f"宽度 {model['base_width']}")
    if model.get("stage_count", 4) != 4:
        changes.append(f"{model['stage_count']} 阶段")
    activation = model.get("activation", "relu")
    if activation != "relu":
        changes.append(activation.upper())
    if not changes:
        return "ResNet18（标准：宽度 64 / 4 阶段 / ReLU）"
    return "ResNet18（" + " / ".join(changes) + "）"


def loss_text(config: dict) -> str:
    if config["imbalance_strategy"] == "inverse_frequency_weighted_cross_entropy":
        return "逆频率加权交叉熵"
    return "普通交叉熵"


def optimizer_text(config: dict) -> tuple[str, str, float]:
    optimizer = config["optimizer"]
    if optimizer["name"] == "sgd":
        return "SGD", f"momentum={optimizer['momentum']:.1f}", optimizer["lr"]
    betas = optimizer["betas"]
    return "AdamW", f"β1={betas[0]}, β2={betas[1]}", optimizer["lr"]


def load_experiments() -> list[dict]:
    registry = {
        row["experiment_id"]: row
        for row in csv.DictReader(REGISTRY.open(encoding="utf-8"))
    }
    experiments: list[dict] = []
    for experiment_id in ORDER:
        row = registry[experiment_id]
        directory = ROOT / "experiments_paddle" / experiment_id
        config = read_json(directory / "config.json")
        validation = read_json(directory / "best_validation.json")
        precision = statistics.mean(item["precision"] for item in validation["per_class"])
        recall = statistics.mean(item["recall"] for item in validation["per_class"])
        optimizer, optimizer_args, learning_rate = optimizer_text(config)
        accuracy = float(row["validation_accuracy"])
        experiments.append({
            "experiment_id": experiment_id,
            "model": model_name(config),
            "kind": "受控调参" if int(row["counts_toward_15"]) else "基线",
            "config": CONFIG_TEXT[experiment_id],
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "optimizer_args": optimizer_args,
            "weight_decay": float(config["optimizer"]["weight_decay"]),
            "loss": loss_text(config),
            "label_smoothing": float(config.get("label_smoothing", 0.0)),
            "network": network_text(config),
            "augmentation": "有" if config.get("augmentation") else "无",
            "seed": int(row["seed"]),
            "accuracy": accuracy * 100,
            "error_rate": (1 - accuracy) * 100,
            "precision": precision,
            "recall": recall,
            "macro_f1": float(row["validation_macro_f1"]),
            "best_epoch": int(row["best_epoch"]),
            "training_minutes": float(row["training_seconds"]) / 60,
            "peak_memory": float(row["peak_gpu_memory_mib"]),
            "parameters": int(row["parameter_count"]),
            "final": "是" if experiment_id in FINAL_IDS else "否",
            "counts_toward_15": "是" if int(row["counts_toward_15"]) else "否",
            "note": NOTES.get(experiment_id, ""),
            "config_path": config,
        })
    return experiments


def style_title(ws, text: str, columns: int) -> None:
    for column in range(1, columns + 1):
        ws.cell(row=1, column=column).fill = TITLE_FILL
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=columns)
    cell = ws.cell(row=1, column=1, value=text)
    cell.font = TITLE_FONT
    cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 32


def style_note(ws, row: int, text: str, columns: int) -> None:
    for column in range(1, columns + 1):
        ws.cell(row=row, column=column).fill = NOTE_FILL
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=columns)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = NOTE_FONT
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
    ws.row_dimensions[row].height = 32


def write_header(ws, row: int, headers: list[str]) -> None:
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=column, value=value)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 42


def write_row(
    ws,
    row: int,
    values: list,
    *,
    alignments: list[str],
    number_formats: list[str | None],
    fill: PatternFill | None = None,
    bold: bool = False,
) -> None:
    for column, value in enumerate(values, start=1):
        cell = ws.cell(row=row, column=column, value=value)
        cell.font = BODY_BOLD_FONT if bold else BODY_FONT
        cell.border = BORDER
        cell.alignment = Alignment(
            horizontal=alignments[column - 1],
            vertical="center",
            wrap_text=True,
        )
        if number_formats[column - 1]:
            cell.number_format = number_formats[column - 1]
        if fill is not None:
            cell.fill = fill


def set_widths(ws, widths: list[float]) -> None:
    for column, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(column)].width = width


def configure_sheet(ws, *, freeze: str, filter_range: str, title_rows: str) -> None:
    ws.freeze_panes = freeze
    ws.auto_filter.ref = filter_range
    ws.print_title_rows = title_rows
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def main() -> None:
    experiments = load_experiments()
    by_id = {item["experiment_id"]: item for item in experiments}

    workbook = Workbook()
    workbook.properties.title = "VGG11-BN 与 ResNet18 实验对比"
    workbook.properties.subject = "《人工智能基础》项目 Pre 答辩材料"
    workbook.properties.creator = "刘毅 等"

    # Sheet 1: final model comparison
    final_ws = workbook.active
    final_ws.title = "最终模型对比"
    final_ws.sheet_properties.tabColor = "70AD47"
    final_headers = [
        "模型", "最终配置（实验编号）", "优化器", "学习率", "损失设置",
        "验证 Accuracy (%)", "验证 Macro-F1", "测试 Accuracy (%)", "测试 Error-rate (%)",
        "测试 Macro-Precision", "测试 Macro-Recall", "测试 Macro-F1",
        "测试样本数", "测试来源组", "最佳 epoch", "训练耗时 (min)",
        "训练峰值显存 (MiB)", "参数量", "单图推理 (ms, FP32)",
    ]
    style_title(final_ws, "VGG11-BN 与 ResNet18：最终模型测试对比", len(final_headers))
    style_note(
        final_ws, 2,
        "冻结测试集 1,370 张、12 个来源组，配置冻结后单次评估；P/R/F1 为 8 类宏平均。验证指标来自各模型验证集最佳检查点。",
        len(final_headers),
    )
    style_note(
        final_ws, 3,
        "核心结论：ResNet18 测试 Accuracy 更高（82.48% 对 82.12%）；VGG11-BN 的 Macro-Recall（0.8266 对 0.6943）与 Macro-F1（0.7506 对 0.7074）更高。",
        len(final_headers),
    )
    style_note(
        final_ws, 4,
        "开销：ResNet18 训练更快、峰值显存更低；VGG11-BN 参数量更少、单图推理更快。绿色加粗为同指标较优值。",
        len(final_headers),
    )
    write_header(final_ws, 5, final_headers)
    final_alignments = [
        "left", "left", "center", "center", "left",
        "right", "right", "right", "right", "right", "right", "right",
        "right", "center", "center", "right", "right", "right", "right",
    ]
    final_formats = [
        None, None, None, "0.000", None,
        "0.00", "0.0000", "0.00", "0.00", "0.0000", "0.0000", "0.0000",
        "#,##0", "0", "0", "0.00", "0.0", "#,##0", "0.00",
    ]
    final_rows = [
        ("ResNet18", "d_r18_unweighted_ce", "resnet18"),
        ("VGG11-BN", "vgg_t03_adamw", "vgg11_bn"),
    ]
    final_data_rows: list[int] = []
    for offset, (display_name, experiment_id, test_key) in enumerate(final_rows):
        item = by_id[experiment_id]
        test = read_json(FINAL_TEST / test_key / "test_result.json")
        test_precision = statistics.mean(x["precision"] for x in test["per_class"])
        test_recall = statistics.mean(x["recall"] for x in test["per_class"])
        row = 6 + offset
        final_data_rows.append(row)
        write_row(
            final_ws,
            row,
            [
                display_name, experiment_id, item["optimizer"], item["learning_rate"], item["loss"],
                item["accuracy"], item["macro_f1"], test["accuracy"] * 100,
                (1 - test["accuracy"]) * 100, test_precision, test_recall, test["macro_f1"],
                sum(x["support"] for x in test["per_class"]), 12, item["best_epoch"],
                item["training_minutes"], item["peak_memory"], item["parameters"],
                test["latency"]["mean_ms"],
            ],
            alignments=final_alignments,
            number_formats=final_formats,
            fill=FINAL_FILL,
        )
    # Mark the better value in each directly comparable metric column.
    for column, better in {
        6: max, 7: max, 8: max, 9: min, 10: max, 11: max, 12: max,
        16: min, 17: min, 18: min, 19: min,
    }.items():
        values = [final_ws.cell(row=row, column=column).value for row in final_data_rows]
        best = better(values)
        for row in final_data_rows:
            cell = final_ws.cell(row=row, column=column)
            if cell.value == best:
                cell.fill = BEST_FILL
                cell.font = BODY_BOLD_FONT
    set_widths(final_ws, [12, 27, 10, 9, 23, 14, 14, 14, 14, 17, 17, 14, 12, 11, 10, 14, 18, 14, 16])
    configure_sheet(final_ws, freeze="A6", filter_range="A5:S7", title_rows="5:5")

    # Sheet 2: all 17 validation runs
    runs_ws = workbook.create_sheet("验证集17组")
    runs_ws.sheet_properties.tabColor = "2F75B5"
    runs_headers = [
        "实验编号", "模型", "类型", "配置/改动", "优化器", "学习率", "优化器参数",
        "权重衰减", "损失设置", "标签平滑", "网络结构", "训练增强", "随机种子",
        "验证 Accuracy (%)", "验证 Error-rate (%)", "验证 Macro-Precision",
        "验证 Macro-Recall", "验证 Macro-F1", "最佳 epoch", "训练耗时 (min)",
        "训练峰值显存 (MiB)", "参数量", "最终配置", "计入 15 组调参", "备注",
    ]
    style_title(runs_ws, "VGG11-BN 与 ResNet18：17 组验证实验", len(runs_headers))
    style_note(
        runs_ws, 2,
        "模型范围：VGG11-BN、ResNet18 两个主模型 + 4 个 ResNet18 结构变体；17 组 = 2 组基线 + 15 组受控调参。",
        len(runs_headers),
    )
    style_note(
        runs_ws, 3,
        "通用设置：batch size 64；最多 60 epoch；warmup 3；早停耐心 10；按验证 Macro-F1 选型；AMP O1；输入 3×224×224；weight decay 5×10^-4。",
        len(runs_headers),
    )
    style_note(
        runs_ws, 4,
        "底色：黄色=基线；绿色=各模型最终配置。验证集 Precision/Recall/F1 为 8 类宏平均。",
        len(runs_headers),
    )
    write_header(runs_ws, 5, runs_headers)
    runs_alignments = [
        "left", "center", "center", "left", "center", "center", "left",
        "center", "left", "center", "left", "center", "center",
        "right", "right", "right", "right", "right", "center",
        "right", "right", "right", "center", "center", "left",
    ]
    runs_formats = [
        None, None, None, None, None, "0.000", None,
        "0.0000", None, "0.0", None, None, "0",
        "0.00", "0.00", "0.0000", "0.0000", "0.0000", "0",
        "0.00", "0.0", "#,##0", None, None, None,
    ]
    for offset, item in enumerate(experiments):
        row = 6 + offset
        if item["final"] == "是":
            fill = FINAL_FILL
        elif item["kind"] == "基线":
            fill = BASELINE_FILL
        else:
            fill = None
        write_row(
            runs_ws,
            row,
            [
                item["experiment_id"], item["model"], item["kind"], item["config"],
                item["optimizer"], item["learning_rate"], item["optimizer_args"],
                item["weight_decay"], item["loss"], item["label_smoothing"], item["network"],
                item["augmentation"], item["seed"], item["accuracy"], item["error_rate"],
                item["precision"], item["recall"], item["macro_f1"], item["best_epoch"],
                item["training_minutes"], item["peak_memory"], item["parameters"],
                item["final"], item["counts_toward_15"], item["note"],
            ],
            alignments=runs_alignments,
            number_formats=runs_formats,
            fill=fill,
            bold=item["final"] == "是",
        )
    set_widths(runs_ws, [
        24, 11, 10, 30, 10, 9, 21, 11, 23, 10, 34, 11, 11,
        14, 15, 18, 17, 14, 10, 14, 18, 14, 11, 14, 40,
    ])
    configure_sheet(runs_ws, freeze="C6", filter_range="A5:Y22", title_rows="5:5")

    # Sheet 3: test set per-class metrics
    class_ws = workbook.create_sheet("测试集逐类")
    class_ws.sheet_properties.tabColor = "7030A0"
    class_headers = [
        "类别", "测试样本数", "ResNet18 Precision", "ResNet18 Recall", "ResNet18 F1",
        "VGG11-BN Precision", "VGG11-BN Recall", "VGG11-BN F1",
    ]
    style_title(class_ws, "VGG11-BN 与 ResNet18：测试集逐类指标", len(class_headers))
    style_note(
        class_ws, 2,
        "冻结测试集；数值为逐类指标，最后一行为 8 类 Macro 平均。",
        len(class_headers),
    )
    write_header(class_ws, 3, class_headers)
    class_alignments = ["left", "right"] + ["right"] * 6
    class_formats = [None, "#,##0"] + ["0.000"] * 6
    test_results = {
        "resnet18": read_json(FINAL_TEST / "resnet18/test_result.json"),
        "vgg11_bn": read_json(FINAL_TEST / "vgg11_bn/test_result.json"),
    }
    per_class = {
        key: {item["class_name"]: item for item in result["per_class"]}
        for key, result in test_results.items()
    }
    class_names = [item["class_name"] for item in test_results["resnet18"]["per_class"]]
    for offset, name in enumerate(class_names):
        row = 4 + offset
        resnet = per_class["resnet18"][name]
        vgg = per_class["vgg11_bn"][name]
        write_row(
            class_ws,
            row,
            [
                name, resnet["support"],
                resnet["precision"], resnet["recall"], resnet["f1"],
                vgg["precision"], vgg["recall"], vgg["f1"],
            ],
            alignments=class_alignments,
            number_formats=class_formats,
        )
    macro_row = 4 + len(class_names)
    resnet_macro = test_results["resnet18"]
    vgg_macro = test_results["vgg11_bn"]
    write_row(
        class_ws,
        macro_row,
        [
            "Macro 平均", sum(x["support"] for x in resnet_macro["per_class"]),
            statistics.mean(x["precision"] for x in resnet_macro["per_class"]),
            statistics.mean(x["recall"] for x in resnet_macro["per_class"]),
            resnet_macro["macro_f1"],
            statistics.mean(x["precision"] for x in vgg_macro["per_class"]),
            statistics.mean(x["recall"] for x in vgg_macro["per_class"]),
            vgg_macro["macro_f1"],
        ],
        alignments=class_alignments,
        number_formats=class_formats,
        fill=FINAL_FILL,
        bold=True,
    )
    set_widths(class_ws, [16, 12, 18, 18, 14, 18, 18, 14])
    configure_sheet(class_ws, freeze="A4", filter_range="A3:H12", title_rows="3:3")

    # Sheet 4: notes and methodology
    notes_ws = workbook.create_sheet("说明")
    notes_ws.sheet_properties.tabColor = "7F7F7F"
    style_title(notes_ws, "说明与数据口径", 2)
    style_note(
        notes_ws, 2,
        f"用途：Pre 答辩与组内核对；生成日期：{date.today().isoformat()}。",
        2,
    )
    write_header(notes_ws, 4, ["项目", "内容"])
    note_rows = [
        ("模型范围", "2 个主模型（VGG11-BN、ResNet18）+ 4 个 ResNet18 结构变体；17 组 = 2 基线 + 15 组受控调参；另有每模型 3 个随机种子的复验，未在本工作簿展开。"),
        ("数据来源（验证）", "experiments_paddle/experiment_registry.csv；各实验目录的 best_validation.json。"),
        ("数据来源（测试）", "experiments_paddle/final_test/{resnet18,vgg11_bn}/test_result.json。"),
        ("指标定义", "Accuracy = 正确样本数 / 总样本数；Error-rate = 1 - Accuracy；Precision、Recall、F1 为逐类计算后对 8 类取算术平均（Macro）。"),
        ("选型与测试", "验证集按 Macro-F1 选型；测试集在配置冻结后单次评估，不用测试集调整超参数。"),
        ("数据划分", "9,134 张 224×224 裁剪图；训练/验证/测试 = 6,319/1,445/1,370；81 个来源组按 57/12/12 互斥划分。"),
        ("通用训练设置", "输入 3×224×224；batch size 64；最多 60 epoch；warmup 3；早停耐心 10；AMP O1；weight decay 5×10^-4；SGD momentum 0.9；AdamW β1=0.9、β2=0.999。"),
        ("最终配置", "ResNet18：d_r18_unweighted_ce（SGD 0.05 + 普通交叉熵）；VGG11-BN：vgg_t03_adamw（AdamW 0.001 + 加权交叉熵）。"),
        ("显示精度", "Accuracy/Error-rate 保留 2 位小数；Macro-Precision/Recall/F1 保留 4 位小数（逐类表保留 3 位）；Excel 中保留原值，仅改变显示格式。"),
        ("报告对应", "docs/report/专题研究报告_木材表面缺陷八分类.docx（表 4—6、图 1—4）。"),
        ("生成脚本", "scripts/export_comparison_excel.py。"),
        ("材料性质", "本工作簿是 Pre 准备材料，不替代教师要求的 Word 报告；报告提交命名与封面信息仍按教师要求执行。"),
    ]
    note_alignments = ["left", "left"]
    note_formats = [None, None]
    for offset, (label, value) in enumerate(note_rows, start=5):
        write_row(
            notes_ws,
            offset,
            [label, value],
            alignments=note_alignments,
            number_formats=note_formats,
        )
        notes_ws.row_dimensions[offset].height = 38
    set_widths(notes_ws, [20, 120])
    configure_sheet(notes_ws, freeze="A5", filter_range="A4:B16", title_rows="4:4")

    workbook.active = 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
