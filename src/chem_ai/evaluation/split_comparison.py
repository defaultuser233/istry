import argparse
import json
from pathlib import Path

SPLIT_SOURCES = {
    "random": "data/splits/ord-full-v1",
    "scaffold": "data/splits/ord-full-scaffold-v1",
    "source": "data/splits/ord-full-source-v1",
    "temporal": "data/splits/ord-full-temporal-v1",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize_manifest(mode, directory):
    manifest = load_json(Path(directory) / "manifest.json")
    counts = {
        split: manifest.get("splits", {}).get(split, {}).get("count") for split in ("train", "validation", "test")
    }
    return {
        "mode": mode,
        "path": str(directory),
        "counts": counts,
        "strict_split_groups": manifest.get("strict_split_groups"),
        "source_group_leakage": manifest.get("source_group_leakage"),
        "scaffold_leakage": manifest.get("scaffold_leakage"),
        "temporal_policy": manifest.get("temporal_policy"),
        "grouping": manifest.get("grouping"),
        "revision": manifest.get("revision") or manifest.get("input_revision"),
        "cross_split_inputs_removed": manifest.get("cross_split_inputs_removed"),
        "manifest_file": str(Path(directory) / "manifest.json"),
    }


def summarize_experiment(experiment_dir):
    directory = Path(experiment_dir)
    metrics = load_json(directory / "metrics.json")
    report = load_json(directory / "report_test.json")
    run = load_json(directory / "run.json") if (directory / "run.json").exists() else {}
    report_metrics = report.get("metrics", {})
    return {
        "experiment": str(directory),
        "run_id": metrics.get("run_id"),
        "parameters": run.get("parameters"),
        "best_epoch": metrics.get("best_epoch"),
        "best_validation_loss": metrics.get("best_validation_loss"),
        "test_evaluation": metrics.get("test"),
        "report_test": {
            "count": report_metrics.get("top1", {}).get("point", {}).get("count"),
            "top1": report_metrics.get("top1"),
            "valid": report_metrics.get("valid"),
            "dataset_version": report.get("dataset_version"),
            "model_version": report.get("model_version"),
        },
    }


def build_comparison(split_root, experiment_root, model_metadata=None):
    splits = {}
    for mode, directory in SPLIT_SOURCES.items():
        path = Path(split_root) / Path(directory).name
        splits[mode] = summarize_manifest(mode, path)
    experiments = {}
    for mode in SPLIT_SOURCES:
        directory = Path(experiment_root) / f"split-comparison-{mode}"
        if (directory / "metrics.json").exists():
            experiments[mode] = summarize_experiment(directory)
    return {
        "report_version": "split-comparison-v1",
        "protocol": {
            "task": "product_prediction",
            "model": "ProductTransformer",
            "shared_budget": {
                "max_examples_per_split": 5000,
                "epochs": 3,
                "batch_size": 32,
                "width": 128,
                "layers": 2,
                "heads": 4,
                "seed": 42,
            },
            "model_metadata": model_metadata or {},
            "note": "The same small budget is used on each split type; low absolute accuracy reflects the small local budget.",
        },
        "splits": splits,
        "experiments": experiments,
    }


def render_markdown(report):
    lines = [
        "# 随机 / 骨架 / 来源 / 时间切分对照报告 v1",
        "",
        "固定模型与训练预算：字符级 SMILES `ProductTransformer`，每个 split 最多 5,000 条训练/验证/测试 reservoir 样本，"
        "3 轮、batch 32、width 128、layers 2、heads 4、seed 42，greedy 解码。"
        "产物预测绝对指标受小预算限制，此处主要用于比较不同切分下的泛化差距。",
        "",
        "## 切分构成",
        "",
        "| 切分 | train | validation | test | 分组/泄漏信息 |",
        "|---|---:|---:|---:|---|",
    ]
    for mode, split in report["splits"].items():
        counts = split["counts"]
        extra = []
        if split.get("strict_split_groups"):
            groups = split["strict_split_groups"]
            extra.append(
                "严格组数 train/validation/test = "
                f"{groups.get('train')}/{groups.get('validation')}/{groups.get('test')}"
            )
        if split.get("scaffold_leakage") is not None:
            extra.append(f"scaffold 泄漏 {split['scaffold_leakage']}")
        if split.get("source_group_leakage") is not None:
            extra.append(f"来源组重叠 {split['source_group_leakage']}")
        if split.get("temporal_policy"):
            policy = split["temporal_policy"]
            extra.append(
                f"test 年份 {policy['test_years']} / validation 年份 {policy['validation_years']} / 无年份入 train"
            )
        if split.get("cross_split_inputs_removed") is not None:
            extra.append(f"移除跨切分输入 {split['cross_split_inputs_removed']}")
        lines.append(
            f"| {mode} | {counts.get('train')} | {counts.get('validation')} | "
            f"{counts.get('test')} | {'；'.join(extra) if extra else '-'} |"
        )
    lines += [
        "",
        "## 同一预算下的产物预测对照",
        "",
        "| 切分 | 最佳验证损失 | 测试损失 | 测试有效率 (95% CI) | 测试 Top-1 (95% CI) | 报告样本数 |",
        "|---|---:|---:|---|---|---:|",
    ]
    for mode in SPLIT_SOURCES:
        experiment = report["experiments"].get(mode)
        if not experiment:
            lines.append(f"| {mode} | - | - | - | - | - |")
            continue
        test_eval = experiment.get("test_evaluation") or {}
        report_test = experiment["report_test"]
        valid = report_test["valid"]["point"]
        top1 = report_test["top1"]["point"]
        valid_ci = report_test["valid"]["intervals"].get("rate", [None, None])
        top1_ci = report_test["top1"]["intervals"].get("rate", [None, None])
        lines.append(
            f"| {mode} | {experiment['best_validation_loss']:.4f} | "
            f"{test_eval.get('loss', float('nan')):.4f} | "
            f"{valid['rate']:.3f} [{valid_ci[0]:.3f}, {valid_ci[1]:.3f}] | "
            f"{top1['rate']:.3f} [{top1_ci[0]:.3f}, {top1_ci[1]:.3f}] | "
            f"{report_test['count']} |"
            if valid_ci[0] is not None and top1_ci[0] is not None
            else f"| {mode} | {experiment['best_validation_loss']:.4f} | - | - | - | {report_test['count']} |"
        )
    lines += [
        "",
        "## 解释与边界",
        "",
        "- 随机切分只检验同分布拟合；骨架切分按产物 Murcko scaffold 分组；来源切分按 ORD dataset 与来源组连通组件分组；"
        "时间切分按 ORD 数据集名称年份把来源组整体划入 train/validation/test。",
        "- 随机切分按来源组与规范化输入隔离；scaffold 切分只保证 scaffold 互斥（manifest 记录来源组重叠 58,418）；"
        "source 与 temporal 切分记录来源组泄漏 0。source 切分 test 仅 173 条（1 个来源连通组），其指标抽样误差较大。",
        "- 对照实验使用相同的小训练预算，验证损失、测试损失和生成指标均来自统一切分与固定 seed；应结合样本量解读。",
        "- 时间切分把所有无年份来源组放入 train，因此测试集只覆盖 2015–2016 年有明确数据集名称年份的记录。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Build a split comparison report across random/scaffold/source/temporal splits"
    )
    parser.add_argument("--split-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--experiment-root", type=Path, default=Path("experiments"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/split_comparison_v1.json"))
    parser.add_argument("--output-md", type=Path, default=Path("reports/split_comparison_v1.md"))
    args = parser.parse_args()
    report = build_comparison(args.split_root, args.experiment_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "splits": list(report["splits"]),
                "experiments": list(report["experiments"]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
