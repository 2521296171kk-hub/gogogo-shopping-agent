"""独立复算已有召回结果：默认使用精确分数，也支持ranx；不重新检索。"""

import argparse
import hashlib
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path

# 原实现为顶层导入ranx；改为选用该后端时才导入，公式复核无需额外依赖。
# from ranx import Qrels, Run, evaluate


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "data/eval/runs/baseline_no_product_name")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/eval")
    parser.add_argument("--scorer", choices=["fraction", "ranx"], default="fraction")
    args = parser.parse_args()
    filename = "ranx_metrics.json" if args.scorer == "ranx" else "metrics_validation.json"
    output_path = args.run_dir / filename
    if output_path.exists():
        raise FileExistsError("复算结果已存在，禁止覆盖。请使用新的运行目录。")
    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    for filename, expected in summary["dataset_sha256"].items():
        if hashlib.sha256((args.eval_dir / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"评分题集与导出时不同：{filename}。")
    qrels_data = json.loads((args.eval_dir / "qrels.json").read_text(encoding="utf-8"))
    data = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    metrics = ["recall@5", "precision@5", "recall@8", "precision@8"]
    if args.scorer == "ranx":
        from ranx import Qrels, Run, evaluate
        qrels = Qrels(qrels_data)
        run = Run(data, name=summary["experiment"]) if data else Run(name=summary["experiment"])
        scores = {key: float(value) for key, value in evaluate(qrels, run, metrics, make_comparable=True).items()}
        backend_version = version("ranx")
    else:
        # 用逐题真实返回ID和Fraction独立复算，避免复用导出器的浮点评分函数。
        rows = [json.loads(line) for line in (args.run_dir / "retrieval_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {row["query_id"]: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != set(qrels_data):
            raise ValueError("逐题记录与固定题集不一致。")
        totals = {metric: Fraction(0) for metric in metrics}
        for qid, labels in qrels_data.items():
            gold = {cid for cid, grade in labels.items() if grade > 0}
            if not gold:
                raise ValueError(f"问题没有正例：{qid}")
            ids = [c["chunk_id"] for c in by_id[qid]["retrieved"]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"召回ID重复：{qid}")
            for k in (5, 8):
                hits = len(set(ids[:k]) & gold)
                totals[f"recall@{k}"] += Fraction(hits, len(gold))
                totals[f"precision@{k}"] += Fraction(hits, k)
        scores = {metric: float(total / len(qrels_data)) for metric, total in totals.items()}
        backend_version = "python_stdlib_Fraction"
    for metric in metrics:
        if abs(scores[metric] - summary["metrics"][metric]) > 1e-12:
            raise AssertionError(f"{args.scorer}与导出器评分不一致：{metric}")
    output = {"scorer": args.scorer, "version": backend_version, "metrics": scores,
        "matches_independent_calculation": True, "question_count": summary["question_count"]}
    # 原实现（保留用于回退）：
    # filename = "ranx_metrics.json" if args.scorer == "ranx" else "metrics_validation.json"
    # (args.run_dir / filename).write_bytes((json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    with output_path.open("xb") as file:
        file.write((json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
