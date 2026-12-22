"""用已有真实召回结果生成 A/B 对比；仅用标准库，不检索、不覆盖结果。"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path

from data.scripts.evaluate_retrieval import (
    METRICS, ROOT, macro_scores, read_json, read_jsonl, score_at_k, sha256,
    validate_comparison_conditions,
)


TOLERANCE = 1e-12
OUTPUT_NAMES = ("report.md", "comparison.json", "comparison_per_query.csv")


def assert_metrics_match(expected: dict, actual: dict, label: str):
    for metric in METRICS:
        if metric not in expected or metric not in actual:
            raise ValueError(f"{label}缺少指标：{metric}。")
        values = (expected[metric], actual[metric])
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in values):
            raise ValueError(f"{label}指标不是有效数值：{metric}。")
        if not math.isclose(*values, rel_tol=0, abs_tol=TOLERANCE):
            raise ValueError(f"{label}指标不一致：{metric}。")


def index_rows(rows: list[dict], expected_count: int, label: str) -> dict:
    if not rows or len(rows) != expected_count:
        raise ValueError(f"{label}逐题数量与summary不一致。")
    result = {}
    for row in rows:
        qid = row.get("query_id")
        if not isinstance(qid, str) or not qid or qid in result:
            raise ValueError(f"{label}问题ID缺失或重复。")
        result[qid] = row
    return result


def checked_row_metrics(row: dict, label: str) -> dict:
    gold = row["relevant_chunk_ids"]
    if not gold or len(gold) != len(set(gold)):
        raise ValueError(f"{label}相关片段为空或重复。")
    retrieved = row["retrieved"]
    if row.get("error") is None and len(retrieved) != 8:
        raise ValueError(f"{label}成功查询没有8条候选。")
    if row.get("error") is not None and retrieved:
        raise ValueError(f"{label}失败查询不应保留候选。")
    for rank, item in enumerate(retrieved, 1):
        if item.get("rank") != rank:
            raise ValueError(f"{label}候选顺序与rank不一致。")
        if "is_relevant" in item and item["is_relevant"] != (item["chunk_id"] in gold):
            raise ValueError(f"{label}候选相关标志与gold不一致。")
    ids = [item["chunk_id"] for item in retrieved]
    metrics = {**score_at_k(ids, gold, 5), **score_at_k(ids, gold, 8)}
    assert_metrics_match(metrics, row["metrics"], label)
    return metrics


def metric_comparison(a: dict, b: dict) -> dict:
    return {metric: {"a": a[metric], "b": b[metric],
                     "delta": b[metric] - a[metric],
                     "delta_percentage_points": 100 * (b[metric] - a[metric])}
            for metric in METRICS}


def change_status(delta: float) -> str:
    if abs(delta) <= TOLERANCE:
        return "unchanged"
    return "improved" if delta > 0 else "declined"


def build_comparison(a_summary: dict, b_summary: dict, a_rows: list[dict],
                     b_rows: list[dict], b_validation: dict) -> dict:
    """核验条件和实际候选，返回可序列化对比数据；不读写文件。"""
    for field in ("dataset_version", "dataset_sha256", "source_sha256", "versions",
                  "question_count", "aggregation"):
        if field not in a_summary or field not in b_summary or a_summary[field] != b_summary[field]:
            raise ValueError(f"A/B清单不同或缺失：{field}。")
    if a_summary["aggregation"] != "macro_mean_over_all_queries":
        raise ValueError("本报告要求包含全部问题的macro平均。")
    count = a_summary["question_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("问题数必须为正整数。")
    a_conditions, b_conditions = a_summary["conditions"], b_summary["conditions"]
    validate_comparison_conditions(a_conditions, b_conditions)
    if a_conditions.get("chunk_product_name_prefix") is not False or b_conditions.get("chunk_product_name_prefix") is not True:
        raise ValueError("要求A无商品名前缀、B有商品名前缀。")
    required_protocol = {"collection": "chunks", "embedding_max_tokens": 512,
                         "query_preprocessing": "none", "where": None, "n_results": 8,
                         "rerank": False, "retrieval_result_cache": False,
                         "query_embedding_cache": False, "remote_llm_calls": 0}
    for field, expected in required_protocol.items():
        if b_conditions[field] != expected:
            raise ValueError(f"不是固定的全局片段召回协议：{field}。")

    a_by_id = index_rows(a_rows, count, "A")
    b_by_id = index_rows(b_rows, count, "B")
    if set(a_by_id) != set(b_by_id):
        raise ValueError("A/B的query_id集合不同。")
    paired = []
    for qid, a in a_by_id.items():
        b = b_by_id[qid]
        for field in ("query", "relevant_chunk_ids", "category", "query_style", "question_type"):
            if field not in a or field not in b or a[field] != b[field]:
                raise ValueError(f"A/B逐题文本或标注不同：{qid}/{field}。")
        a_metrics = checked_row_metrics(a, f"A/{qid}")
        b_metrics = checked_row_metrics(b, f"B/{qid}")
        a_ids = [item["chunk_id"] for item in a["retrieved"]]
        b_ids = [item["chunk_id"] for item in b["retrieved"]]
        gold = set(a["relevant_chunk_ids"])
        metrics = metric_comparison(a_metrics, b_metrics)
        changes = {}
        for k in (5, 8):
            changes[str(k)] = change_status(metrics[f"recall@{k}"]["delta"])
            if changes[str(k)] != change_status(metrics[f"precision@{k}"]["delta"]):
                raise ValueError(f"同题同K的Recall/Precision变化方向不一致：{qid}。")
        paired.append({
            "query_id": qid, "query": a["query"], "category": a["category"],
            "question_type": a["question_type"], "query_style": a["query_style"],
            "relevant_chunk_ids": a["relevant_chunk_ids"], "gold_count": len(gold),
            "metrics": metrics, "changes": changes,
            "candidate_ids": {"a": a_ids, "b": b_ids},
            "hit_ids": {f"{side}@{k}": [cid for cid in ids[:k] if cid in gold]
                        for side, ids in (("a", a_ids), ("b", b_ids)) for k in (5, 8)},
            "errors": {"a": a.get("error"), "b": b.get("error")},
        })

    a_metrics = macro_scores([{"metrics": {m: row["metrics"][m]["a"] for m in METRICS}} for row in paired])
    b_metrics = macro_scores([{"metrics": {m: row["metrics"][m]["b"] for m in METRICS}} for row in paired])
    assert_metrics_match(a_metrics, a_summary["metrics"], "A总体复核")
    assert_metrics_match(b_metrics, b_summary["metrics"], "B总体复核")
    if b_validation.get("matches_independent_calculation") is not True or b_validation.get("question_count") != count:
        raise ValueError("B的独立复算未通过或问题数不同。")
    assert_metrics_match(b_metrics, b_validation["metrics"], "B独立复算")
    for summary, label in ((a_summary, "A"), (b_summary, "B")):
        failed = sum(row["errors"][label.lower()] is not None for row in paired)
        if summary.get("failed_queries") != failed or summary.get("successful_queries") != count - failed:
            raise ValueError(f"{label}成功/失败计数与逐题记录不同。")
        if summary.get("index_files_unchanged") is not True or summary.get("index_sha256_before") != summary.get("index_sha256_after"):
            raise ValueError(f"{label}正式评测前后索引哈希不一致。")
    for flag in ("protected_files_unchanged", "baseline_results_unchanged", "index_a_unchanged"):
        if b_summary.get(flag) is not True:
            raise ValueError(f"B保护检查未通过：{flag}。")
    if b_summary.get("protected_file_sha256_before") != b_summary.get("protected_file_sha256_after"):
        raise ValueError("B评测前后原数据/题集哈希不同。")
    initialization = b_summary.get("index_initialization", {})
    if (initialization.get("retrieval_warmup_calls") != 1
            or initialization.get("excluded_from_metrics") is not True
            or initialization.get("existing_files_unchanged") is not True
            or not isinstance(initialization.get("query"), str)
            or initialization["query"] in {row["query"] for row in paired}):
        raise ValueError("B的固定非测试检索预热记录无效。")

    by_group = {}
    for field in ("question_type", "category", "query_style"):
        grouped = defaultdict(list)
        for row in paired:
            grouped[row[field]].append(row)
        by_group[field] = {}
        for group, rows in grouped.items():
            scores = {side: macro_scores([{"metrics": {m: row["metrics"][m][side] for m in METRICS}}
                                          for row in rows]) for side in ("a", "b")}
            by_group[field][group] = {"questions": len(rows), "metrics": metric_comparison(scores["a"], scores["b"])}
    changes, examples = {}, {}
    for k in (5, 8):
        key = str(k)
        changes[key] = {status: sum(row["changes"][key] == status for row in paired)
                        for status in ("improved", "unchanged", "declined")}
        examples[key] = {}
        for status in ("improved", "declined"):
            candidates = [row for row in paired if row["changes"][key] == status]
            candidates.sort(key=lambda row: (-abs(row["metrics"][f"recall@{k}"]["delta"]), row["query_id"]))
            examples[key][status] = [row["query_id"] for row in candidates[:3]]
    ceiling = {f"precision@{k}": sum(min(k, row["gold_count"]) / k for row in paired) / count for k in (5, 8)}
    for summary in (a_summary, b_summary):
        for metric, value in ceiling.items():
            if not math.isclose(summary["precision_gold_ceiling"][metric], value, rel_tol=0, abs_tol=TOLERANCE):
                raise ValueError("summary中的Precision标注上限与逐题gold不一致。")
    return {
        "comparison": "chunk_product_name_prefix_only", "question_count": count,
        "dataset_version": a_summary["dataset_version"],
        "dataset_sha256": a_summary["dataset_sha256"], "source_sha256": a_summary["source_sha256"],
        "versions": a_summary["versions"], "aggregation": "macro_mean_over_all_queries",
        "metrics": metric_comparison(a_metrics, b_metrics), "by_group": by_group,
        "changes": changes, "examples": examples, "per_query": paired,
        "precision_gold_ceiling": ceiling,
        "conditions": {"a": a_conditions, "b": b_conditions},
        "successful_queries": {"a": a_summary["successful_queries"], "b": b_summary["successful_queries"]},
        "failed_queries": {"a": a_summary["failed_queries"], "b": b_summary["failed_queries"]},
        "index_initialization": initialization,
        "verification": {"same_queries_and_gold": True, "same_retrieval_conditions": True,
                         "row_and_summary_metrics_match": True, "b_independent_scores_match": True,
                         "hash_protection_checks_passed": True},
    }


def transition(metric: dict) -> str:
    return f'{metric["a"]:.2%} → {metric["b"]:.2%} ({metric["delta_percentage_points"]:+.2f})'


def ids_text(ids: list[str]) -> str:
    return "、".join(f"`{cid}`" for cid in ids) if ids else "无"


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def render_report(comparison: dict, baseline_dir: Path, run_dir: Path) -> str:
    count = comparison["question_count"]
    conditions = comparison["conditions"]["b"]
    lines = [
        "# 商品名前缀 A/B 召回对比", "",
        f"本次使用固定的 {count} 条问题与相同 chunk_id 相关标注。A检索原片段正文；B只给片段正文增加 `商品：{{原商品名}}\\n{{原正文}}` 前缀。",
        f'A/B成功查询分别为 {comparison["successful_queries"]["a"]}/{count}、{comparison["successful_queries"]["b"]}/{count}；失败题仍按0分计入平均。', "",
        "## 总体指标", "",
        "| 指标 | A：无前缀 | B：商品名前缀 | B−A（百分点） |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        values = comparison["metrics"][metric]
        lines.append(f'| {metric} | {values["a"]:.2%} | {values["b"]:.2%} | {values["delta_percentage_points"]:+.2f} |')
    lines += ["", "## 怎么理解这四个数", "",
              "每题先看排名前K条里命中了多少个已标注相关片段：`Recall@K = 命中的gold数 / 该题全部gold数`；`Precision@K = 命中的gold数 / K`。",
              "例如一题有2个gold，前5条命中1个，则Recall@5=50%，Precision@5=20%。这里的macro平均是先给每题算分，再对全部问题取平均，每题权重相同；不是把所有命中数除以所有gold数。",
              "gold数量较少会限制Precision：仅1个gold的题，即使全部找回，Precision@5最高也只有20%，Precision@8最高只有12.5%。",
              f'按本题集标注计算，macro Precision@5理论上限为 {comparison["precision_gold_ceiling"]["precision@5"]:.2%}，Precision@8上限为 {comparison["precision_gold_ceiling"]["precision@8"]:.2%}。该上限和评分依赖当前gold集合。', "",
              "## 分组结果", "", "下表每格为“A → B（B−A的百分点差）”；分组内也使用逐题macro平均。", ""]
    for field, title in (("question_type", "FAQ / 用户评价"), ("category", "商品品类"), ("query_style", "查询形式")):
        lines += [f"### {title}", "",
                  "| 分组 | 题数 | Recall@5 | Precision@5 | Recall@8 | Precision@8 |",
                  "|---|---:|---|---|---|---|"]
        for group, values in comparison["by_group"][field].items():
            cells = " | ".join(transition(values["metrics"][metric]) for metric in METRICS)
            lines.append(f'| {group} | {values["questions"]} | {cells} |')
        lines.append("")
    alias = comparison["by_group"]["query_style"].get("alias")
    if alias:
        alias_metric = alias["metrics"]["recall@5"]
        direction = {"improved": "提高", "unchanged": "持平", "declined": "下降"}[change_status(alias_metric["delta"])]
        lines += [f'昵称（alias）组共 {alias["questions"]} 题，Recall@5从 {alias_metric["a"]:.2%} 到 {alias_metric["b"]:.2%}，本次观察为{direction}。总体指标与不同查询形式的表现可以不同；这里不作必然因果解释。', ""]
    lines += ["## 逐题变化", "",
              "同一题的gold数及K不变，Recall与Precision都随命中数变化，因此变化方向一致；以下按Recall统计。",
              "| K | 改善 | 持平 | 下降 |", "|---|---:|---:|---:|"]
    for k, values in comparison["changes"].items():
        lines.append(f'| {k} | {values["improved"]} | {values["unchanged"]} | {values["declined"]} |')
    lines += ["", "## 实际案例", "", "每个K分别选择改善与下降中Recall变化幅度最大的最多3题；不足3题时展示实际数量。"]
    by_id = {row["query_id"]: row for row in comparison["per_query"]}
    for k, examples in comparison["examples"].items():
        for status, title in (("improved", "改善"), ("declined", "下降")):
            lines += ["", f"### Top-{k} {title}案例", ""]
            if not examples[status]:
                lines.append(f"本次没有Top-{k}{title}题目。")
                continue
            for qid in examples[status]:
                row = by_id[qid]
                lines += [f'**{qid}**（{row["query_style"]} / {row["question_type"]}）：{row["query"]}', "",
                          f'- Recall@{k}：{transition(row["metrics"][f"recall@{k}"])}；Precision@{k}：{transition(row["metrics"][f"precision@{k}"])}。',
                          f'- Gold：{ids_text(row["relevant_chunk_ids"])}。',
                          f'- A前{k}条命中：{ids_text(row["hit_ids"][f"a@{k}"])}；B前{k}条命中：{ids_text(row["hit_ids"][f"b@{k}"])}。',
                          f'- A前三候选：{ids_text(row["candidate_ids"]["a"][:3])}。',
                          f'- B前三候选：{ids_text(row["candidate_ids"]["b"][:3])}。', ""]
    lines += ["## 实验条件和可解释范围", "",
              "| 条件 | A/B共同设置 |", "|---|---|",
              f'| Embedding模型 | `{conditions["embedding_model"]}` |',
              f'| 模型输入长度 | {conditions["embedding_max_tokens"]} token |',
              f'| 检索范围 | 全局 `{conditions["collection"]}`，{conditions["collection_count"]} 条片段 |',
              "| 过滤 / 查询改写 / 昵称展开 | 均未使用 |",
              "| 候选数 / 评分K | 返回8条；计算Top-5和Top-8 |",
              "| 精排 / 结果缓存 / query向量缓存 | 均未使用 |",
              "| 远程LLM调用 | 0次 |", ""]
    initialization = comparison["index_initialization"]
    lines.append(f'B正式查询前执行 {initialization["retrieval_warmup_calls"]} 次固定非测试检索预热（`{initialization["query"]}`），不参与评分；四项分数仅由上述 {count} 条正式问题计算。')
    if not initialization.get("new_files") and initialization["existing_files_unchanged"]:
        lines.append("本次预热未新增或改变索引文件。")
    else:
        lines.append(f'初始化记录中新文件数为 {len(initialization.get("new_files", []))}，已有文件未改变；详见B summary的index_initialization。')
    lines += [f'原语料、固定题集、基线结果和索引的SHA256保护，以及初始化前后记录，见 `{display_path(run_dir / "summary.json")}`；独立复算见同目录 `metrics_validation.json`。',
              "本实验评估全局片段召回，不是线上完整购物RAG链路。30题属于小样本；不能外推全部线上请求，也不能把这些数值称为回答准确率或统计显著改善。", "",
              "## 复现", "",
              "已有目录禁止覆盖。把下方NEW_RUN替换成一个尚不存在的新运行目录，三个命令使用同一目录：", "",
              "```powershell",
              ".venv\\Scripts\\python.exe -m data.scripts.evaluate_retrieval --variant product_name --output-dir NEW_RUN",
              ".venv\\Scripts\\python.exe -m data.scripts.score_retrieval --run-dir NEW_RUN",
              f'.venv\\Scripts\\python.exe -m data.scripts.compare_retrieval --baseline-dir "{display_path(baseline_dir)}" --run-dir NEW_RUN',
              "```", "",
              "完整逐题变化、gold、命中和候选ID见 `comparison.json` 与 `comparison_per_query.csv`。", ""]
    return "\n".join(lines)


def render_csv(comparison: dict) -> bytes:
    fields = ["query_id", "category", "question_type", "query_style", "gold_count", "query", "gold_ids"]
    fields += [f"{prefix}_{metric}" for metric in METRICS for prefix in ("a", "b", "delta_pp")]
    fields += ["change_at_5", "change_at_8", "a_hits_5", "b_hits_5", "a_hits_8", "b_hits_8",
               "a_top3", "b_top3", "a_top8", "b_top8", "a_error", "b_error"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in comparison["per_query"]:
        output = {field: row[field] for field in ("query_id", "category", "question_type", "query_style", "gold_count", "query")}
        output["gold_ids"] = "|".join(row["relevant_chunk_ids"])
        for metric in METRICS:
            output[f"a_{metric}"] = row["metrics"][metric]["a"]
            output[f"b_{metric}"] = row["metrics"][metric]["b"]
            output[f"delta_pp_{metric}"] = row["metrics"][metric]["delta_percentage_points"]
        for k in (5, 8):
            output[f"change_at_{k}"] = row["changes"][str(k)]
            for side in ("a", "b"):
                output[f"{side}_hits_{k}"] = "|".join(row["hit_ids"][f"{side}@{k}"])
        for side in ("a", "b"):
            output[f"{side}_top3"] = "|".join(row["candidate_ids"][side][:3])
            output[f"{side}_top8"] = "|".join(row["candidate_ids"][side])
            output[f"{side}_error"] = row["errors"][side] or ""
        writer.writerow(output)
    return stream.getvalue().encode("utf-8-sig")


def write_outputs_exclusively(run_dir: Path, payloads: dict[str, bytes]):
    paths = [run_dir / name for name in OUTPUT_NAMES]
    if any(path.exists() for path in paths):
        raise FileExistsError("任一对比输出已存在，三个文件均禁止覆盖。")
    created = []
    try:
        # 先独占创建全部输出，再写内容；若竞态冲突，仅回滚本次创建的文件。
        with ExitStack() as stack:
            handles = []
            for path in paths:
                handle = stack.enter_context(path.open("xb"))
                created.append(path)
                handles.append(handle)
            for path, handle in zip(paths, handles):
                handle.write(payloads[path.name])
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "data/eval/runs/baseline_no_product_name")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "data/eval/runs/with_product_name")
    args = parser.parse_args()
    baseline_dir, run_dir = args.baseline_dir.resolve(), args.run_dir.resolve()
    if not run_dir.is_relative_to(ROOT.resolve()):
        raise ValueError("对比输出必须位于项目工作区。")
    if (run_dir == baseline_dir or run_dir in baseline_dir.parents or baseline_dir in run_dir.parents):
        raise ValueError("B结果目录不得与A目录重叠，禁止写入基线目录。")
    if any((run_dir / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError("任一对比输出已存在，不会写入其余文件。")
    inputs = [baseline_dir / "summary.json", baseline_dir / "retrieval_results.jsonl",
              run_dir / "summary.json", run_dir / "retrieval_results.jsonl", run_dir / "metrics_validation.json"]
    hashes_before = {str(path): sha256(path) for path in inputs}
    comparison = build_comparison(read_json(inputs[0]), read_json(inputs[2]),
                                  read_jsonl(inputs[1]), read_jsonl(inputs[3]), read_json(inputs[4]))
    comparison["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    comparison["input_sha256"] = hashes_before
    comparison["baseline_dir"], comparison["run_dir"] = str(baseline_dir), str(run_dir)
    payloads = {
        "report.md": render_report(comparison, baseline_dir, run_dir).encode("utf-8"),
        "comparison.json": (json.dumps(comparison, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        "comparison_per_query.csv": render_csv(comparison),
    }
    if any(sha256(path) != hashes_before[str(path)] for path in inputs):
        raise ValueError("对比期间输入结果变化，禁止写报告。")
    write_outputs_exclusively(run_dir, payloads)
    print(json.dumps({"question_count": comparison["question_count"], "metrics": comparison["metrics"],
                      "changes": comparison["changes"], "output_dir": str(run_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
