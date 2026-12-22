"""对比冻结的商品Dense基线和BM25/RRF结果，核验回退，不重新检索。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from data.scripts.evaluate_retrieval import ROOT, read_json, read_jsonl, write_json
from data.scripts.evaluate_product_retrieval import verify_scores
from server.rag.lexical import rrf_fuse


PAIRS = (("dense", "rrf", 10), ("after_category_filter", "after_category_filter", 10),
         ("reranked", "reranked", 3), ("reranked", "reranked", 5))


def ids(row, stage, k=None):
    return [p["id"] for p in row["stages"][stage]][:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "data/eval/runs/product_dense_baseline_v1")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "data/eval/runs/product_hybrid_bm25_rrf_v1")
    parser.add_argument("--rollback-dir", type=Path, default=ROOT / "data/eval/runs/product_dense_rollback_check_v1")
    args = parser.parse_args()
    output_dir = args.run_dir.resolve()
    names = ("comparison.json", "comparison_per_query.csv", "comparison.md")
    if (not output_dir.is_relative_to(ROOT) or output_dir == args.baseline_dir.resolve()
            or any((output_dir / name).exists() for name in names)):
        raise ValueError("输出必须是独立工作区结果目录；已有对比文件禁止覆盖。")
    runs = [args.baseline_dir, args.run_dir, args.rollback_dir]
    summaries = [read_json(p / "summary.json") for p in runs]
    rows = [read_jsonl(p / "retrieval_results.jsonl") for p in runs]
    indexed = [{r["query_id"]: r for r in values} for values in rows]
    a, b, rollback = summaries
    for other in (b, rollback):
        for field in ("dataset_version", "dataset_sha256", "source_sha256", "versions", "question_count"):
            if a[field] != other[field]:
                raise ValueError(f"对比条件不同：{field}。")
        for field in ("collection", "collection_count", "embedding_model", "embedding_max_tokens",
                      "reranker_model", "reranker_max_tokens", "alias_expansion", "query_derived_subcategory_filter",
                      "dominant_category_filter", "coarse_candidate_budget", "rerank_candidate_budget",
                      "final_product_limit", "llm_query_rewrite", "remote_llm_calls", "chunk_retrieval",
                      "query_embedding_cache", "retrieval_result_cache"):
            if a["conditions"][field] != other["conditions"][field]:
                raise ValueError(f"检索协议不同：{field}。")
    if (not b["conditions"]["bm25"] or not b["conditions"]["rrf"]
            or a["conditions"]["bm25"] or rollback["conditions"]["bm25"]
            or b["lexical"]["fallback_queries"]):
        raise ValueError("两组开关状态或Hybrid回退记录不符合实验要求。")
    qrels = read_json(ROOT / "data/eval" / a["dataset_version"] / "qrels.json")
    for summary, values, data, folder in zip(summaries, rows, indexed, runs):
        if (len(values) != len(data) or set(data) != set(qrels)
                or summary["successful_queries"] != len(qrels) or summary["failed_queries"]):
            raise ValueError("题目集合、数量或运行失败不符合本次对比。")
        verified = verify_scores(values, qrels, summary["metrics"])
        stored_verification = read_json(folder / "metrics_validation.json")
        if any(abs(v - stored_verification["metrics"][stage][metric]) > 1e-12
               for stage, metrics in verified["metrics"].items() for metric, v in metrics.items()):
            raise ValueError("保存的独立复算结果不同。")
    paired = []
    for qid, ar in indexed[0].items():
        br, rr = indexed[1][qid], indexed[2][qid]
        for other in (br, rr):
            for field in ("query", "relevant_product_ids", "category", "query_style", "question_type"):
                if ar[field] != other[field]:
                    raise ValueError(f"题目或标注变化：{qid}/{field}。")
            for field in ("expanded_query", "alias_hit", "where", "dominant_category_filter_applied"):
                if ar["trace"][field] != other["trace"][field]:
                    raise ValueError(f"预处理或品类协议变化：{qid}/{field}。")
        for stage in ("dense", "after_category_filter", "reranked"):
            if ids(ar, stage) != ids(rr, stage):
                raise ValueError(f"关闭BM25不能复现原候选顺序：{qid}/{stage}。")
        if ids(ar, "dense") != ids(br, "dense"):
            raise ValueError(f"Hybrid的Dense支路与A不同：{qid}。")
        expected = rrf_fuse([br["stages"]["dense"], br["stages"]["bm25"]], n_results=10, k=b["lexical"]["rrf_k"])
        if [p["id"] for p in expected] != ids(br, "rrf"):
            raise ValueError(f"RRF实际名次不能复算：{qid}。")
        gold = set(qrels[qid])
        final_delta = br["metrics"]["reranked"]["recall@5"] - ar["metrics"]["reranked"]["recall@5"]
        paired.append({"query_id": qid, "query": ar["query"], "category": ar["category"], "query_style": ar["query_style"],
            "gold_ids": sorted(gold), "final_recall_delta": final_delta,
            "a_final_hits": [pid for pid in ids(ar, "reranked", 5) if pid in gold],
            "b_final_hits": [pid for pid in ids(br, "reranked", 5) if pid in gold],
            "a_final_ids": ids(ar, "reranked"), "b_final_ids": ids(br, "reranked")})
    metrics = []
    for a_stage, b_stage, k in PAIRS:
        for name in ("recall", "precision"):
            key = f"{name}@{k}"
            av, bv = a["metrics"][a_stage][key], b["metrics"][b_stage][key]
            metrics.append({"a_stage": a_stage, "b_stage": b_stage, "metric": key,
                            "a": av, "b": bv, "delta_pp": (bv - av) * 100})
    changes = {label: [r["query_id"] for r in paired if predicate(r["final_recall_delta"])]
               for label, predicate in (("improved", lambda d: d > 0), ("unchanged", lambda d: d == 0), ("declined", lambda d: d < 0))}
    comparison = {"question_count": len(paired), "metrics": metrics, "changes_at_5": changes,
        "rollback_matches_original": True, "hybrid_dense_branch_matches_original": True,
        "rrf_ranks_recomputed": True, "per_query": paired, "lexical": b["lexical"]}
    lines = ["# 商品Dense与BM25/RRF对比", "",
        "固定30题商品身份定位。同一原文、qrels、商品语料、别名扩展、品类规则及512 token模型。",
        "两路各取10，RRF截10，精排最多10个候选、输出最多5个。两组均30题成功；Hybrid无异常回退。", "",
        "| A阶段 → B阶段 | 指标 | A | B | 差值（百分点） |", "|---|---|---:|---:|---:|"]
    for m in metrics:
        lines.append(f"| {m['a_stage']} → {m['b_stage']} | {m['metric']} | {m['a']:.2%} | {m['b']:.2%} | {m['delta_pp']:+.2f} |")
    lines += ["", f"最终Recall@5：改善{len(changes['improved'])}题、持平{len(changes['unchanged'])}题、下降{len(changes['declined'])}题。", "",
        "## 分组（最终Top5）", "", "| 分组 | 题数 | A Recall | B Recall | A Precision | B Precision |", "|---|---:|---:|---:|---:|---:|"]
    for field in ("query_style", "category"):
        for group in dict.fromkeys(r[field] for r in paired):
            selected = [r["query_id"] for r in paired if r[field] == group]
            values = [fmean(indexed[i][qid]["metrics"]["reranked"][metric] for qid in selected)
                      for metric in ("recall@5", "precision@5") for i in (0, 1)]
            lines.append(f"| {group} | {len(selected)} | " + " | ".join(f"{v:.2%}" for v in values) + " |")
    lines += ["", "## 改善与下降案例", ""]
    for label, title in (("improved", "改善"), ("declined", "下降")):
        selected = sorted([r for r in paired if r["query_id"] in changes[label]], key=lambda r: (-abs(r["final_recall_delta"]), r["query_id"]))[:2]
        if not selected:
            lines.append(f"本次最终Top5没有{title}案例。\n")
        for r in selected:
            lines += [f"- {title} {r['query_id']}：{r['query']}",
                f"  Gold：{','.join(r['gold_ids'])}；A命中：{','.join(r['a_final_hits']) or '无'}；B命中：{','.join(r['b_final_hits']) or '无'}。", ""]
    lines += ["## 完整性与回退", "",
        "关闭BM25的30题实测与原基线三阶段候选ID顺序完全一致；Hybrid中的Dense支路也逐题一致。RRF名次从实际两路返回重新融合核验。",
        "原多数投票品类规则可能移除已召回目标；本次保持规则不变，具体损失见同目录diagnostics.json。",
        "该任务为商品身份定位，不是开放推荐或LLM回答评测。Precision@5的平均标注上限是26.67%；30题小样本结论限于当前固定条件。",
        "本次没有根据题目答案调整tokenizer/参数，也没有增加精排候选预算。关闭RAG_BM25_ENABLED并重启可恢复Dense，完整备份及步骤见docs/BM25多路召回与回退.md。", ""]
    write_json(output_dir / names[0], comparison)
    with (output_dir / names[1]).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows({k: "|".join(v) if isinstance(v, list) else v for k, v in r.items()} for r in paired)
    (output_dir / names[2]).write_bytes("\n".join(lines).encode("utf-8"))
    print(json.dumps({"metrics": metrics, "changes_at_5": changes, "rollback_verified": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
