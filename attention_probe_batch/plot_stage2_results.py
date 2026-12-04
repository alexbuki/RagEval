# plot_stage2_results.py

import os
import csv
from collections import defaultdict
import matplotlib.pyplot as plt


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_attention(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def read_scores(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def plot_attention(input_path, output_path, mode_name):
    rows = read_attention(input_path)

    grouped = defaultdict(list)

    for row in rows:
        if row["condition"] == "original":
            qid = row["id"]
            chunk = row["chunk_position"]
            share = float(row["share_among_chunks"])
            grouped[(qid, chunk)].append(share)

    question_ids = sorted(set(qid for qid, _ in grouped.keys()), key=int)
    chunk_positions = sorted(set(chunk for _, chunk in grouped.keys()), key=int)

    x_labels = []
    chunk1_vals = []
    chunk2_vals = []
    chunk3_vals = []

    for qid in question_ids:
        x_labels.append(f"Q{qid}")
        for chunk in chunk_positions:
            avg = sum(grouped[(qid, chunk)]) / len(grouped[(qid, chunk)])
            if chunk == "1":
                chunk1_vals.append(avg)
            elif chunk == "2":
                chunk2_vals.append(avg)
            elif chunk == "3":
                chunk3_vals.append(avg)

    x = range(len(x_labels))
    width = 0.22

    plt.figure(figsize=(10, 6))
    plt.bar([i - width for i in x], chunk1_vals, width=width, label="Chunk 1")
    plt.bar(x, chunk2_vals, width=width, label="Chunk 2")
    plt.bar([i + width for i in x], chunk3_vals, width=width, label="Chunk 3")

    plt.xticks(list(x), x_labels)
    plt.ylim(0, 1)
    plt.ylabel("Average attention share")
    plt.xlabel("Question")
    plt.title(f"Stage 2 ({mode_name}): Attention Share Across Retrieved Chunks")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_scores(input_path, output_path, mode_name):
    rows = read_scores(input_path)

    grouped = defaultdict(dict)

    for row in rows:
        qid = row["id"]
        condition = row["condition"]

        if "score_a" in row:
            score = float(row["score_a"])
        elif "normalized_pair_score_A" in row:
            score = float(row["normalized_pair_score_A"])
        else:
            continue

        grouped[qid][condition] = score

    question_ids = sorted(grouped.keys(), key=int)
    conditions = ["original", "reversed", "without_rank_1", "without_rank_2"]

    x = range(len(question_ids))
    width = 0.18

    plt.figure(figsize=(11, 6))

    for idx, condition in enumerate(conditions):
        vals = [grouped[qid].get(condition, 0) for qid in question_ids]
        offsets = [i + (idx - 1.5) * width for i in x]
        plt.bar(offsets, vals, width=width, label=condition)

    plt.xticks(list(x), [f"Q{qid}" for qid in question_ids])
    plt.ylim(0, 1)
    plt.ylabel("Answer preference score (A)")
    plt.xlabel("Question")
    plt.title(f"Stage 2 ({mode_name}): Answer Preference Score by Condition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_mode_comparison(naive_scores_path, hybrid_scores_path, output_path):
    naive_rows = read_scores(naive_scores_path)
    hybrid_rows = read_scores(hybrid_scores_path)

    def extract_original(rows):
        result = {}
        for row in rows:
            if row["condition"] == "original":
                if "score_a" in row:
                    score = float(row["score_a"])
                elif "normalized_pair_score_A" in row:
                    score = float(row["normalized_pair_score_A"])
                else:
                    continue
                result[row["id"]] = score
        return result

    naive = extract_original(naive_rows)
    hybrid = extract_original(hybrid_rows)

    shared_ids = sorted(set(naive.keys()) & set(hybrid.keys()), key=int)

    naive_vals = [naive[qid] for qid in shared_ids]
    hybrid_vals = [hybrid[qid] for qid in shared_ids]

    x = range(len(shared_ids))
    width = 0.3

    plt.figure(figsize=(9, 6))
    plt.bar([i - width / 2 for i in x], naive_vals, width=width, label="Naive")
    plt.bar([i + width / 2 for i in x], hybrid_vals, width=width, label="Hybrid")

    plt.xticks(list(x), [f"Q{qid}" for qid in shared_ids])
    plt.ylim(0, 1)
    plt.ylabel("Original-condition score (A)")
    plt.xlabel("Question")
    plt.title("Stage 2: Naive vs Hybrid Retrieval Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    out_dir = "results/figures"
    ensure_dir(out_dir)

    plot_attention(
        "results/final_naive/attention.csv",
        f"{out_dir}/stage2_naive_attention.png",
        "Naive"
    )

    plot_attention(
        "results/final_hybrid/attention.csv",
        f"{out_dir}/stage2_hybrid_attention.png",
        "Hybrid"
    )

    plot_scores(
        "results/final_naive/scores.csv",
        f"{out_dir}/stage2_naive_scores.png",
        "Naive"
    )

    plot_scores(
        "results/final_hybrid/scores.csv",
        f"{out_dir}/stage2_hybrid_scores.png",
        "Hybrid"
    )

    plot_mode_comparison(
        "results/final_naive/scores.csv",
        "results/final_hybrid/scores.csv",
        f"{out_dir}/stage2_mode_comparison.png"
    )

    print("Saved PNG figures to", out_dir)


if __name__ == "__main__":
    main()