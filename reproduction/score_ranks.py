"""Recompute AToMiC Base test metrics from the accompanying per-query ranks."""

import csv
import json
import math
from pathlib import Path


def main():
    data_dir = Path(__file__).resolve().parent
    receipts = {path.stem: path for path in (data_dir / "receipts").glob("*.json")}
    with (data_dir / "positive_ranks.tsv").open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        index, *names = next(reader)
        if index != "query_row" or not names or len(names) != len(set(names)):
            raise ValueError("Expected a query index and distinct run names.")
        if set(names) != set(receipts):
            raise ValueError("Rank columns must match the evaluation records.")
        columns = {name: [] for name in names}
        for row_number, row in enumerate(reader, 1):
            if len(row) != len(names) + 1 or int(row[0]) != row_number:
                raise ValueError(f"Invalid query row {row_number}.")
            for name, value in zip(names, row[1:]):
                rank = int(value)
                if not 0 <= rank <= 1000:
                    raise ValueError(f"Invalid rank in row {row_number}, column {name}.")
                columns[name].append(rank)

    print(f"{'Run':<23} {'Hits@10':>7} {'Hits@1000':>9} {'MRR@10':>8} {'Recall@1000':>12}")
    for name, ranks in columns.items():
        record = json.loads(receipts[name].read_text())
        if len(ranks) != record["queries"] or len(ranks) != 9873:
            raise ValueError(f"Query count differs for {name}.")
        top_ten = [rank for rank in ranks if 1 <= rank <= 10]
        hits = sum(rank > 0 for rank in ranks)
        mrr = math.fsum(1 / rank for rank in top_ten) / len(ranks)
        recall = hits / len(ranks)
        if len(top_ten) != record["hits10"] or hits != record["hits1000"]:
            raise ValueError(f"Hit counts differ for {name}.")
        for key, score in (("MRR_at_10", mrr), ("recall_at_1000", recall)):
            if not math.isclose(record[key], score, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{name} differs from its saved {key}.")
            if not math.isclose(record["NIST_trec_eval"][key], score, rel_tol=0, abs_tol=0.000051):
                raise ValueError(f"{name} differs from trec_eval for {key}.")
        print(f"{name:<23} {len(top_ten):>7} {hits:>9} {mrr:>8.6f} {100 * recall:>11.3f}%")


if __name__ == "__main__":
    main()
