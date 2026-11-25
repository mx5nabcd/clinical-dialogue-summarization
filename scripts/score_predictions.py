"""Score MTS-Dialog predictions stored as 'header # summary' pairs."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import fmean


def split_note(text):
    if text.startswith(("API_", "INTERNAL_", "FAILED_")):
        return None, ""
    match = re.match(r"([A-Za-z/_]+)\s*#\s*(.*)", text, re.DOTALL)
    if match:
        return match.group(1).upper(), match.group(2).strip()
    return None, text


def score_file(path, full=False):
    correct = 0
    predictions = []
    references = []
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        rows = csv.DictReader(csv_file)
        if not {"output", "ground_truth"}.issubset(rows.fieldnames or []):
            raise ValueError("CSV requires output and ground_truth columns.")
        for row in rows:
            pred_header, pred_body = split_note(row["output"] or "")
            ref_header, ref_body = split_note(row["ground_truth"] or "")
            if ref_header is None:
                raise ValueError(f"Invalid ground_truth at CSV line {rows.line_num}.")
            correct += pred_header == ref_header
            predictions.append(pred_body)
            references.append(ref_body)
    if not references:
        raise ValueError("CSV contains no prediction rows.")
    results = {"examples": len(references), "correct_headers": correct,
               "accuracy": correct / len(references)}
    if full:
        import evaluate

        pairs = {"predictions": predictions, "references": references}
        rouge = evaluate.load("rouge").compute(**pairs)
        bert = evaluate.load("bertscore").compute(**pairs, lang="en")
        bleurt = evaluate.load("bleurt", "BLEURT-20").compute(**pairs)
        results.update({metric: float(rouge[metric]) for metric in ("rouge1", "rouge2", "rougeL")})
        results["bertscore_f1"] = fmean(bert["f1"])
        results["bleurt"] = fmean(bleurt["scores"])
        results["aggregate"] = fmean([results["rouge1"], results["bertscore_f1"], results["bleurt"]])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV with output and ground_truth columns")
    parser.add_argument("--full", action="store_true", help="Also compute ROUGE, BERTScore and BLEURT-20")
    args = parser.parse_args()
    try:
        print(json.dumps(score_file(args.csv, args.full), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
