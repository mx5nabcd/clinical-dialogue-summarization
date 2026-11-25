"""Preview or run the three-shot Gemini baseline on official MTS-Dialog CSVs.

From the repository root, put the training set and MEDIQA-Chat test set 1 in
data/. Run "python scripts/gemini_baseline.py" to print the first prompt locally.
For live inference, install google-genai, set GEMINI_API_KEY in the environment,
then run "python scripts/gemini_baseline.py --generate --limit 5".
This sends each selected test dialogue and its three training examples to Google.
Score the result with "python scripts/score_predictions.py artifacts/gemini.csv".
During generation, completed rows are flushed to the output path plus ".partial".
An interrupted batch leaves that CSV available for scoring. Use a new --output
path to start another run. The final filename appears after every row succeeds.
"""

import argparse
import csv
import os
import random
import sys
from itertools import islice
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = "MTS-Dialog-TrainingSet.csv"
TEST_FILE = "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv"
FIELDS = ("dialogue", "section_header", "section_text")
CODES = (
    "fam/sochx, genhx, pastmedicalhx, cc, pastsurgical, allergy, ros, medications, "
    "assessment, exam, diagnosis, disposition, plan, edcourse, immunizations, imaging, "
    "gynhx, procedures, other_history, labs"
)


def read_examples(path, *, training=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(FIELDS).issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name} must include {', '.join(FIELDS)}.")
        for index, row in enumerate(rows, 1):
            if not all((row[field] or "").strip() for field in FIELDS):
                if training:
                    continue
                raise ValueError(f"{path.name} has an incomplete example at row {index}.")
            yield index, row


def target(row):
    return f"{row['section_header']} # {row['section_text']}"


def build_prompt(examples, dialogue):
    parts = [
        "### GLOBAL INSTRUCTION:\n"
        "You are a clinical summarization and classification AI. Your primary task is to "
        "identify the single, most appropriate section code from the list provided below, "
        "and generate the corresponding summary.\n\n"
        "***NOTE: The 3 examples below were selected RANDOMLY and may not be relevant "
        "to the TEST CASE. You MUST use your own judgment to classify the test dialogue.***"
        "\n\n### CRITICAL CONSTRAINT:\n"
        "You MUST ONLY output the final summary. Your response MUST begin with ONE code "
        "from the AVAILABLE CODES, followed by '#', and contain NO other introductory "
        f"or concluding text.\n\n### AVAILABLE CODES:\n{CODES}\n"
    ]
    for number, (_, row) in enumerate(examples, 1):
        parts.extend((f"--- Demonstration {number} ---",
                      f"### Dialogue:\n{row['dialogue']}\n\n### Summary:\n{target(row)}"))
    parts.extend(("\n--- TEST CASE ---", f"### Dialogue:\n{dialogue}", "\n\n### Summary:"))
    return "\n\n".join(parts)


def run(args):
    train = list(read_examples(args.data_dir / TRAIN_FILE, training=True))
    if len(train) < 3:
        raise ValueError("The training CSV needs at least three complete examples.")
    test = list(islice(read_examples(args.data_dir / TEST_FILE), args.limit))
    if not test:
        raise ValueError("The test CSV contains no examples.")

    rng = random.Random(args.seed)
    prompts = []
    for index, row in test:
        demonstrations = rng.sample(train, k=3)
        indices = ", ".join(str(i) for i, _ in demonstrations)
        print(f"Test row {index}, training rows {indices}, seed {args.seed}", file=sys.stderr)
        prompts.append((build_prompt(demonstrations, row["dialogue"]), target(row)))
    if not args.generate:
        for prompt, _ in prompts:
            print(prompt)
        return

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY for live generation.")
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")
    try:
        from google import genai
    except ImportError as error:
        raise ValueError("Install google-genai for live generation.") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    with partial.open("x", encoding="utf-8", newline="") as stream, genai.Client(api_key=api_key) as client:
        writer = csv.writer(stream)
        writer.writerow(("output", "ground_truth"))
        stream.flush()
        for index, (prompt, reference) in enumerate(prompts, 1):
            try:
                response = client.models.generate_content(model=args.model, contents=prompt)
                text = (response.text or "").partition("### Summary:")
            except Exception as error:
                raise RuntimeError(
                    f"Gemini request {index} failed ({type(error).__name__}). "
                    f"Completed rows: {index - 1}. Partial CSV: {partial}"
                ) from error
            prediction = (text[2] if text[1] else text[0]).strip()
            if not prediction:
                raise ValueError(f"Empty response on row {index}. Completed rows are in {partial}.")
            writer.writerow((prediction, reference))
            stream.flush()
    # Link the complete file under its final name atomically without replacing an existing run.
    os.link(partial, args.output)
    partial.unlink()
    print(f"Wrote {len(prompts)} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="directory holding both official CSVs")
    parser.add_argument("--limit", type=int, default=1, help="number of test prompts to process (default 1)")
    parser.add_argument("--seed", type=int, default=42, help="training example selection seed (default 42)")
    parser.add_argument("--generate", action="store_true", help="send prompts to Gemini and save the predictions")
    parser.add_argument("--model", default="gemini-2.5-flash", help="model id (historical default gemini-2.5-flash)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "gemini.csv", help="new prediction CSV path")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
