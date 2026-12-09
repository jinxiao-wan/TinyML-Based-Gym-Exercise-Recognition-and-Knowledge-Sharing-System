"""Summarize Arduino model runs in a folder."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def average(values):
    spread = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.3f} +/- {spread:.3f}"


def recall(matrix, label):
    return matrix[label][label] / sum(matrix[label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--test", action="store_true", help="Summarize fresh-session test runs")
    args = parser.parse_args()

    models = {"softmax": {}, "cnn": {}}
    for path in sorted(args.folder.glob("*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        model = run.get("model")
        if model not in models or "train_seed" not in run:
            continue
        if args.test and (run.get("test_source") != "fresh" or run["test"] is None):
            continue
        if not args.test and run["test"] is not None:
            continue
        seed = run["train_seed"]
        if seed in models[model]:
            parser.error(f"More than one {model} run for seed {seed} in {args.folder}.")
        models[model][seed] = run

    if not models["softmax"] or models["softmax"].keys() != models["cnn"].keys():
        parser.error("Provide completed runs for both models with matching training seeds.")
    runs = [run for group in models.values() for run in group.values()]
    splits = {(run["split_seed"], run["window_counts"]["train"],
               run["window_counts"]["validation"], run["window_counts"]["test"]) for run in runs}
    if len(splits) != 1:
        parser.error("Runs have different split seeds or window counts.")
    if not args.test and len({len(run["validation"]) for run in runs}) != 1:
        parser.error("Use an equal epoch budget for the validation comparison.")

    for model, group in models.items():
        scores = []
        late_scores = []
        print(f"\n{model} ({len(group)} runs)")
        for seed, run in sorted(group.items()):
            if args.test:
                score = run["test"]
            else:
                history = run["validation"]
                score = max(history, key=lambda epoch: epoch["macro_f1"])
                late_scores.append(mean(epoch["macro_f1"] for epoch in history[-5:]))
                print(f"Seed {seed}: best epoch {score['epoch']}, macro-F1 {score['macro_f1']:.3f}")
            scores.append(score)
        print("Macro-F1:", average([score["macro_f1"] for score in scores]))
        print("Accuracy:", average([score["accuracy"] for score in scores]))
        if late_scores:
            print("Late-epoch macro-F1:", average(late_scores))
        for k, label in enumerate(run["classes"]):
            print(f"{label} recall:", average([recall(score["confusion_matrix"], k) for score in scores]))


if __name__ == "__main__":
    main()
