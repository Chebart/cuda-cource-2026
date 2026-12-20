"""Графики loss и top-1 для CUDA и эталона PyTorch."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def read_epochs(path: Path) -> list[dict[str, float]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("epoch="):
            pairs = (field.split("=", maxsplit=1) for field in line.split())
            rows.append({key: float(value) for key, value in pairs})
    if not rows:
        raise ValueError(f"{path}: отсутствует история эпох")
    return rows


def write_epochs(path: Path, series: list[tuple[str, str, list[dict[str, float]]]]) -> None:
    columns = (
        "implementation",
        "epoch",
        "lr",
        "train_loss",
        "train_top1",
        "validation_loss",
        "validation_top1",
        "epoch_ms",
    )
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            dialect="excel-tab",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for name, _, rows in series:
            for row in rows:
                writer.writerow({**row, "implementation": name, "epoch": int(row["epoch"])})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--pytorch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tsv", type=Path)
    args = parser.parse_args()

    figure = Figure(figsize=(10, 4), layout="constrained")
    loss_axis, accuracy_axis = figure.subplots(ncols=2)
    metrics = [(loss_axis, "loss", 1, "Cross-entropy"), (accuracy_axis, "top1", 100, "Top-1, %")]
    series = [
        ("CUDA", "#2457ae", read_epochs(args.cuda)),
        ("PyTorch", "#b25220", read_epochs(args.pytorch)),
    ]
    for name, color, rows in series:
        epochs = [row["epoch"] for row in rows]
        for axis, key, scale, _ in metrics:
            axis.plot(
                epochs,
                [row[f"train_{key}"] * scale for row in rows],
                color=color,
                linestyle="--",
                label=f"{name} train",
            )
            axis.plot(
                epochs,
                [row[f"validation_{key}"] * scale for row in rows],
                color=color,
                linewidth=2,
                label=f"{name} validation",
            )

    for axis, _, _, label in metrics:
        axis.set(xlabel="Эпоха", ylabel=label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)

    loss_axis.legend(fontsize=8, loc="upper right")
    figure.savefig(args.output, dpi=160)
    if args.tsv is not None:
        write_epochs(args.tsv, series)


if __name__ == "__main__":
    main()
