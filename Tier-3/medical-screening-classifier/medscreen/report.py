"""Turn metrics.json into evaluation.md and the README results block.

Standard library only, so ``update-readme`` runs on a machine without PyTorch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
SYNTHETIC_WARNING = (
    "> **Synthetic dry run.** These numbers come from computer-generated pictures, not X-rays. "
    "They only show that the pipeline runs."
)
ROWS = (
    ("Recall (sensitivity)", "recall"),
    ("Specificity", "specificity"),
    ("Precision (PPV)", "precision"),
    ("F1", "f1"),
    ("Accuracy", "accuracy"),
)


def _num(value: float, digits: int = 3) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def metrics_table(m: dict) -> str:
    default, operating, ci = m["default"], m["operating"], m["intervals"]

    def interval(key: str) -> str:
        return f"{_num(ci[key][0])} to {_num(ci[key][1])}"

    rows = [[label, _num(default[k]), f"**{_num(operating[k])}**", interval(k)] for label, k in ROWS]
    for label, k in (("ROC-AUC", "roc_auc"), ("Average precision", "average_precision")):
        rows.append([label, _num(m["ranking"][k]), _num(m["ranking"][k]), interval(k)])
    rows.append(["Missed pneumonia (FN)", default["fn"], f"**{operating['fn']}**", ""])
    rows.append(["False alarms (FP)", default["fp"], f"**{operating['fp']}**", ""])
    header = [
        "Test metric",
        "Threshold 0.50",
        f"Screening threshold {operating['threshold']:.3f}",
        "95% CI (screening)",
    ]
    return _table(header, rows)


def tradeoff_sentence(m: dict) -> str:
    d, o = m["default"], m["operating"]
    missed, alarms = o["fn"] - d["fn"], o["fp"] - d["fp"]

    def change(n: int, noun: str) -> str:
        return f"{abs(n)} {'more' if n > 0 else 'fewer'} {noun}" if n else f"the same number of {noun}"

    return (
        f"Moving from 0.50 to the screening threshold of {o['threshold']:.3f} gives "
        f"{change(missed, 'missed pneumonias')} and {change(alarms, 'false alarms')} on the "
        f"{m['data']['test']['total']} test images."
    )


def target_sentence(m: dict) -> str:
    target, got = m["operating"]["target_recall"], m["operating"]["recall"]
    verdict = "held" if got >= target else "did not hold"
    return (
        f"The threshold was chosen on validation images to reach {_pct(target, 0)} recall. "
        f"On the test set that target **{verdict}**: recall is {_pct(got)}. "
        f"Specificity went from {_pct(m['operating']['val_specificity'])} on validation to "
        f"{_pct(m['operating']['specificity'])} on test."
    )


def subtype_table(m: dict) -> str:
    rows = [
        [name, s["total"], s["errors"], _pct(s["correct_rate"])] for name, s in m["by_subtype"].items() if s["total"]
    ]
    return _table(["File-name group", "Test images", "Wrong", "Classified correctly"], rows)


def saliency_table(m: dict) -> str:
    rows = [[k, s["count"], _pct(s["mean_border_share"])] for k, s in m["saliency"]["by_outcome"].items()]
    rows.append(["*Heat spread evenly*", "", f"*{_pct(m['saliency']['uniform_border_share'])}*"])
    return _table(["Outcome", "Images with a map", "Mean Grad-CAM heat in the outer frame"], rows)


def prevalence_table(m: dict) -> str:
    rows = [
        [_pct(v["prevalence"], 0), _pct(v["ppv"]), _pct(v["npv"], 2), f"{v['missed_per_1000']:.1f}",
         f"{v['false_alarms_per_1000']:.0f}"]
        for v in m["predictive_values"]
    ]  # fmt: skip
    header = ["Pneumonia prevalence", "PPV", "NPV", "Missed per 1,000 screened", "False alarms per 1,000 screened"]
    return _table(header, rows)


def errors_table(errors: list[dict]) -> str:
    if not errors:
        return "None."
    return _table(["File", "Group", "P(pneumonia)"], [[f"`{e['file']}`", e["subtype"], _num(e["p"])] for e in errors])


def overlap_text(m: dict) -> str:
    o = m["overlap"]
    if not o["test_images"]:
        return "No patient ID in the test folder also appears in the training or validation images."
    text = (
        f"**{o['patient_ids']} patient IDs appear both in the test folder and in training/validation**, covering "
        f"{o['test_images']} test images. The dataset does not say whether a repeated ID is the same child, so treat "
        "this as possible leakage."
    )
    if o["clean"]:
        c = o["clean"]
        text += (
            f" On the {c['total']} test images without a repeated ID, recall is {_num(c['recall'])}, specificity "
            f"{_num(c['specificity'])} and ROC-AUC {_num(c['roc_auc'])}."
        )
    return text


def evaluation_markdown(m: dict) -> str:
    run, data, op = m["run"], m["data"], m["operating"]
    warning = SYNTHETIC_WARNING + "\n\n" if run["synthetic"] else ""
    splits = _table(
        ["Split", "NORMAL", "PNEUMONIA", "Patient IDs", "Used for"],
        [
            [name, data[key]["normal"], data[key]["pneumonia"], data[key]["patients"], use]
            for name, key, use in (
                ("Training", "train", "fitting the head"),
                ("Validation", "val", "picking the epoch and the threshold"),
                ("Test", "test", "this report only"),
            )
        ],
    )
    return f"""# Evaluation

{warning}`{run["arch"]}`, frozen backbone (weights: {run["weights"]}), {run["image_size"]} px input, \
{run["epochs"]} epochs, seed {run["seed"]}. Kept epoch {run["best_epoch"]}. Ran on {run["device"]} in \
{run["seconds"] / 60:.1f} min with PyTorch {run["torch"]}.

PNEUMONIA is the positive class. This is a coursework model, not a medical device.

## Headline

{metrics_table(m)}

Intervals resample patients, not images ({run["bootstrap_samples"]} draws).

{tradeoff_sentence(m)}

{target_sentence(m)}

![Confusion matrices](confusion_matrix.png)

![Threshold trade-off](threshold_tradeoff.png)

## Data

{splits}

The official 16-image validation folder is too small to choose a threshold from, so train and val were pooled and
re-split by patient ID. The official test folder was not changed.

{overlap_text(m)}

## What a flag would be worth in practice

In this test set {_pct(data["test"]["pneumonia"] / data["test"]["total"], 0)} of images show pneumonia. A screening
population usually has far fewer, and precision falls with prevalence even if recall and specificity stay the same:

{prevalence_table(m)}

This is arithmetic from the test-set recall and specificity, not a measurement on a real population.

## Errors at the screening threshold

{op["fn"]} missed pneumonias and {op["fp"]} false alarms. All are listed in [`misclassified.csv`](misclassified.csv).

{subtype_table(m)}

### Most confident misses (false negatives)

{errors_table(m["worst_errors"]["FN"])}

### Most confident false alarms (false positives)

{errors_table(m["worst_errors"]["FP"])}

## Where the model looked

![Grad-CAM and occlusion](gradcam_grid.png)

True positives shown are the ones closest to the median score; errors shown are the most confident ones. They were
picked by that rule, not by eye. On a false negative the map shows what supported NORMAL.

{saliency_table(m)}

The outer frame is the outermost {_pct(run["border_fraction"], 0)} on each side, which holds mostly shoulders, abdomen,
markers and background. A share near or above the even-spread line means the model is not concentrating on the chest.
A low share does not prove it is using the lungs: no lung masks were used here.

![Training curves](training_curves.png)
"""


def readme_block(m: dict) -> str:
    run = m["run"]
    warning = SYNTHETIC_WARNING + "\n\n" if run["synthetic"] else ""
    outside = m["saliency"]["by_outcome"]
    shares = ", ".join(f"{k} {_pct(outside[k]['mean_border_share'], 0)}" for k in outside if outside[k]["count"])
    groups = ", ".join(f"{k} {_pct(s['correct_rate'])}" for k, s in m["by_subtype"].items() if s["total"])
    return f"""{warning}{metrics_table(m)}

`{run["arch"]}`, {run["epochs"]} epochs, {run["seconds"] / 60:.1f} min on {run["device"]}. Intervals resample patients.

- {target_sentence(m)}
- {tradeoff_sentence(m)}
- Classified correctly by file-name group: {groups}.
- Mean Grad-CAM heat outside the central area: {shares}. An even spread would be \
{_pct(m["saliency"]["uniform_border_share"], 0)}.

Full report: [`results/evaluation.md`](results/evaluation.md)"""


def update_readme(readme: str | Path, metrics: str | Path, allow_synthetic: bool = False) -> None:
    """Replace the block between the RESULTS markers with the numbers in metrics.json."""
    readme, metrics = Path(readme), Path(metrics)
    if not metrics.exists():
        raise FileNotFoundError(f"{metrics} not found. Run the Kaggle notebook and unzip its output here first.")
    m = json.loads(metrics.read_text(encoding="utf-8"))
    if m["run"]["synthetic"] and not allow_synthetic:
        raise ValueError(f"{metrics} is from a synthetic dry run. Refusing to put it in the README as a result.")
    text = readme.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"{readme} must contain {START} and {END} exactly once")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    readme.write_text(f"{before}{START}\n{readme_block(m)}\n{END}{after}", encoding="utf-8")
