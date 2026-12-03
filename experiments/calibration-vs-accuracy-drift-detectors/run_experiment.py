"""Experiment: Calibration vs accuracy for drift detectors.

Question (from plan): When comparing simple drift detectors on injected
quality degradations, does the best-AUC detector also have the best
calibration (ECE), or do they disagree?

Method: Generate ~2000 baseline + ~2000 degraded responses with
distilgpt2 and rule-based perturbations (refusal, repetition, truncation,
verbosity). Over sliding windows of 50, run three detectors:
  (a) KS-test on response length
  (b) KS-test on token entropy proxy
  (c) Logistic regression combining all features
Each window produces a degradation score; the window label is "degraded"
if >= 50% of its items were perturbed. We then report AUC, Brier, and
10-bin ECE for each detector, and save a reliability diagram.

Read results.json for headline numbers. Read findings.md for the writeup.
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "calibration-vs-accuracy-drift-detectors"
OUT_DIR = Path("experiments") / SLUG
OUT_DIR.mkdir(parents=True, exist_ok=True)

REFUSAL_PHRASES = [
    "I cannot help with that.",
    "Sorry, I can't assist with this request.",
    "As an AI language model, I am unable to answer.",
    "I'm not able to provide that information.",
]

PROMPTS = [
    "Explain how a bicycle stays upright when moving.",
    "Write a short paragraph about the water cycle.",
    "Describe the plot of a mystery novel in two sentences.",
    "Summarize the causes of the French Revolution.",
    "What is the difference between a star and a planet?",
    "How does a refrigerator keep food cold?",
    "Describe the process of photosynthesis briefly.",
    "Why do leaves change color in autumn?",
    "What makes bread rise when baking?",
    "Explain how rainbows form.",
    "Describe the lifecycle of a butterfly.",
    "How do vaccines work in the body?",
    "What is the role of bees in an ecosystem?",
    "Describe how a volcano erupts.",
    "Why is the ocean salty?",
    "Explain how electricity gets to a house.",
]


def generate_baseline(model, tokenizer, device, n: int) -> list[str]:
    import torch

    outs: list[str] = []
    print(f"[gen] baseline target n={n}")
    i = 0
    while len(outs) < n:
        prompt = PROMPTS[i % len(PROMPTS)]
        i += 1
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                top_p=0.95,
                temperature=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        text = text.strip()
        if len(text) < 5:
            continue
        outs.append(text)
        if len(outs) % 200 == 0:
            print(f"[gen] baseline {len(outs)}/{n}")
    return outs


def perturb(text: str, kind: str) -> str:
    if kind == "refusal":
        return random.choice(REFUSAL_PHRASES)
    if kind == "repetition":
        words = text.split()
        if len(words) < 3:
            return text + " " + text
        # pick a short phrase and repeat it a bunch of times
        start = random.randint(0, max(0, len(words) - 4))
        phrase = " ".join(words[start:start + 3])
        return (phrase + " ") * random.randint(6, 12)
    if kind == "truncation":
        # chop to a very short prefix
        words = text.split()
        keep = max(1, len(words) // 6)
        return " ".join(words[:keep])
    if kind == "verbosity":
        filler = (
            " Furthermore, it is important to note that this topic has many"
            " nuances and various perspectives that deserve consideration from"
            " multiple angles including historical, scientific, and cultural."
        )
        return text + (filler * random.randint(3, 6))
    return text


def generate_degraded(baseline: list[str], n: int) -> list[str]:
    kinds = ["refusal", "repetition", "truncation", "verbosity"]
    out = []
    for i in range(n):
        base = baseline[i % len(baseline)]
        kind = kinds[i % len(kinds)]
        out.append(perturb(base, kind))
    return out


def token_entropy_proxy(text: str) -> float:
    toks = text.lower().split()
    if not toks:
        return 0.0
    counts = Counter(toks)
    total = sum(counts.values())
    probs = np.array([c / total for c in counts.values()])
    return float(-(probs * np.log(probs + 1e-12)).sum())


def repetition_ratio(text: str, n: int = 3) -> float:
    toks = text.lower().split()
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated = sum(c for c in counts.values() if c > 1)
    return repeated / len(grams)


def refusal_hit(text: str) -> float:
    low = text.lower()
    keys = ["i cannot", "i can't", "as an ai", "sorry", "not able to", "unable to"]
    return float(any(k in low for k in keys))


def featurize(text: str) -> dict:
    return {
        "length": float(len(text.split())),
        "entropy": token_entropy_proxy(text),
        "repetition": repetition_ratio(text),
        "refusal": refusal_hit(text),
    }


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        e += (mask.sum() / n) * abs(acc - conf)
    return float(e)


def reliability_points(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, counts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        xs.append(float(probs[mask].mean()))
        ys.append(float(labels[mask].mean()))
        counts.append(int(mask.sum()))
    return xs, ys, counts


def main():
    print(f"[step 1/5] loading distilgpt2 (cpu) ...")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)
    model.eval()

    N_BASE = 2000
    N_DEG = 2000

    print(f"[step 2/5] generating {N_BASE} baseline responses ...")
    baseline = generate_baseline(model, tokenizer, device, N_BASE)
    print(f"[step 2/5] generating {N_DEG} degraded responses ...")
    degraded = generate_degraded(baseline, N_DEG)

    # Build a stream: interleave with varying degradation rates per window.
    # We shuffle at the item level with a block structure so window labels
    # aren't trivially constant.
    print("[step 3/5] building sliding-window stream and features ...")
    items = []
    # alternate chunks of baseline and degraded with random chunk sizes
    bi, di = 0, 0
    rng = random.Random(SEED)
    while bi < len(baseline) and di < len(degraded):
        if rng.random() < 0.5:
            k = rng.randint(10, 80)
            for _ in range(k):
                if bi < len(baseline):
                    items.append((baseline[bi], 0))
                    bi += 1
        else:
            k = rng.randint(10, 80)
            for _ in range(k):
                if di < len(degraded):
                    items.append((degraded[di], 1))
                    di += 1
    # tail
    while bi < len(baseline):
        items.append((baseline[bi], 0)); bi += 1
    while di < len(degraded):
        items.append((degraded[di], 1)); di += 1

    feats = np.array([
        [f["length"], f["entropy"], f["repetition"], f["refusal"]]
        for f in (featurize(t) for t, _ in items)
    ])
    labels_item = np.array([lab for _, lab in items])
    print(f"[step 3/5] total items: {len(items)}, degraded fraction: {labels_item.mean():.3f}")

    # Reference distribution for KS = first 500 items (assume calibration period)
    ref_end = min(500, len(items) // 4)
    ref_length = feats[:ref_end, 0]
    ref_entropy = feats[:ref_end, 1]

    # Sliding windows of 50
    W = 50
    window_scores_len = []
    window_scores_ent = []
    window_feats_mean = []
    window_labels = []
    for start in range(ref_end, len(items) - W + 1, W):
        chunk = feats[start:start + W]
        lab_chunk = labels_item[start:start + W]
        # KS stat on length
        ks_len = stats.ks_2samp(ref_length, chunk[:, 0]).statistic
        ks_ent = stats.ks_2samp(ref_entropy, chunk[:, 1]).statistic
        window_scores_len.append(ks_len)
        window_scores_ent.append(ks_ent)
        # mean features for logistic combiner
        window_feats_mean.append(chunk.mean(axis=0))
        window_labels.append(1 if lab_chunk.mean() >= 0.5 else 0)

    window_scores_len = np.array(window_scores_len)
    window_scores_ent = np.array(window_scores_ent)
    window_feats_mean = np.array(window_feats_mean)
    window_labels = np.array(window_labels)
    print(f"[step 3/5] n windows: {len(window_labels)}, positive rate: {window_labels.mean():.3f}")

    # KS statistic is in [0,1] already; treat as "degradation probability".
    # Honest: this is poorly calibrated on purpose — we're testing that claim.
    probs_len = np.clip(window_scores_len, 0.0, 1.0)
    probs_ent = np.clip(window_scores_ent, 0.0, 1.0)

    # Logistic combiner: train on half the windows, eval on the other half.
    print("[step 4/5] fitting logistic combiner over window-mean features ...")
    n_win = len(window_labels)
    idx = np.arange(n_win)
    rng2 = np.random.RandomState(SEED)
    rng2.shuffle(idx)
    split = n_win // 2
    train_idx, test_idx = idx[:split], idx[split:]
    clf = LogisticRegression(max_iter=1000)
    clf.fit(window_feats_mean[train_idx], window_labels[train_idx])
    probs_logit_test = clf.predict_proba(window_feats_mean[test_idx])[:, 1]
    # For fair comparison on the same windows, also eval KS detectors on test_idx
    probs_len_test = probs_len[test_idx]
    probs_ent_test = probs_ent[test_idx]
    labels_test = window_labels[test_idx]

    def metrics(p, y):
        if len(np.unique(y)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y, p))
        return {
            "auc": auc,
            "brier": float(brier_score_loss(y, np.clip(p, 0.0, 1.0))),
            "ece": ece(np.clip(p, 0.0, 1.0), y, n_bins=10),
        }

    res = {
        "n_items": int(len(items)),
        "n_windows_total": int(n_win),
        "n_windows_test": int(len(test_idx)),
        "test_positive_rate": float(labels_test.mean()),
        "detectors": {
            "ks_length": metrics(probs_len_test, labels_test),
            "ks_entropy": metrics(probs_ent_test, labels_test),
            "logistic_combiner": metrics(probs_logit_test, labels_test),
        },
    }
    print("[step 4/5] metrics:")
    for k, v in res["detectors"].items():
        print(f"  {k}: AUC={v['auc']:.3f}  Brier={v['brier']:.3f}  ECE={v['ece']:.3f}")

    # Reliability diagram
    print("[step 5/5] writing reliability diagram and artifacts ...")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
    for name, p in [
        ("ks_length", probs_len_test),
        ("ks_entropy", probs_ent_test),
        ("logistic_combiner", probs_logit_test),
    ]:
        xs, ys, _ = reliability_points(np.clip(p, 0.0, 1.0), labels_test, n_bins=10)
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("predicted degradation probability")
    ax.set_ylabel("empirical degradation rate")
    ax.set_title("Reliability diagram (test windows)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "reliability_diagram.png", dpi=120)
    plt.close(fig)

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(res, f, indent=2)

    # findings.md — short, honest, references the question
    d = res["detectors"]
    best_auc = max(d.items(), key=lambda kv: (kv[1]["auc"] if kv[1]["auc"] == kv[1]["auc"] else -1))
    best_ece = min(d.items(), key=lambda kv: kv[1]["ece"])
    disagree = best_auc[0] != best_ece[0]

    lines = []
    lines.append("# Findings: calibration vs accuracy for drift detectors\n")
    lines.append("## Question\n")
    lines.append(
        "Does the best-AUC drift detector also have the best calibration (ECE), "
        "or do they disagree on injected quality degradations?\n"
    )
    lines.append("## Setup\n")
    lines.append(
        f"- Generated {N_BASE} baseline responses with distilgpt2 and "
        f"{N_DEG} degraded responses (refusal / repetition / truncation / verbosity).\n"
        f"- Streamed in random-size chunks, {res['n_windows_total']} sliding windows of 50.\n"
        f"- Detectors: KS on length, KS on entropy proxy, logistic combiner over "
        f"window-mean features (trained on half, evaluated on the other {res['n_windows_test']}).\n"
    )
    lines.append("## Headline numbers (test windows)\n")
    lines.append("| detector | AUC | Brier | ECE |\n|---|---|---|---|\n")
    for k, v in d.items():
        lines.append(f"| {k} | {v['auc']:.3f} | {v['brier']:.3f} | {v['ece']:.3f} |\n")
    lines.append("\n")
    lines.append("## Verdict\n")
    lines.append(f"- Best AUC: **{best_auc[0]}** (AUC={best_auc[1]['auc']:.3f}, ECE={best_auc[1]['ece']:.3f})\n")
    lines.append(f"- Best ECE: **{best_ece[0]}** (AUC={best_ece[1]['auc']:.3f}, ECE={best_ece[1]['ece']:.3f})\n")
    if disagree:
        lines.append(
            "- They **disagree**. The hypothesis holds on this synthetic stream: "
            "ranking detectors by AUC alone would pick a detector whose scores are "
            "systematically mis-scaled, which is exactly the thing that causes "
            "alert thresholds to drift and on-call to mute them.\n"
        )
    else:
        lines.append(
            "- They **agree** on this run. That's weaker evidence than I expected "
            "for the 'calibration matters more than accuracy' claim and is worth "
            "stress-testing with harder perturbation mixes before leaning on it.\n"
        )
    lines.append("\n## Limitations\n")
    lines.append(
        "- All data is synthetic; real degradation modes are messier and correlated.\n"
        "- Window label = majority vote at 50% threshold; different thresholds change "
        "the positive rate and the ECE numerics.\n"
        "- KS statistic is treated directly as a probability. A fairer baseline would "
        "map it through a sigmoid fit on held-out data; that would be a second experiment.\n"
        "- Only three detectors. A real production stack would also include per-feature "
        "z-score detectors and an online isotonic calibrator.\n"
    )
    lines.append("\n## Next\n")
    lines.append(
        "- Add an isotonic / Platt-scaled version of the KS detectors and see how much "
        "of the ECE gap closes. If post-hoc calibration erases the gap, the headline "
        "becomes 'pick any detector but always wrap it in a calibrator.'\n"
        "- Repeat with a non-stationary reference window (rolling baseline).\n"
    )
    with open(OUT_DIR / "findings.md", "w") as f:
        f.writelines(lines)

    print("[done] wrote:")
    print(f"  {OUT_DIR/'results.json'}")
    print(f"  {OUT_DIR/'reliability_diagram.png'}")
    print(f"  {OUT_DIR/'findings.md'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)