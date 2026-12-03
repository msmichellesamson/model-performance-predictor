# Calibration vs accuracy for drift detectors (work in progress)

**Question.** When comparing simple drift detectors on injected quality degradations, does the best-AUC detector also have the best calibration (ECE), or do they disagree?

**Status.** Script ran but did not finish cleanly: timed out after 300.1s.

**What was tried.** Generate a synthetic corpus of ~2000 'baseline' responses and ~2000 'degraded' responses using a small HF model (distilgpt2) with controlled perturbations: refusal injection, repetition loops, truncation, and verbosity. Compute per-response features (length, token entropy proxy, repetition n-gram ratio, refusal keyword hit). Run three detectors over sliding windows of 50: (a) KS-test on length, (b) KS-test on entropy, (c) logistic regression combining all features trained on half the data. Score each window's degradation probability, then report AUC, Brier score, ECE (10-bin), and a reliability diagram.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights:   0%|          | 0/76 [00:00<?, ?it/s]Loading weights: 100%|██████████| 76/76 [00:00<00:00, 9908.52it/s]
```
