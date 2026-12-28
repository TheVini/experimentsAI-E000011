# E000011-r2 — Muon vs AdamW with a Wav-KAN head and ternary weights on CIFAR-10 (revised version)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000011 |
| Techniques | Muon optimizer, Wav-KAN, ternary weights, straight-through estimator |
| References | [1], [2], [3], [4], [5], [6] |
| Pros / cons | + Muon is never worse than AdamW in any family under the stricter protocol (+0.21, +0.42, +0.89 pp); Ternary network gains +0.89 pp (Holm p < 0.0001); Same code and data as v1, so the change isolates the effect of the tuning protocol / − v1's large Wav-KAN-head gain (+1.18 pp) was mostly a tuning effect (now +0.42 pp, equivalent); v1's Muon penalty on ternary reversed sign, so v1's sign was unreliable; Seeds vary only initialization, order and augmentation on one CIFAR-10 split; one small CNN; Muon 1.2x slower per run |
| Potential benefits | Shows that lightly tuned AdamW baselines overstate optimizer gains; a fair tuning protocol cuts a headline +1.18 pp to +0.42 pp |
| Processing time | 03:54:20 |
| Conclusion | With equal tuned hyperparameters, independent draws, full-length tuning and three tuning seeds (one small CNN, CIFAR-10, 30 epochs), Muon gave small gains over AdamW in all three families: +0.21 pp (dense head) and +0.42 pp (Wav-KAN head), both equivalent within ±1 pp, and +0.89 pp on the ternary network (not shown equivalent), so version 1 is not replicated: its +1.18 pp for the Wav-KAN head shrank to +0.42 pp and its -0.59 pp for the ternary network reversed sign |
| Concluded on | 2026-12-23 |
| Fields that may benefit | optimization, image classification |
| Relevance at conclusion | 2.53N 1.5 · E 4 · R 2.5 · T 1.25 · A 2 · C 3.5 |
| Relevance at last commit | 2.53N 1.5 · E 4 · R 2.5 · T 1.25 · A 2 · C 3.5 |
| DOI (Zenodo) | [10.5281/zenodo.25579579](https://doi.org/10.5281/zenodo.25579579) (all versions); v1.0.1: [10.5281/zenodo.25701636](https://doi.org/10.5281/zenodo.25701636); v1.0.0: [10.5281/zenodo.25579580](https://doi.org/10.5281/zenodo.25579580) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000011](https://huggingface.co/datasets/Vigomba/experimentsAI-E000011) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000011-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.60 to 2.53 (A 2.5 to 2.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-23 · ERS at conclusion: 2.53 · ERS at last commit: 2.53 · Total processing time: 03:58:44 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000011, whose results stay unchanged as version 1 · Plan pre-registered by commit `fc449ee` (pushed to `origin/exp/E000011-r2` before the first tuning or final run).

## Why this revision exists

The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that version 1 could favour Muon: Muon had one more tuned hyperparameter than AdamW (`aux_lr`) and a wider learning-rate range; tuning used one seed, 12 draws shared by arms of the same optimizer, and a 15-epoch proxy for 30-epoch final runs, so the +1.18 pp on the Wav-KAN head may include a tuning advantage. This revision keeps the question and the six arms and removes those weaknesses.

## 1. Intention and hypothesis

**Question.** Does the v1 result survive a stricter protocol? V1: Muon +1.18 pp on the Wav-KAN-head CNN, +0.51 pp (equivalent) on the dense-head CNN, -0.59 pp on the ternary CNN, on CIFAR-10.

**What changes (the protocol, not the question).**
1. Every arm tunes exactly **4** hyperparameters: AdamW arms now also tune `1 - beta2` (Muon arms keep AdamW's betas fixed in their auxiliary AdamW and tune `aux_lr`).
2. **Independent** tuning draws per arm (each arm has its own random stream; v1 shared them), 12 trials per arm as in v1.
3. **Tuning runs as long as the final runs:** 30 epochs (v1: 15).
4. **3 tuning seeds:** all 12 trials run with seed 1000 on the 45k/5k validation split; the best 3 trials of each arm are re-run with seeds 1001 and 1002, each with its own validation split (permutation seeds 12346, 12347); the winner is the best mean validation accuracy over the 3 seeds.

**Hypotheses (same family as v1, Holm over 3).**
- **H1:** for each of dense-head CNN (`mlp`), Wav-KAN-head CNN (`kan`) and ternary CNN (`tern`), mean CIFAR-10 test accuracy with Muon differs from that with AdamW by at least **1.0 pp** (two-sided). **Prediction from v1:** `kan` better by about 1 pp, `mlp` equivalent, `tern` slightly worse.
- **H0:** a difference beyond ±1.0 pp is rejected only if TOST at α = 0.05 shows the true difference lies inside it; otherwise "inconclusive".
- **Replication criterion (decided now):** version 1 is *replicated* if the confirmatory verdict (Muon better / AdamW better / equivalent / inconclusive) agrees with v1 in at least 2 of the 3 families, and *not replicated* otherwise. The family-by-family comparison with v1 is reported either way.
- **Exploratory (uncorrected, labelled):** whether the Muon effect in `kan` and `tern` differs from that in `mlp`; tuning spread.

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, per-channel normalization, reflect-pad-4 random crop + horizontal flip on GPU). The test set is fixed (the standard one) and used only in final runs; tuning uses 45k/5k validation splits that differ per tuning seed. **Limit:** the final runs cannot vary the data split (standard train and test sets), so their 10 seeds vary initialization and the order and augmentation of the data only.

### 2.2 Models (same trunk for all)
Conv 64-64-128-128 (BatchNorm, ReLU, 2×2 max-pool after blocks 2-4), global average pooling, a 2-layer head, a linear classifier; channels-last, bf16 autocast: `mlp` (dense head width 256), `kan` (Wav-KAN head width 128, parameter-matched), `tern` (BitNet b1.58 absmean ternary conv2-4 and head, straight-through estimator). As in E000011.

### 2.3 Optimizers (the treatment)
AdamW on all parameters, or Muon (Newton-Schulz, 5 steps, Nesterov 0.95, decoupled weight decay) on conv2-4 kernels, dense head weights and Wav-KAN amplitude matrices (latent weights for `tern`) with AdamW (`aux_lr`, no weight decay) on the rest. Same OneCycle-shaped schedule for every arm. As in E000011.

### 2.4 Tuning (equal budget)
12 random-search trials per arm, 30 epochs, independent draws, 3 tuning seeds as described above. AdamW: lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3], `1 - beta2` log-U[1e-3, 1e-1]. Muon: lr log-U[2e-3, 2e-1], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3], `aux_lr` log-U[3e-4, 1e-2]. Final runs: 30 epochs, full train set, 10 seeds (0-9), last-epoch test accuracy, best configuration per arm.

### 2.5 Metrics
**Primary:** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run, divergences (scored at chance 10%, kept), tuning spread.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory: `mlp_muon − mlp_adamw`, `kan_muon − kan_adamw`, `tern_muon − tern_adamw`: Welch two-sided, 95% CI, Cohen's d, Holm over the 3, TOST margin ±1.0 pp. Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000011-r2-muon-kan-ternary
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 is downloaded on first use (about 163 MB).

### 2.8 Environment
Pinned `uv.lock`; Windows 11 + WSL2 Ubuntu 24.04, RTX 3060 12 GB, torch 2.16.0. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). Test accuracy after the last of 30 epochs, 10 seeds per arm, 12 tuning trials per arm at full length, top 3 confirmed with 3 tuning seeds; no divergences.

### 3.1 Main result (Muon minus AdamW, accuracy points; Welch; Holm over 3; TOST margin ±1.0 pp)

| Family | arm accuracy (Muon / AdamW, %) | r2 Δ (pp) [95% CI] | d | p (Holm) | p (TOST) | r2 verdict | v1 Δ (pp) | v1 verdict |
|---|---|---|---|---|---|---|---|---|
| dense head (`mlp`) | 89.56 / 89.35 | +0.21 [+0.08, +0.34] | +1.56 | 0.0052 | < 0.0001 | equivalent | +0.51 | equivalent |
| Wav-KAN head (`kan`) | 87.36 / 86.95 | +0.42 [+0.17, +0.67] | +1.58 | 0.0052 | 0.0001 | equivalent | +1.18 | Muon better |
| ternary (`tern`) | 89.20 / 88.31 | +0.89 [+0.71, +1.06] | +4.91 | < 0.0001 | 0.0934 | Muon better (not equivalent) | -0.59 | equivalent (AdamW slightly better) |

**Not replicated** by the pre-registered criterion: 1 of 3 verdicts agrees (dense head). The Wav-KAN-head gain falls from +1.18 to +0.42 pp and the ternary effect changes sign.

### 3.2 Exploratory (uncorrected, labelled as such)
- Difference of Muon effects relative to the dense CNN: Wav-KAN +0.21 pp (SE 0.13, p = 0.12, not different); ternary +0.68 pp (SE 0.10, p < 0.0001). In v1 the Wav-KAN difference was +0.67 pp and the ternary one -1.10 pp.
- Tuning spread: median validation accuracy of the 12 trials is similar for the two optimizers (KAN 83.77 Muon / 83.87 AdamW; dense 88.22 / 88.05; ternary 87.22 / 86.24), unlike v1 where Muon medians were 2-3 pp higher.
- Muon wall time per run is 1.1-1.2 times AdamW's (eager PyTorch).

### 3.3 Negative and unexpected findings
- Version 1's Muon penalty on the ternary network reversed sign: the AdamW advantage there came from the tuning protocol, not from the optimizer.
- Version 1's "Muon is less sensitive to the draw" result disappears once both arms tune the same number of hyperparameters at full length.

### 3.4 Threats to validity
- **What the seeds vary.** The 10 final seeds vary initialization, data order and augmentation on the one standard CIFAR-10 train/test split; the intervals therefore describe training randomness, not other datasets, splits or architectures. The validation split varies with the tuning seed.
- **Tuning.** 12 independent trials per arm at the full 30 epochs, but only the best 3 per arm are confirmed with 3 tuning seeds (a screening design chosen to bound the cost); a good configuration ranked below the top 3 on one seed is lost. Muon keeps a wider learning-rate range than AdamW; both arms tune 4 hyperparameters.
- **Independent tuning draws per arm.** Every arm drew its own 12 random configurations (seeded per arm), so the arms did not share draws; the top 3 per arm were re-run with 2 more tuning seeds.
- **Scope.** One small CNN trunk, one dataset (CIFAR-10), bf16, a fixed 30-epoch schedule; equal epochs, not equal wall-clock (Muon is slower in eager PyTorch). Conclusions apply to this setting only.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`. A 1-epoch smoke test per arm may precede it (logged, counted, accuracy unused).
- **Replication.** This revision answers one question (does v1 survive); a result that differs from v1 is reported as such, with both versions kept.

### 3.5 Findings registered
- **F-081 (negative):** Wav-KAN-head gain +0.42 pp (CI [+0.17, +0.67], Holm p = 0.0052), equivalent within ±1 pp, against +1.18 pp in v1; revises F-029.
- **F-082 (negative):** the Muon effect on the ternary CNN reverses sign: +0.89 pp (CI [+0.71, +1.06], Holm p < 0.0001) against -0.59 pp in v1.
- **F-083 (negative):** the v1 pattern of Muon being less sensitive to the sampled configuration disappears under equal tuning.

## 4. Paper draft

**Abstract.** Version 1 found Muon 1.18 pp better than AdamW for a CIFAR-10 CNN with a Wav-KAN head and 0.59 pp worse for a ternary-weight CNN, with Muon given one more tuned hyperparameter and half-length tuning. With equal tuned hyperparameters, independent draws, full-length tuning and three tuning seeds, Muon is better by 0.21, 0.42 and 0.89 pp (dense, Wav-KAN, ternary); only the first two are equivalent within 1 pp. Version 1 is not replicated.

**Discussion.** Part of an optimizer's headline gain can be a tuning-protocol effect: equalizing the number of tuned hyperparameters and tuning at the final length cut the Wav-KAN-head gain by 64% and reversed the ternary result. Muon remains slightly better everywhere, so the practical conclusion is a small, consistent gain at 1.1-1.2 times the run time.

**Conclusion.** Treat Muon as a modest improvement for small CIFAR-10 CNNs, not as a fix for KAN heads; compare optimizers only with equal tuning effort.

## 5. Relevance score

Both dates: 2026-12-23. ERS = **2.53** (N 1.5, E 4.0, R 2.5, TRL 3 -> T 1.25, A 2.0, C 3.5). Re-scored on 2026-12-27 (was 2.60): A applicability 2.5 to 2.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Muon with INT8/INT6 quantization-aware training is compared with AdamW on language models (arXiv:2605.25966); no search hit combined Muon with ternary weights or a KAN head on CIFAR-10 (2026-12-22, snippet-level, absence not proven). This run is also a revision of our own E000011, so novelty is limited to the stricter protocol. |
| E evidence | 4.0 | 10 seeds per arm, six arms, 12 trials at full length per arm plus 3-seed confirmation of the top 3, Holm and TOST. Muon is better on ternary (+0.89 pp, CI [+0.71, +1.06], d = 4.9, Holm p < 0.0001) and within the margin on dense (+0.21) and KAN (+0.42); the sign of the ternary effect and the size of the KAN effect differ from v1 (1 of 3 verdicts agree). Seeds vary only initialization, order and augmentation on one fixed split. |
| R reproducibility | 2.5 | Pinned uv.lock, committed code and configs, plan pushed before the first run (commit fc449ee), public dataset, about 4 h on one consumer GPU; not run from a clean clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 2.0 | Practical message: with a fair tuning budget Muon gives small gains (+0.2 to +0.9 pp) on a small CIFAR-10 CNN; the large KAN-head gain reported in v1 was mostly a tuning effect. Re-scored on 2026-12-27 from 2.5 to 2.0: the large Wav-KAN gain of version 1 was mostly a tuning effect and the revised gains are +0.2 to +0.9 pp on one small CNN, so the practical message is weaker than the 2.5 that version 1 earned. |
| C timeliness | 3.5 | Muon, KANs and ternary networks are all active topics. |

Search queries: "Muon optimizer ternary quantization-aware training BitNet CIFAR-10 AdamW comparison"; "Muon optimizer Kolmogorov-Arnold network head convolutional CIFAR-10".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000008 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.33 |
| E000008-r2 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 4.0 | 2.40 |
| E000009 | 0.5 | 4.0 | 2.5 | 3 | 1.25 | 1.5 | 2.0 | 2.05 |
| E000010 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 3.0 | 2.03 |
| E000011 | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 2.5 | 3.5 | 2.60 |
| **E000011-r2 (this)** | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.5 | 2.53 |

- WARN: T: justification text identical to E000008  [+3 more previous experiments]
- WARN: R: sentence identical to E000008-r2: "not run from a clean clone, not bit-deterministic...."
- WARN: T: justification text identical to E000008-r2

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000011.
