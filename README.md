# DNCO-HLS Fault Vulnerability Reproducibility

This flat repository implements the computational workflow described in the manuscript **“High-Performance Fault Injection Analysis Through Deep Network–Based Optimizer Modeling.”** It is organized deliberately without source-code folders so that every file can be placed directly at the GitHub repository root.

## Scope

The implementation reproduces the manuscript's central pipeline:

1. represent each HLS-generated RTL implementation as a graph;
2. encode RTL/logic element type, connectivity, primary-I/O association, delay, and replica information;
3. use FI-derived **CER, DER, SER, and HER** as regression targets;
4. reserve **10%** of designs as an untouched independent test set;
5. perform **5-fold cross-validation** on the remaining 90%;
6. train separate three-layer adjacency-aware deep regression models with **ReLU**, **global max pooling**, and **MSE** loss;
7. apply **Cuckoo Search Optimization (CSO)** to learning rate, hidden units (64/128), dropout, and weight decay;
8. apply logarithmic training for CER, adaptive learning-rate reduction after a plateau, and early stopping;
9. report fold-level R²/MSE, 95% confidence intervals, independent-test predictions, and FI-versus-inference scaling.

The manuscript states that the network has “818 input nodes.” Because the paper does not define 818 independent node attributes, this repository treats **818 as a maximum-node/reference graph size**, while each RTL element uses a compact, explicitly documented structural feature vector. The learner itself is sparse and therefore does not require zero-padding every design to 818 nodes. This point should be clarified in the revised Methods section rather than silently guessed.

## Important reproducibility boundary

The manuscript provides the design count (1,022), target definitions, split strategy, architecture, optimization approach, and timing narrative, but it does **not** contain the original 1,022 RTL/netlist files or the row-level FI campaign log. Exact reproduction of the manuscript's numerical tables therefore requires those original artifacts.

For execution testing only, `generate_design_space.py` can create a deterministic **synthetic demo** design space. Demo graphs and demo FI labels are marked `synthetic_demo=true` and **must not be presented as the experimental data supporting the paper**.

## Repository files

- `reproduce.py` — single-command workflow.
- `generate_design_space.py` — synthetic, clearly labelled DMR/HLS demonstration generator.
- `rtl_graph.py` — graph construction, structural Verilog subset parser, adjacency export, one-hot node features.
- `fault_injection.py` — FI log aggregation into CER/DER/SER/HER and demo-only synthetic campaign generator.
- `dataset_builder.py` — dataset validation, independent split, 5-fold CV, graph batching.
- `dnco_model.py` — three-layer adjacency-aware DNCO regression network.
- `cuckoo_search.py` — Levy-flight CSO hyperparameter optimizer.
- `train_dnco.py` — CSO tuning, cross-validation, independent-test evaluation, model export.
- `evaluate_dnco.py` — R²/MSE/RMSE/MAE calculation for saved predictions.
- `statistics_analysis.py` — fold-level mean, SD, 95% CI, and paired-test helper.
- `speedup_analysis.py` — transparent recalculation of the manuscript scaling table.
- `test_pipeline.py` — deterministic unit/smoke tests.
- `config.yaml` — manuscript-aligned and quick-run parameters.
- `requirements.txt` — Python dependencies.
- `CODE_AVAILABILITY.md` — manuscript-ready code-availability text with a non-fabricated DOI placeholder.
- `REVIEWER_RESPONSE.md` — response text for the editorial code-deposition requirement.
- `MANUSCRIPT_ALIGNMENT.md` — method-to-code traceability plus numerical inconsistencies that should be corrected before resubmission.
- `CITATION.cff` — citation metadata without an invented DOI.

## Environment

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Verify the code before any experiment

```bash
python test_pipeline.py
```

Expected output:

```text
All tests passed.
```

## Fast reviewer/demo run

```bash
python reproduce.py --preset quick
```

This creates a small deterministic demo dataset, tunes/trains all four targets, evaluates the independent split, calculates cross-validation confidence intervals, and recalculates the timing table.

## Manuscript-aligned run with the original experimental artifacts

Prepare:

- `designs.jsonl`: one graph record per HLS-generated RTL design;
- `fi_metrics.csv`: one row per design with columns `design_id,CER,DER,SER,HER`.

Then execute:

```bash
python reproduce.py --preset paper --designs designs.jsonl --metrics fi_metrics.csv --seed 42
```

The paper preset uses the stated 1,000-epoch ceiling, 100-epoch early-stopping patience, 10-epoch LR-plateau patience, 5-fold development validation, and 10% independent test set.

## Expected output files

The run writes files directly to the repository working directory (no output folder is required):

- `dnco_CER.pt`, `dnco_DER.pt`, `dnco_SER.pt`, `dnco_HER.pt`;
- `dnco_*_test_predictions.csv`;
- `dnco_fold_metrics.csv`;
- `dnco_test_metrics.csv`;
- `dnco_statistical_summary.csv`;
- `dnco_speedup.csv`;
- `dnco_run_metadata.json`.

## FI input contract

If row-level fault injection logs are available, first aggregate them:

```python
from fault_injection import aggregate_fault_log
aggregate_fault_log("fault_log.csv", "fi_metrics.csv")
```

The input log must contain `design_id` and `outcome`, where `outcome` is one of `critical`, `detected`, `silent`, `hang`, or `benign`.

## Determinism and leakage prevention

A single seed controls shuffling, independent-test selection, cross-validation partitions, network initialization, and CSO initialization. The test set is created before cross-validation and is never used for candidate scoring, early stopping, or CSO fitness.

## Code deposition required by the editor

The editor's requirement is about a **DOI for the code deposit**, not a DOI for the still-under-review article. A GitHub URL alone does not satisfy that wording. After the repository is finalized, create a tagged GitHub release and archive that release in a DOI-assigning repository such as Zenodo. Then replace the placeholder in `CODE_AVAILABILITY.md` and the revised manuscript with the real Zenodo DOI. No DOI is invented in this repository.

## No license file

No license file is included, in accordance with the requested repository structure. Absence of a license normally means third parties do not automatically receive reuse rights; the editorial office may still require a license depending on journal policy.
