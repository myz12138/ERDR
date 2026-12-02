# ERDR

Code, data, and additional experimental results for **Accelerating Dynamic Route Re-solving via Robust Solver Evolution in Automatic Heuristic Design**.

Many materials handling and intralogistics tasks require determining a visiting order for assigned service locations to minimize total travel cost. This task can be modeled as the traveling salesman problem (TSP). Large language model-based automatic heuristic design (AHD) has achieved competitive solution quality through iterative heuristic code generation, evaluation, and refinement. The paper investigates the substantial re-solving inefficiency that arises when these heuristics are reused after location changes, new requests, or request cancellations during execution.

Our empirical analysis suggests that “static-overfitting” contributes to this inefficiency, as evolved solvers may repeatedly explore overlapping local neighborhoods after dynamic changes. Further analysis links this behavior to limitations in evolutionary evaluation and selection. ERDR is a plug-and-play framework that integrates validation-guided reselection and runtime robustness-augmented evaluation into existing AHD pipelines. The former reevaluates candidates on held-out instances to reduce specialization to training instances. The latter supplements the original objective with inter-group variability and tail risk in solving time to favor more stable and efficient search.

Experiments across four AHD methods, multiple TSP scales, and three types of dynamic changes show average re-solving speedups of 2.2× under guided local search (GLS) and 4.4× under iterated local search (ILS). These results support more timely route adjustments in logistics automation.

This repository provides baseline and ERDR workflows for EoH, ReEvo, Hercules, and MEoH, together with data-generation and dynamic-evaluation scripts. Guided local search (GLS) and iterated local search (ILS) are two choices of the underlying search framework.

![Overview of ERDR](./assets/erdr_framework.png)

*Figure 1. ERDR framework.*

## Supplementary Material

The [additional results and analyses document](./ERDR_Additional_Results_and_Analyses/ERDR_Additional_Results_and_Analyses.pdf) provides additional experiments, analyses, and heuristic code examples. This PDF and the code in this repository together form the supplementary materials for the paper.

## Workflow

Choose an AHD backbone and a search framework, then evolve heuristics on static TSP instances using either the baseline pipeline or ERDR. ERDR augments candidate evaluation with runtime robustness and uses held-out instances for validation-guided reselection. The selected heuristics are subsequently reused to optimize the remaining routes after location changes, request arrivals, or request cancellations.

The workflow consists of data preparation, heuristic evolution, and dynamic re-solving evaluation. Each backbone provides configuration files and command-line entry points for these stages.

## Requirements

Use the Python environment and dependencies required by the selected AHD backbone. Shared search dependencies are listed in `requirements-ils.txt`. Before heuristic evolution, configure the provider endpoint, API credential, and model in the `llm` section of the selected training configuration.

## Datasets

The default workflow uses the bundled **TSP200 with 50 instances**, together with Concorde reference solutions. The generation scripts support sizes 50, 100, 200, 500, and 1000. Additional scales must be generated or supplied separately:

```text
data_generate/TSP200_u50/
├── TSP*_u50_concorde.pkl
└── TSP*_u50_concorde_full.json
```

The bundled TSP200 dataset is referenced by the default training and dynamic-evaluation configurations. To regenerate a dataset and its reference solutions, run the following command from `ERDR/` after updating `data_generate/build_tsp_dataset.yaml`:

```bash
python data_generate/generate_uniform_tsp_batches.py --config data_generate/build_tsp_dataset.yaml
```

Dataset regeneration requires a working Concorde executable. Set `concorde.concorde_exe` in `data_generate/build_tsp_dataset.yaml` to the executable path available on the local machine before running the command.

The main dataset-generation parameters are `generation.sizes`, `generation.n_instances`, `generation.seed`, and `concorde.concorde_exe`.

## File Structure

```text
ERDR/
├── README.md
├── assets/
│   └── erdr_framework.png          # ERDR framework illustration
├── data_generate/                  # TSP data and data-generation scripts
│   ├── build_tsp_dataset.yaml
│   └── generate_uniform_tsp_batches.py
└── erdr/                           # Four AHD comparison methods
    ├── EoH-tsp/                    # EoH baseline and EoH + ERDR
    ├── reevo-tsp/                  # ReEvo baseline and ReEvo + ERDR
    ├── Hercules-tsp/               # Hercules baseline and Hercules + ERDR
    └── MEOH-tsp/                   # MEoH baseline and MEoH + ERDR
```

For every baseline, `configs/` contains the experiment settings and `scripts/` contains the three entry points:

- `run_baseline.py` runs the original AHD backbone on static TSP.
- `run_erdr.py` runs the same backbone with ERDR.
- `run_dynamic_evaluation.py` evaluates an evolved solver after dynamic changes.

## Running Commands

Run commands from the `ERDR/` directory. The following example uses EoH; replace `EoH-tsp` with `reevo-tsp`, `Hercules-tsp`, or `MEOH-tsp` as needed. The commands below use GLS; the corresponding ILS entry points and configurations use the `_ils` suffix, such as `run_baseline_ils.py` and `baseline_ils.yaml`. Dynamic evaluation options follow the selected configuration and entry point.

### 1. Static TSP Baseline

```bash
python erdr/EoH-tsp/scripts/run_baseline.py --config erdr/EoH-tsp/configs/baseline.yaml
```

The evolved solver is saved under the `paths.output_dir` specified in `configs/baseline.yaml`.

### 2. ERDR

```bash
python erdr/EoH-tsp/scripts/run_erdr.py --config erdr/EoH-tsp/configs/erdr.yaml
```

The ERDR solver is saved under the `paths.output_dir` specified in `configs/erdr.yaml`.

### 3. Dynamic TSP Re-solving Evaluation

Run the dynamic evaluation after generating the corresponding baseline or ERDR solver:

```bash
python erdr/EoH-tsp/scripts/run_dynamic_evaluation.py --config erdr/EoH-tsp/configs/dynamic_evaluation.yaml --method erdr
```

The paper evaluates location changes, request arrivals, and request cancellations at 20%, 50%, and 80% tour progress. The following command evaluates all three settings on 50 instances:

```bash
python erdr/EoH-tsp/scripts/run_dynamic_evaluation.py --config erdr/EoH-tsp/configs/dynamic_evaluation.yaml --method erdr --n-instance 50 --ratio-sets "0.2,0.5,0.8" --change-types "location_change,request_arrival,request_cancellation"
```

Use `--method baseline` to evaluate the solver produced by `run_baseline.py`. Replace `EoH-tsp` with `reevo-tsp`, `Hercules-tsp`, or `MEOH-tsp` to run the corresponding backbone.

The default model is `gpt-6-luna`. Heuristic evolution calls the configured LLM service; provide a compatible endpoint and API credential before training.

## Important Parameters

| File | Parameters | Description |
| --- | --- | --- |
| `configs/baseline.yaml` | `llm.llm_api_endpoint`, `llm.llm_api_key`, `llm.llm_model` | LLM service used for solver evolution. |
| `configs/baseline.yaml` | `paths.train_pkl`, `paths.output_dir` | Static TSP input and baseline output directory. |
| `configs/erdr.yaml` | `paths.train_pkl`, `paths.output_dir` | Static TSP input and ERDR output directory. |
| `configs/erdr.yaml` | `evaluation.grouped_evaluation` or `evaluation.erdr` | Training/validation grouping and ERDR reselection settings. |
| `configs/dynamic_evaluation.yaml` | `paths.baseline_solver`, `paths.erdr_solver`, `paths.base_pkl` | Solver artifacts and original TSP instances for dynamic evaluation. |
| `configs/dynamic_evaluation.yaml` | `dynamic_evaluation.method`, `change_types`, `ratio_sets`, `n_instance` | Solver variant and dynamic evaluation protocol. |
| `configs/dynamic_evaluation.yaml` | `gls.time_limit_per_instance`, `gls.ite_max` or `gls.iter_limit`, `gls.perturbation_moves` | Re-solving budget and GLS settings. |

The method-specific evolution settings are stored in the `eoh`, `reevo`, `hercules`, or `meoh` section of the selected YAML file. These settings control the population, evolutionary budget, and mutation or operator configuration without changing the command interface.
