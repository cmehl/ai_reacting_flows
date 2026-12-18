"""Summary of a seed study: the same training repeated with several seeds, each run tested with NNTesting.

The runs are the folders <runs_folder>/seed_<s>/ (written by scripts/H2_0D_1D_BENCH/ann_training_multi_gpu.sh), each
with its test results TESTING_<model>/summary_<case type>.yaml. For each series of test cases (0D ignition, 1D
premixed, ...), the summary gives per run the number of cases and failed cases (and for 0D of unstable cases, failed during the
stability steps after equilibrium only), and the median, mean and maximum over
the cases of the simulation error E_sim [-] and, when the series has them, of the final temperature error
T_final_error_percent [%], ignition delay error tau_ign_error_percent [%], and drifts after equilibrium T_drift [K]
and Y_drift_<species>_percent [%] of the species of drift_species (0D cases with stability_factor > 0); then the median, mean, standard deviation
(population, as the test summaries), minimum and maximum of these values over the runs. The median over the cases is
given because the mean is set by a few diverging cases.
The runs without results for a series (tests not run or killed) are listed in missing_runs, and left out of the
values over the runs.

Written to <runs_folder>/seed_study_summary.yaml and printed.
"""
import glob
import os

import numpy as np
import oyaml as yaml

# Errors of each case summarized over the cases (when the series has them)
ERRORS = ["E_sim", "T_final_error_percent", "tau_ign_error_percent", "T_drift"]


def run_summary(summary):
    """Numbers of cases, failed and unstable cases, median, mean and maximum of ERRORS over the cases of one series of one run."""
    result = {"n_cases": summary["n_cases"], "n_failed": summary["n_failed"]}

    # 0D: cases failed during the stability steps after equilibrium (summaries written before: not given)
    if "n_unstable" in summary:
        result["n_unstable"] = summary["n_unstable"]

    # Errors of the series, with the drifts of the species of drift_species of nn_testing.yaml
    cases = summary.get("cases", [])
    species_drifts = [] if len(cases) == 0 else [key for key in cases[0]["errors"] if key.startswith("Y_drift_")]

    for error in ERRORS + species_drifts:

        # Cases without value (e.g. no ignition) are skipped
        values = [case["errors"][error] for case in summary.get("cases", [])
                  if case["errors"].get(error) is not None]

        if len(values) > 0:
            result[f"{error}_median"] = float(np.median(values))
            result[f"{error}_mean"] = float(np.mean(values))
            result[f"{error}_max"] = float(np.max(values))

    return result


def summarize_seed_study(runs_folder):
    """Summary of the test results of the runs <runs_folder>/seed_<s>/ (see module docstring). Returns it as a dict."""
    # Run folders seed_<s> sorted by seed (not seed_study_summary.yaml of an earlier summary)
    run_folders = [f for f in glob.glob(os.path.join(runs_folder, "seed_*")) if os.path.isdir(f)]
    run_folders = sorted(run_folders, key=lambda f: int(f.split("_")[-1]))

    # Results of each run, per series of test cases
    per_series = {}
    for run_folder in run_folders:
        run_name = os.path.basename(run_folder)

        for summary_file in sorted(glob.glob(os.path.join(run_folder, "TESTING_*", "summary_*.yaml"))):
            case_type = os.path.basename(summary_file)[len("summary_"):-len(".yaml")]
            with open(summary_file) as file:
                summary = yaml.safe_load(file)
            per_series.setdefault(case_type, {})[run_name] = run_summary(summary)

    # Median, mean, standard deviation, minimum and maximum over the runs
    study = {}
    for case_type, runs in per_series.items():
        keys = list(next(iter(runs.values())).keys())
        over_runs = {}
        for key in keys:
            values = [run[key] for run in runs.values() if key in run]
            over_runs[key] = {"median": float(np.median(values)), "mean": float(np.mean(values)),
                              "std": float(np.std(values)), "min": float(np.min(values)), "max": float(np.max(values))}

        # Runs without summary of this series
        missing_runs = [os.path.basename(f) for f in run_folders if os.path.basename(f) not in runs]

        study[case_type] = {"n_runs": len(runs), "missing_runs": missing_runs, "over_runs": over_runs, "runs": runs}

    with open(os.path.join(runs_folder, "seed_study_summary.yaml"), "w") as file:
        yaml.dump(study, file, default_flow_style=False, sort_keys=False)

    # Table of each series: one row per run, then the median, mean and standard deviation over the runs
    for case_type, series in study.items():
        keys = list(series["over_runs"].keys())
        print(f"\n{case_type}: {series['n_runs']} runs")
        if len(series["missing_runs"]) > 0:
            print(f"WARNING: no results for {', '.join(series['missing_runs'])} (tests not run or killed)")
        print(f"{'run':<12}" + "".join(f"{key:>32}" for key in keys))
        for run_name, run in series["runs"].items():
            print(f"{run_name:<12}" + "".join(f"{run.get(key, float('nan')):>32.4g}" for key in keys))
        for stat in ["median", "mean", "std"]:
            print(f"{stat:<12}" + "".join(f"{series['over_runs'][key][stat]:>32.4g}" for key in keys))

    return study
