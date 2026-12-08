import sys

from ai_reacting_flows.ann_model_generation.seed_study import summarize_seed_study

# Test results of the runs <runs folder>/seed_<s>/ of ann_training_multi_gpu.sh: <runs folder>/seed_study_summary.yaml
# python seed_study_summary.py [runs folder, default RUNS]
runs_folder = sys.argv[1] if len(sys.argv) > 1 else "RUNS"
summarize_seed_study(runs_folder)
