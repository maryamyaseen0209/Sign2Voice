Sign2Voice-PK  |  Windows instructions

Extract Sign2Voice_Final (3).zip. Put the entire PaperRunner folder inside
the folder that already contains run.bat, src, configs, data and research_upgrade.
The layout should be

    Sign2Voice_Final/run.bat
    Sign2Voice_Final/PaperRunner/START_EXPERIMENTS.bat
    Sign2Voice_Final/PaperRunner/run_experiments.py
    Sign2Voice_Final/PaperRunner/refresh_paper.py

Double-click START_EXPERIMENTS.bat. Use one window at a time.
1  Checks the data and imports. If Python packages are missing, press S to
   create an isolated .paper_env, install packages and then choose 1 again.
   A working Python installation is needed. Use the project environment if
   possible to keep package versions comparable. S installs available builds
   and does not guarantee a GPU build. CUDA is selected when available.
2  Runs one complete experiment without the Transformer. Wait for a line
   starting with Saved No_Transformer. An epoch is one pass through the training
   data. Validation F1 determines the best checkpoint. Early stopping is normal.
3  Runs the remaining main experiments in sequence. Select 3 again to continue
   if the computer stopped. A partial model starts over, completed runs are skipped.
4  Exports results and prints the path of the new index.html. Double-click that
   file to see tables and charts. You can use 4 after any completed experiment.
5  Shows the remaining queue.
6, 7 and 8 let you run smaller groups. 9 is optional and separate from 3.

Run list for your supplied ZIP
* 7 architecture or training changes, including No_Transformer
* 6 matched comparisons including two adapted models
* 4 new HGN-5 training seeds (21, 63, 84 and 105). Seed 42 is already saved.
* Optional 2 comparisons with the original training policy on the v3 split

These are fixed-split training runs. They do not perform five-fold cross-validation,
rebuild bootstrap tests or train HGN-4 on additional seeds. All HGN-0 to HGN-5
feature results in the archive are reused. The two original-policy comparisons
can be added by choosing 9 and then 4.

Where to look
PaperRuns/runs/ contains new checkpoints and result files by experiment.
PaperRuns/research_upgrade/phase3/architecture_ablation_results.csv  -> Table 7
PaperRuns/research_upgrade/phase4/baseline_comparison_v3.csv         -> Tables 3 and 4
PaperRuns/research_upgrade/phase5/multiseed_results.csv             -> Table 8
PaperRuns/research_upgrade/phase7_refresh*/index.html                -> latest preview

The script reads the original source and data. It copies the saved research
tables into PaperRuns on first use. It preserves names and seed IDs when it
merges new results. Close the results CSVs in Excel before running. Do not
combine this menu with the original run.bat for the same study. Rename PaperRuns
to archive it before changing source data or training settings. The old results
remain in the original project. To refresh, always use 4 in this menu.

For the paper
Use the separate mobile and webcam Macro-F1 scores. The external mean gives
equal weight to mobile (67 labels) and webcam (61). The baseline runner is
preserved as supplied. Its plain recurrent, raw CNN and plain Transformer
forward methods do not apply the fitted temperature, so avoid interpreting
their confidence metrics as calibrated. The inherited v2/v3 figures 7 and 9
are copied unchanged. The secondary analyses in Tables 5, 9, 10, 11 and 12
refer to their saved experiment sets and do not expand to every new model.
The runner leaves the manuscript and existing web app untouched.

For VS Code, from Sign2Voice_Final with your project environment selected
python PaperRunner/run_experiments.py check
python PaperRunner/run_experiments.py first
python PaperRunner/run_experiments.py all
python PaperRunner/run_experiments.py refresh
