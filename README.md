# CHAM-KT Research Code

This repository contains code associated with the CHAM-KT study, *Context-Specific Modeling of Student Histories for Affect-Aware Knowledge Tracing*.

CHAM-KT organizes prior practice according to the target attempt context: a first attempt on an item, an immediate retry, or a delayed return. The study evaluates the approach on ASSISTments and Junyi datasets and compares it with established knowledge-tracing baselines.

## Included code

`train_pykt_cham_baseline_v1.py` trains one PyKT baseline using the sequence-block five-fold protocol used for the CHAM-KT comparisons. Supported models are DKT, AKT, DKVMN, SAKT, LPKT, and QIKT. The script selects the training epoch using an inner validation split, retrains on the full outer training fold, and evaluates the held-out fold.

## Data and dependencies

The training script expects a dataset bundle and a local PyKT checkout. Dataset files are not included. Install the dependencies required by the selected PyKT models and provide the paths through the script arguments. Run `python train_pykt_cham_baseline_v1.py --help` to see the available options.

## Reported results

The manuscript reports five-fold mean AUC values of 0.78108 on ASSIST2012 and 0.85455 on ASSIST Challenge for CHAM-KT. Behavior-only CHAM-KT results are 0.78713 on ASSIST2009 and 0.79461 on the fixed Junyi student subset. These values describe the study's archived experiments and are not reproduced by the baseline runner alone.
