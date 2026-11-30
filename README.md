# Deep Learning Tau Tagger for $H \to \tau\tau$ Analysis

Code for my final-year Physics BSc dissertation at the University of Warwick (supervised by Kathrin Becker), investigating a three-stage neural network framework to separate rare $H \to \tau\tau$ signal events from major backgrounds in simulated ATLAS datasets

## Overview

This repository contains the core scripts and configuration files used for data loading, model training, evaluation, and interpretability analysis:

* **Three-stage neural network architecture:** Object, event, and combined tagger models built in PyTorch to distinguish $H \to \tau\tau$ from $Z \to \ell\ell$ and $Z \to \tau\tau$ backgrounds across 7.65M simulated ATLAS events
* **Data pipeline:** Event reading and preprocessing using `uproot` and `Awkward Array` alongside NumPy, Pandas, and SciPy
* **Class imbalance & weighting:** Downsampling with weight conservation to preserve physical event yields
* **Configurable training & evaluation:** JSON-driven training setup with `scikit-learn` metrics, overtraining checks, permutation importance, and SHAP feature attribution

## Key Results

* **Discrimination:** Combined tagger achieved an AUC of **0.971** against $Z \to \ell\ell$
* **Sensitivity:** Raised expected Asimov significance from **0.400** (cut-based baseline) to **1.280**
* **Interpretability:** Overtraining checks, permutation importance, and SHAP confirmed the models relied on physically meaningful features such as impact-parameter significance
