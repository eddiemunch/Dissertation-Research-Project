import os
import sys
import time
import json
import pickle
import argparse

import numpy as np
import pandas as pd
import awkward as ak
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "TRAINING_MODE": "Combined_Tagger",
    "CLASSES": ['Other', 'Zll', 'Ztt', 'Higgs'],
    "FAST_TEST_MODE": False,
    "BATCHSIZE": 4096,
    "N_EPOCHS": 30,
    "USE_MMC_MASS": True,
    "USE_COLL_MASS": False,
    "USE_MET": True,
    "EARLY_STOPPING_PATIENCE": 10,
    "EARLY_STOPPING_MIN_DELTA": 1e-5
}

class CombinedTagger(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CombinedTagger, self).__init__()
        # Widened first layer to handle 22 features
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.PReLU(), nn.BatchNorm1d(128), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.PReLU(), nn.BatchNorm1d(64), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.PReLU(), nn.BatchNorm1d(32),
            nn.Linear(32, 16), nn.PReLU(), nn.BatchNorm1d(16),
            nn.Linear(16, output_dim)
        )
    def forward(self, x): 
        return self.net(x)

def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: '{filepath}' not found. Run analysis first.")
    
    print(f"Loading {filepath}...")
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def extract_combined_features(sample_list, label_val, samples, masks, config, feature_labels):
    X_out, y_out, w_out = [], [], []
    for name in sample_list:
        if name not in samples or len(samples[name]) == 0: 
            continue
        data = samples[name]
        mask = masks[name]['no_sel']
        
        arrays_to_stack = [
            # Base Event Kinematics
            ak.to_numpy(data['lep0_tight_pt_NOSYS'][mask]),
            ak.to_numpy(data['lep0_tight_eta_NOSYS'][mask]),
            ak.to_numpy(data['lep1_tight_pt_NOSYS'][mask]),
            ak.to_numpy(data['lep1_tight_eta_NOSYS'][mask]),
            ak.to_numpy(data['ditau_dR_NOSYS'][mask]),
            ak.to_numpy(data['higgspt_NOSYS'][mask]),
        ]

        # Conditional Event Kinematics
        if config["USE_MET"]:
            arrays_to_stack.append(ak.to_numpy(data['met_NOSYS'][mask]))
            
        if config["USE_MMC_MASS"]:
            arrays_to_stack.append(ak.to_numpy(data['mmc_mlm_mass_NOSYS'][mask]))
            
        if config["USE_COLL_MASS"]:
            arrays_to_stack.append(ak.to_numpy(data['coll_approx_x1_NOSYS'][mask]))
            arrays_to_stack.append(ak.to_numpy(data['coll_approx_x2_NOSYS'][mask]))

        # Jets Extraction
        try:
            jets_pt_vec = data['jet_pt_NOSYS'][mask]
            j0pt = ak.to_numpy(ak.fill_none(ak.pad_none(jets_pt_vec, 1)[:, 0], 0))
            njets = ak.to_numpy(data['njets30_NOSYS'][mask])
        except Exception as e:
            print(f"Warning: Issue extracting jets for {name}: {e}. Defaulting to zeros.")
            j0pt = np.zeros_like(arrays_to_stack[0])
            njets = np.zeros_like(arrays_to_stack[0])
            
        arrays_to_stack.extend([j0pt, njets])

        # Lep0 Track Parameters (5 features)
        try:
            arrays_to_stack.extend([
                ak.to_numpy(data['lep0_tight_phi_NOSYS'][mask]),
                ak.to_numpy(data['lep0_d0_NOSYS'][mask]),
                ak.to_numpy(data['lep0_d0sig_NOSYS'][mask]),
                ak.to_numpy(data['lep0_z0sintheta_NOSYS'][mask]),
                ak.to_numpy(data['lep0_z0sinthetasig_NOSYS'][mask])
            ])
        except Exception as e:
            print(f"Warning: Issue extracting Lep0 track params for {name}: {e}. Defaulting to zeros.")
            arrays_to_stack.extend([np.zeros_like(arrays_to_stack[0]) for _ in range(5)])

        # Lep1 Track Parameters (5 features)
        try:
            arrays_to_stack.extend([
                ak.to_numpy(data['lep1_tight_phi_NOSYS'][mask]),
                ak.to_numpy(data['lep1_d0_NOSYS'][mask]),
                ak.to_numpy(data['lep1_d0sig_NOSYS'][mask]),
                ak.to_numpy(data['lep1_z0sintheta_NOSYS'][mask]),
                ak.to_numpy(data['lep1_z0sinthetasig_NOSYS'][mask])
            ])
        except Exception as e:
            print(f"Warning: Issue extracting Lep1 track params for {name}: {e}. Defaulting to zeros.")
            arrays_to_stack.extend([np.zeros_like(arrays_to_stack[0]) for _ in range(5)])

        # Stack dynamically
        X_i = np.stack(arrays_to_stack, axis=1)
        y_i = np.full(len(X_i), label_val)
        w_i = ak.to_numpy(data['weight_total_NOSYS'][mask])
        
        X_out.append(X_i)
        y_out.append(y_i)
        w_out.append(w_i)
        
    if not X_out: 
        return np.empty((0, len(feature_labels))), np.array([]), np.array([])
    return np.concatenate(X_out), np.concatenate(y_out), np.concatenate(w_out)

def downsample(X, y, w, max_n):
    if len(y) > max_n:
        idx = np.random.choice(len(y), max_n, replace=False)
        scale_factor = len(y) / max_n
        return X[idx], y[idx], w[idx] * scale_factor
    return X, y, w

def reweight(w):
    total = np.sum(w)
    if total > 0: 
        return w * (1000.0 / total)
    return w

def setup_features(config):
    feature_labels = ['lep0_pt', 'lep0_eta', 'lep1_pt', 'lep1_eta', 'dr_ll', 'pt_tot']

    if config["USE_MET"]:
        feature_labels.append('met_et')

    if config["USE_MMC_MASS"]:
        feature_labels.append('mmc_m')

    if config["USE_COLL_MASS"]:
        feature_labels.extend(['coll_x0', 'coll_x1'])

    feature_labels.extend(['jet0_pt', 'n_jets'])

    # Lep0 Object Features
    feature_labels.extend(['lep0_phi', 'lep0_d0', 'lep0_d0sig', 'lep0_z0sintheta', 'lep0_z0sinthetasig'])
    # Lep1 Object Features
    feature_labels.extend(['lep1_phi', 'lep1_d0', 'lep1_d0sig', 'lep1_z0sintheta', 'lep1_z0sinthetasig'])
    
    return feature_labels

def plot_correlation_matrix(X, y, feature_labels, outfolder):
    print("[Analysis] Generating Correlation Matrix...")
    df_corr = pd.DataFrame(X, columns=feature_labels)
    df_corr['Target_Class'] = y 

    corr_matrix = df_corr.corr()

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, annot=False, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Correlation Matrix (Combined Event + Object Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(outfolder, "correlation_matrix.png"))
    plt.close()

def safe_roc(y_true, y_score, weights, label, color, style='-'):
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=weights)
        sorted_index = np.argsort(fpr)
        fpr = np.array(fpr)[sorted_index]
        tpr = np.array(tpr)[sorted_index]
        sc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{label} (AUC={sc:.3f})', color=color, linestyle=style, lw=2)
        return float(sc)
    return 0.0

def evaluate_and_plot(model, X_train_t, X_test_t, y_train, y_test, w_train, w_test, w_orig_test,
                      y_train_t, y_test_t, w_test_t, criterion, outfolder, feature_labels, classes, benchmark_metrics,
                      train_losses=None, val_losses=None):
    """Evaluates the model and generates all plots."""
    print("[Analysis] Evaluating Model and Compiling Metrics...")
    model.eval()
    with torch.no_grad():
        preds_test = torch.softmax(model(X_test_t), dim=1).cpu().numpy()
        preds_train = torch.softmax(model(X_train_t), dim=1).cpu().numpy()

    # 1. Confusion Matrix & Accuracy
    y_pred_cls = np.argmax(preds_test, axis=1)
    cm = confusion_matrix(y_test, y_pred_cls, sample_weight=w_test, normalize='true')
    plt.figure(figsize=(8,7))
    sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title("Confusion Matrix (Combined Tagger)")
    plt.savefig(os.path.join(outfolder, "confusion_matrix.png"))
    plt.close()

    accuracy = np.average(y_pred_cls == y_test, weights=w_test)
    unweighted_accuracy = np.mean(y_pred_cls == y_test)
    benchmark_metrics["Test_Accuracy_Weighted"] = float(accuracy)
    benchmark_metrics["Test_Accuracy_Unweighted"] = float(unweighted_accuracy)
    
    # Classification Report
    report = classification_report(y_test, y_pred_cls, target_names=classes, sample_weight=w_test, output_dict=True, zero_division=0)
    for class_name in classes:
        if class_name in report:
            benchmark_metrics[f"{class_name}_Precision"] = float(report[class_name]["precision"])
            benchmark_metrics[f"{class_name}_Recall"] = float(report[class_name]["recall"])
            benchmark_metrics[f"{class_name}_F1"] = float(report[class_name]["f1-score"])
    
    benchmark_metrics["Macro_F1_Unweighted"] = float(classification_report(y_test, y_pred_cls, target_names=classes, output_dict=True, zero_division=0)["macro avg"]["f1-score"])

    # --- AGGREGATE PLOT DATA ---
    plot_data = {}
    plot_data['cm'] = cm
    plot_data['classes'] = classes
    
    if train_losses is not None and val_losses is not None:
        plot_data['train_losses'] = train_losses
        plot_data['val_losses'] = val_losses

    # 2. Overtraining Check (Signal vs Background)
    higgs_idx = 3
    higgs_score_test = preds_test[:, higgs_idx]
    higgs_score_train = preds_train[:, higgs_idx]

    plt.figure(figsize=(10, 6))
    bins = np.linspace(0, 1, 40)
    plt.hist(higgs_score_train[y_train==higgs_idx], bins=bins, weights=w_train[y_train==higgs_idx], 
             density=True, histtype='stepfilled', alpha=0.3, color='red', label='Train Higgs')
    plt.hist(higgs_score_train[y_train!=higgs_idx], bins=bins, weights=w_train[y_train!=higgs_idx], 
             density=True, histtype='stepfilled', alpha=0.3, color='blue', label='Train Backgrounds')

    def plot_dots(scores, weights, color, label):
        h, _ = np.histogram(scores, bins=bins, weights=weights, density=True)
        centers = 0.5*(bins[:-1]+bins[1:])
        plt.errorbar(centers, h, fmt='o', color=color, label=label, markersize=4)

    plot_dots(higgs_score_test[y_test==higgs_idx], w_test[y_test==higgs_idx], 'darkred', 'Test Higgs')
    plot_dots(higgs_score_test[y_test!=higgs_idx], w_test[y_test!=higgs_idx], 'darkblue', 'Test Backgrounds')
    plt.title("Overtraining Check (Combined Tagger)")
    plt.xlabel("P(Higgs)")
    plt.legend()
    plt.savefig(os.path.join(outfolder, "overtraining_check.png"))
    plt.close()
    
    plot_data['higgs_score_train_sig'] = higgs_score_train[y_train==higgs_idx]
    plot_data['w_train_sig'] = w_train[y_train==higgs_idx]
    plot_data['higgs_score_train_bkg'] = higgs_score_train[y_train!=higgs_idx]
    plot_data['w_train_bkg'] = w_train[y_train!=higgs_idx]
    
    plot_data['higgs_score_test_sig'] = higgs_score_test[y_test==higgs_idx]
    plot_data['w_test_sig'] = w_test[y_test==higgs_idx]
    plot_data['higgs_score_test_bkg'] = higgs_score_test[y_test!=higgs_idx]
    plot_data['w_test_bkg'] = w_test[y_test!=higgs_idx]

    # 3. Feature Importance
    imps = []
    with torch.no_grad():
        base_score = (criterion(model(X_test_t), y_test_t) * w_test_t.squeeze()).mean().item()
        
        for i in range(X_test_t.shape[1]):
            X_perm = X_test_t.clone()
            X_perm[:, i] = X_perm[torch.randperm(len(X_perm)), i]
            new_loss = (criterion(model(X_perm), y_test_t) * w_test_t.squeeze()).mean().item()
            imps.append(new_loss - base_score)
            
    imps = np.array(imps)
    if np.max(np.abs(imps)) > 0: 
        imps = imps / np.max(np.abs(imps))
        
    plt.figure(figsize=(10, 12))
    plt.barh(range(len(imps)), imps, color='purple')
    plt.yticks(range(len(imps)), feature_labels)
    plt.title("Feature Importance (Combined Tagger)")
    plt.tight_layout()
    plt.savefig(os.path.join(outfolder, "feature_importance.png"))
    plt.close()

    plot_data['imps'] = imps
    plot_data['feature_labels'] = feature_labels

    top_indices = np.argsort(imps)[::-1][:5]
    benchmark_metrics["Top_5_Features"] = [feature_labels[i] for i in top_indices]

    # 4. Significance Scan
    thresholds = np.linspace(0.5, 0.99, 50)
    sigs = []
    for t in thresholds:
        w_phys = w_orig_test * 5.0
        S = np.sum(w_phys[(y_test==higgs_idx) & (higgs_score_test > t)])
        B = np.sum(w_phys[(y_test!=higgs_idx) & (higgs_score_test > t)])
        Z = S/np.sqrt(S+B) if (S+B)>0 else 0
        sigs.append(Z)

    if sigs:
        max_sig = max(sigs)
        best_threshold = thresholds[np.argmax(sigs)]
        benchmark_metrics["Max_Significance"] = float(max_sig)
        benchmark_metrics["Optimal_Threshold"] = float(best_threshold)

        plt.figure()
        plt.plot(thresholds, sigs, color='green', lw=2)
        plt.axvline(best_threshold, color='red', linestyle='--', label=f'Best Cut: {best_threshold:.2f}')
        plt.xlabel("Higgs Threshold")
        plt.ylabel("Discovery Significance")
        plt.title(f"Max Significance: {max_sig:.2f} at Threshold: {best_threshold:.2f}")
        plt.legend()
        plt.savefig(os.path.join(outfolder, "significance_scan.png"))
        plt.close()
        
        plot_data['thresholds'] = thresholds
        plot_data['sigs'] = sigs
        plot_data['max_sig'] = max_sig
        plot_data['best_threshold'] = best_threshold

    # 5. ROC Curves & AUC Metric
    plt.figure(figsize=(9, 7))
    benchmark_metrics["AUC_Higgs_vs_All"] = safe_roc(y_test==3, preds_test[:, 3], w_test, "Higgs vs All", "red")

    mask_hz = (y_test==3) | (y_test==2)
    if np.sum(mask_hz) > 0: 
        benchmark_metrics["AUC_Higgs_vs_Ztt"] = safe_roc(y_test[mask_hz]==3, preds_test[mask_hz, 3], w_test[mask_hz], "Higgs vs Ztt", "orange", "--")

    mask_hll = (y_test==3) | (y_test==1)
    if np.sum(mask_hll) > 0: 
        benchmark_metrics["AUC_Higgs_vs_Zll"] = safe_roc(y_test[mask_hll]==3, preds_test[mask_hll, 3], w_test[mask_hll], "Higgs vs Zll", "green", "-.")

    mask_z = (y_test==2) | (y_test==1)
    if np.sum(mask_z) > 0: 
        benchmark_metrics["AUC_Ztt_vs_Zll"] = safe_roc(y_test[mask_z]==2, preds_test[mask_z, 2], w_test[mask_z], "Ztt vs Zll", "blue", ":")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend()
    plt.title("ROC Comparison (Combined Tagger)")
    plt.savefig(os.path.join(outfolder, "roc_comparison.png"))
    plt.close()

    # Save ROC curves for plotting
    for pair_name, positive_class, mask in [
        ("Higgs_vs_All", 3, np.ones_like(y_test, dtype=bool)),
        ("Higgs_vs_Ztt", 3, mask_hz),
        ("Higgs_vs_Zll", 3, mask_hll),
        ("Ztt_vs_Zll", 2, mask_z)
    ]:
        if np.sum(mask) > 0:
            y_true_roc = y_test[mask] == positive_class
            y_score_roc = preds_test[mask, positive_class]
            if len(np.unique(y_true_roc)) > 1:
                fpr, tpr, _ = roc_curve(y_true_roc, y_score_roc, sample_weight=w_test[mask])
                sorted_index = np.argsort(fpr)
                fpr = np.array(fpr)[sorted_index]
                tpr = np.array(tpr)[sorted_index]
                plot_data[f'roc_{pair_name}_fpr'] = fpr
                plot_data[f'roc_{pair_name}_tpr'] = tpr
                plot_data[f'roc_{pair_name}_auc'] = auc(fpr, tpr)
                
    np.savez_compressed(os.path.join(outfolder, "plot_data.npz"), **plot_data)


def main():
    parser = argparse.ArgumentParser(description="Higgs Combined Event+Object Tagger")
    parser.add_argument("--data", default='data_bridge.pkl', help="Path to data pickle file")
    parser.add_argument("--fast", action='store_true', help="Enable FAST_TEST_MODE (limits events to 50k per class)")
    parser.add_argument("--no-mmc", action='store_true', help="Disable MMC mass feature")
    parser.add_argument("--use-coll", action='store_true', help="Enable Collinear mass feature")
    parser.add_argument("--no-met", action='store_true', help="Disable MET feature")
    parser.add_argument("--batchsize", type=int, default=DEFAULT_CONFIG["BATCHSIZE"], help="Training batch size")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["N_EPOCHS"], help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["EARLY_STOPPING_PATIENCE"], help="Early stopping patience")
    parser.add_argument("--min-delta", type=float, default=DEFAULT_CONFIG["EARLY_STOPPING_MIN_DELTA"], help="Early stopping minimum delta")
    
    args = parser.parse_args()
    
    config = DEFAULT_CONFIG.copy()
    config["FAST_TEST_MODE"] = args.fast
    config["USE_MMC_MASS"] = not args.no_mmc
    config["USE_COLL_MASS"] = args.use_coll
    config["USE_MET"] = not args.no_met
    config["BATCHSIZE"] = args.batchsize
    config["N_EPOCHS"] = args.epochs
    config["EARLY_STOPPING_PATIENCE"] = args.patience
    config["EARLY_STOPPING_MIN_DELTA"] = args.min_delta
    
    MAX_EVENTS_PER_CLASS = 50000 if config["FAST_TEST_MODE"] else 999999999
    
    print("="*80)
    print(f"TRAINING MODE: FINAL COMBINED TAGGER")
    print(f"FAST TEST MODE: {config['FAST_TEST_MODE']}")
    print("="*80)

    # Determine Device
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using compute device: {device}")
    
    torch.set_num_threads(6)
    
    try:
        bridge_data = load_data(args.data)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
        
    samples = bridge_data['samples']
    masks = bridge_data['masks']
    
    outfolder = os.path.join(bridge_data.get('outfolder', './'), f"FinalCombinedTagger_Artifacts")
    os.makedirs(outfolder, exist_ok=True)
    
    benchmark_metrics = {
        "Config_MMC": config["USE_MMC_MASS"],
        "Config_COLL": config["USE_COLL_MASS"],
        "Config_MET": config["USE_MET"]
    }

    feature_labels = setup_features(config)
    benchmark_metrics["Features_Count"] = len(feature_labels)
    
    print(f"\nExtracting Data with {len(feature_labels)} features...")

    X_h, y_h, w_h = extract_combined_features(['Higgs'], 3, samples, masks, config, feature_labels)
    X_ztt, y_ztt, w_ztt = extract_combined_features(['Ztt'], 2, samples, masks, config, feature_labels)
    X_zll, y_zll, w_zll = extract_combined_features(['Zee', 'Zmm'], 1, samples, masks, config, feature_labels)
    X_oth, y_oth, w_oth = extract_combined_features(['Top', 'VV'], 0, samples, masks, config, feature_labels)

    total_bkg = len(y_ztt) + len(y_zll) + len(y_oth)

    print("\n--- EVENT COUNTS (PRE-DOWNSAMPLING) ---")
    print(f"Signal (Higgs): {len(y_h)}")
    print(f"Total Background: {total_bkg}")
    print("---------------------------------------\n")

    if len(y_h) == 0:
        print("CRITICAL ERROR: No Higgs events found!")
        sys.exit(1)

    X_h, y_h, w_h = downsample(X_h, y_h, w_h, MAX_EVENTS_PER_CLASS)
    X_ztt, y_ztt, w_ztt = downsample(X_ztt, y_ztt, w_ztt, MAX_EVENTS_PER_CLASS)
    X_zll, y_zll, w_zll = downsample(X_zll, y_zll, w_zll, MAX_EVENTS_PER_CLASS)
    X_oth, y_oth, w_oth = downsample(X_oth, y_oth, w_oth, MAX_EVENTS_PER_CLASS)

    w_orig = np.concatenate([w_h, w_ztt, w_zll, w_oth])

    w_h = reweight(w_h)
    w_ztt = reweight(w_ztt)
    w_zll = reweight(w_zll)
    w_oth = reweight(w_oth)

    X = np.concatenate([X_h, X_ztt, X_zll, X_oth])
    y = np.concatenate([y_h, y_ztt, y_zll, y_oth])
    w = np.concatenate([w_h, w_ztt, w_zll, w_oth])

    valid = ~np.isnan(X).any(axis=1)
    X, y, w, w_orig = X[valid], y[valid], w[valid], w_orig[valid]

    benchmark_metrics["Total_Events_Used"] = len(y)
    
    plot_correlation_matrix(X, y, feature_labels, outfolder)

    # Save correlation matrix data
    df_corr = pd.DataFrame(X, columns=feature_labels)
    df_corr['Target_Class'] = y 
    corr_matrix = df_corr.corr()
    np.savez_compressed(os.path.join(outfolder, "corr_data.npz"), 
                        corr_matrix=corr_matrix.to_numpy(),
                        columns=corr_matrix.columns.to_numpy())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test, w_train, w_test, w_orig_train, w_orig_test = train_test_split(
        X_scaled, y, w, w_orig, test_size=0.2, random_state=42, stratify=y
    )

    y_train_t = torch.LongTensor(y_train).to(device)
    y_test_t = torch.LongTensor(y_test).to(device)
    X_train_t = torch.FloatTensor(X_train).to(device)
    w_train_t = torch.FloatTensor(w_train).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    w_test_t = torch.FloatTensor(w_test).unsqueeze(1).to(device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t, w_train_t), batch_size=config["BATCHSIZE"], shuffle=True)

    model = CombinedTagger(len(feature_labels), len(config["CLASSES"])).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(reduction='none')

    print(f"\nStarting Training ({config['N_EPOCHS']} epochs)...")
    train_losses = []
    val_losses = []

    start_time = time.time()
    best_loss = float('inf')
    epochs_no_improve = 0
    actual_epochs = 0
    best_model_state = None

    for epoch in range(config["N_EPOCHS"]):
        model.train()
        epoch_loss = 0
        for X_b, y_b, w_b in train_loader:
            optimizer.zero_grad()
            out = model(X_b)
            loss = (criterion(out, y_b) * w_b.squeeze()).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_train_loss = epoch_loss/len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation Loss
        model.eval()
        with torch.no_grad():
            val_out = model(X_test_t)
            epoch_val_loss = (criterion(val_out, y_test_t) * w_test_t.squeeze()).mean().item()
        val_losses.append(epoch_val_loss)
        
        actual_epochs += 1
        
        if (epoch+1)%5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:2d} | Train Loss: {avg_train_loss:.5f} | Val Loss: {epoch_val_loss:.5f}")

        if config["EARLY_STOPPING_PATIENCE"] > 0:
            if epoch_val_loss < best_loss - config["EARLY_STOPPING_MIN_DELTA"]:
                best_loss = epoch_val_loss
                epochs_no_improve = 0
                best_model_state = model.state_dict()
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= config["EARLY_STOPPING_PATIENCE"]:
                print(f"  Early stopping triggered at epoch {epoch+1}.")
                break
                
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    total_train_time = time.time() - start_time
    benchmark_metrics["Total_Training_Time_Seconds"] = total_train_time
    benchmark_metrics["Time_Per_Epoch_Seconds"] = total_train_time / actual_epochs
    
    print(f"Training completed in {total_train_time:.2f} seconds.")
    
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(outfolder, "loss_history.png"))
    plt.close()
    
    evaluate_and_plot(model, X_train_t, X_test_t, y_train, y_test, w_train, w_test, w_orig_test,
                      y_train_t, y_test_t, w_test_t, criterion, outfolder, feature_labels, config["CLASSES"], benchmark_metrics,
                      train_losses=train_losses, val_losses=val_losses)
                      
    with open(os.path.join(outfolder, "ml_benchmarks.json"), "w") as f:
        json.dump(benchmark_metrics, f, indent=4)

    print("\nSaving Trace Model...")
    model.eval()
    dummy_input = torch.randn(1, len(feature_labels)).to(device)
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(os.path.join(outfolder, "model_traced.pt"))

    print(f"✓ All plots saved to {outfolder}")
    print("="*80)
    print("BENCHMARK SUMMARY:")
    for key, value in benchmark_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("="*80)

if __name__ == "__main__":
    main()
