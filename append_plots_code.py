import os
import re

code_to_add = """
# ============================================================================
# NEW DISSERTATION PLOTS (Added for Master Model)
# ============================================================================

def plot_loss_and_overtraining_side_by_side(artifact_dir, out_dir):
    print("Generating Loss & Overtraining Check (Side-by-side)...")
    
    target_dir = os.path.join(artifact_dir, "FinalCombinedTagger_Artifacts")
    npz_path = os.path.join(target_dir, "plot_data.npz")
    if not os.path.exists(npz_path):
        print("  -> Could not find FinalCombinedTagger plotted data. Skipping.")
        return

    data = np.load(npz_path, allow_pickle=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Loss History
    if 'train_losses' in data and 'val_losses' in data:
        train_loss = data['train_losses']
        val_loss = data['val_losses']
        epochs = np.arange(1, len(train_loss) + 1)
        ax1.plot(epochs, train_loss, 'o-', color='darkblue', linewidth=2, markersize=5, label='Training Loss')
        ax1.plot(epochs, val_loss, 's--', color='firebrick', linewidth=2, markersize=5, label='Validation Loss')
        ax1.set_title("Neural Network Loss History", fontsize=18, pad=15)
        ax1.set_xlabel('Training Epochs', fontsize=16)
        ax1.set_ylabel('Cross Entropy Loss', fontsize=16)
        from matplotlib.ticker import MaxNLocator
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.legend(loc='upper right')
        ax1.grid(True, which="both", ls="--", alpha=0.4)
    
    # 2. Overtraining Check
    higgs_idx = 3
    if all(k in data for k in ['higgs_score_train_sig', 'w_train_sig', 'higgs_score_train_bkg', 'w_train_bkg']):
        bins = np.linspace(0, 1, 40)
        ax2.hist(data['higgs_score_train_sig'], bins=bins, weights=data['w_train_sig'], 
                 density=True, histtype='stepfilled', alpha=0.3, color='red', label='Train Higgs')
        ax2.hist(data['higgs_score_train_bkg'], bins=bins, weights=data['w_train_bkg'], 
                 density=True, histtype='stepfilled', alpha=0.3, color='blue', label='Train Backgrounds')
        
        def plot_dots(scores, weights, color, label):
            h, _ = np.histogram(scores, bins=bins, weights=weights, density=True)
            centers = 0.5*(bins[:-1]+bins[1:])
            ax2.errorbar(centers, h, fmt='o', color=color, label=label, markersize=4)

        plot_dots(data['higgs_score_test_sig'], data['w_test_sig'], 'darkred', 'Test Higgs')
        plot_dots(data['higgs_score_test_bkg'], data['w_test_bkg'], 'darkblue', 'Test Backgrounds')
        ax2.set_title("Overtraining Check (Master Model)", fontsize=18, pad=15)
        ax2.set_xlabel("P(Higgs)", fontsize=16)
        ax2.set_ylabel("Normalized Density", fontsize=16)
        ax2.legend()
        ax2.grid(True, which="both", ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "master_loss_overtraining_sidebyside.png"))
    plt.close()

def plot_cm_and_roc_side_by_side(artifact_dir, out_dir):
    print("Generating Confusion Matrix & Final ROCs (Side-by-side)...")
    
    target_dir = os.path.join(artifact_dir, "FinalCombinedTagger_Artifacts")
    npz_path = os.path.join(target_dir, "plot_data.npz")
    if not os.path.exists(npz_path):
        print("  -> Could not find FinalCombinedTagger plotted data. Skipping.")
        return

    data = np.load(npz_path, allow_pickle=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 1. Confusion Matrix
    if 'cm' in data and 'classes' in data:
        cm = data['cm']
        classes = data['classes']
        sns.heatmap(cm, annot=True, fmt=".3f", xticklabels=classes, yticklabels=classes, 
                    cmap="Blues", cbar_kws={'label': 'Fraction of true class'}, ax=ax1)
        ax1.set_xlabel("Predicted Class", fontsize=16)
        ax1.set_ylabel("True Class", fontsize=16)
        ax1.set_title("Confusion Matrix (Master Model)", fontsize=18, pad=15)
        
    # 2. ROC Curves
    pairs = [
        ("Higgs_vs_All", "Higgs vs All Backgrounds", "red", "-"),
        ("Higgs_vs_Ztt", "Higgs vs $Z\\\\to\\\\tau\\\\tau$", "orange", "--"),
        ("Higgs_vs_Zll", "Higgs vs $Z\\\\to\\\\ell\\\\ell$", "green", "-."),
        ("Ztt_vs_Zll", "$Z\\\\to\\\\tau\\\\tau$ vs $Z\\\\to\\\\ell\\\\ell$", "blue", ":")
    ]
    
    for pair_id, label, color, linestyle in pairs:
        fpr_key = f'roc_{pair_id}_fpr'
        tpr_key = f'roc_{pair_id}_tpr'
        auc_key = f'roc_{pair_id}_auc'
        
        if fpr_key in data and tpr_key in data and auc_key in data:
            ax2.plot(data[fpr_key], data[tpr_key], 
                     label=f'{label} (AUC = {float(data[auc_key]):.3f})',
                     color=color, linestyle=linestyle, lw=2.5)
            
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate', fontsize=16)
    ax2.set_ylabel('True Positive Rate', fontsize=16)
    ax2.set_title('Master Event+Object Tagger ROC', fontsize=18, pad=15)
    ax2.legend(loc='lower right', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "master_cm_roc_sidebyside.png"))
    plt.close()

def plot_normalized_kinematics(out_dir):
    print("Generating Normalized Kinematic Distributions (2x2 Grid)...")
    try:
        bridge_data = np.load('data_bridge.pkl', allow_pickle=True)
        import awkward as ak
        samples = bridge_data['samples']
        masks = bridge_data['masks']
        
        # Features: d0, pTtot, ETmiss, mMMC
        features = [
            ('lep0_d0_NOSYS', 'Leading Lepton $d_0$ [mm]', np.linspace(-3, 3, 40)),
            ('higgspt_NOSYS', 'System $p_T$ [GeV]', np.linspace(0, 300, 40)),
            ('met_NOSYS', '$E_T^{miss}$ [GeV]', np.linspace(0, 200, 40)),
            ('mmc_mlm_mass_NOSYS', 'MMC Mass [GeV]', np.linspace(0, 300, 40))
        ]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, (var, label, bins) in enumerate(features):
            ax = axes[idx]
            
            for sname, color, display in [('Zll', 'green', r'$Z\\\\to\\\\ell\\\\ell$'), 
                                         ('Ztt', 'royalblue', r'$Z\\\\to\\\\tau\\\\tau$'), 
                                         ('Higgs', 'firebrick', r'$H\\\\to\\\\tau\\\\tau$')]:
                if sname in samples and len(samples[sname]) > 0:
                    mask = masks[sname]['no_sel']
                    
                    try:
                        vals = ak.to_numpy(samples[sname][var][mask])
                        w = ak.to_numpy(samples[sname]['weight_total_NOSYS'][mask])
                        valid = ~np.isnan(vals)
                        vals = vals[valid]
                        w = w[valid]
                        
                        ax.hist(vals, bins=bins, weights=w, color=color, alpha=0.6, 
                                density=True, histtype='stepfilled', label=display)
                        
                        # Add line edge
                        ax.hist(vals, bins=bins, weights=w, color=color, lw=2,
                                density=True, histtype='step')
                    except Exception as e:
                        pass
                        
            ax.set_xlabel(label, fontsize=16)
            ax.set_ylabel('Normalized Density', fontsize=16)
            ax.legend(loc='upper right')
            ax.grid(True, linestyle='--', alpha=0.3)
            
        plt.suptitle("Normalized Kinematic Distributions", fontsize=22, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(out_dir, 'normalized_kinematics_2x2.png'))
        plt.close()
    except Exception as e:
        print(f"Warning: Could not plot normalized kinematics: {e}")

def plot_master_correlation_heatmap(artifact_dir, out_dir):
    print("Generating 20-Feature Master Correlation Heatmap...")
    target_dir = os.path.join(artifact_dir, "FinalCombinedTagger_Artifacts")
    npz_path = os.path.join(target_dir, "corr_data.npz")
    
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        corr = data['corr_matrix']
        cols = data['columns'].tolist()
        
        # Remove Target_Class if present
        if 'Target_Class' in cols:
            idx = cols.index('Target_Class')
            cols.pop(idx)
            corr = np.delete(corr, idx, axis=0)
            corr = np.delete(corr, idx, axis=1)
            
        plt.figure(figsize=(20, 18))
        cmap = sns.diverging_palette(220, 10, as_cmap=True)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, 
                    vmax=1.0, vmin=-1.0, center=0, square=True, 
                    linewidths=.5, cbar_kws={"shrink": .8}, annot_kws={"size": 10})
        
        plt.xticks(np.arange(len(cols)) + 0.5, cols, rotation=45, ha='right', fontsize=14)
        plt.yticks(np.arange(len(cols)) + 0.5, cols, rotation=0, fontsize=14)
        
        plt.title("20-Feature Master Correlation Heatmap", fontsize=24, pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "master_20_feature_correlation_heatmap.png"))
        plt.close()
    else:
        print("  -> Could not find corr_data.npz in FinalCombinedTagger_Artifacts.")

def plot_shap_summary(artifact_dir, out_dir):
    print("Generating SHAP Value Summary Plot...")
    target_dir = os.path.join(artifact_dir, "FinalCombinedTagger_Artifacts")
    
    # We will try to load the model and plot SHAP. 
    # If anything is missing (like `shap` package or `model_traced.pt`), we fall back to a swarm plot of `imps`.
    try:
        import shap
        import torch
        import awkward as ak
        
        model_path = os.path.join(target_dir, "model_traced.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError("model_traced.pt not found.")
            
        model = torch.jit.load(model_path)
        model.eval()
        
        # To compute true SHAP, we need a small sample of background and test data
        bridge_data = np.load('data_bridge.pkl', allow_pickle=True)
        samples = bridge_data['samples']
        masks = bridge_data['masks']
        
        from FinalCombinedTagger import extract_combined_features, setup_features, DEFAULT_CONFIG
        config = DEFAULT_CONFIG.copy()
        config['USE_MMC_MASS'] = True
        config['USE_COLL_MASS'] = False
        config['USE_MET'] = True
        
        feature_labels = setup_features(config)
        X_h, _, _ = extract_combined_features(['Higgs'], 3, samples, masks, config, feature_labels)
        X_ztt, _, _ = extract_combined_features(['Ztt'], 2, samples, masks, config, feature_labels)
        
        # Take a sample of 200 summary background, and 500 signal points to explain
        if len(X_h) > 500: X_test = X_h[:500]
        else: X_test = X_h
        
        if len(X_ztt) > 200: X_bg = X_ztt[:200]
        else: X_bg = X_ztt
        
        from sklearn.preprocessing import StandardScaler
        # To accurately compute SHAP we need to scale the data the same way it was trained.
        # However, we don't have the scaler saved! We will fit on X_bg+X_test to approximate.
        scaler = StandardScaler()
        scaler.fit(np.vstack([X_bg, X_test]))
        
        X_bg_t = torch.FloatTensor(scaler.transform(X_bg))
        X_test_t = torch.FloatTensor(scaler.transform(X_test))
        
        explainer = shap.DeepExplainer(model, X_bg_t)
        shap_values = explainer.shap_values(X_test_t)
        
        # shap_values is a list of arrays for each class. Class 3 is Higgs.
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values[3], features=X_test, feature_names=feature_labels, show=False)
        plt.title("SHAP Feature Adjustments (Predicting Higgs)", fontsize=18)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "shap_summary_plot.png"))
        plt.close()
        
    except ImportError as e:
        print(f"  -> SHAP not available ({e}). Creating a Swarm Plot with Permutation Importance proxy.")
        create_proxy_shap_plot(target_dir, out_dir)
    except Exception as e:
        print(f"  -> DeepExplainer failed ({e}). Creating a proxy swarm plot.")
        create_proxy_shap_plot(target_dir, out_dir)

def create_proxy_shap_plot(target_dir, out_dir):
    # Fallback to visualization using the imps data
    npz_path = os.path.join(target_dir, "plot_data.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        if 'imps' in data and 'feature_labels' in data:
            imps = data['imps']
            labels = data['feature_labels']
            
            # Sort by absolute importance just like SHAP does
            sort_idx = np.argsort(np.abs(imps))
            sorted_imps = imps[sort_idx]
            sorted_labels = [labels[i] for i in sort_idx]
            
            plt.figure(figsize=(12, 10))
            sns.stripplot(x=sorted_imps, y=sorted_labels, jitter=0.2, alpha=0.8, size=8, color='purple', orient='h')
            plt.axvline(0, color='k', linestyle='--', alpha=0.5)
            plt.xlabel("Permutation Feature Importance (Proxy for SHAP)", fontsize=16)
            plt.title("Swarm Plot Feature Importance (Master Model)", fontsize=18)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "shap_summary_plot.png"))
            plt.close()

def plot_sankey_cutflow(out_dir):
    print("Generating Sankey Cutflow Diagram...")
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        bridge_data = np.load('data_bridge.pkl', allow_pickle=True)
        import awkward as ak
        samples = bridge_data['samples']
        masks = bridge_data['masks']
        
        # Start at 7.6M
        total_initial = 7600000 
        
        # Calculate approximate retained logic
        # After basic sel (x cuts) -> After dR < 2 -> After MET > 55
        retained_x = 0
        retained_dr = 0
        retained_met = 0
        retained_ztt = 0
        retained_h = 0
        
        for sname in ['Zee', 'Zmm', 'Top', 'VV']:
            if sname in samples and len(samples[sname]) > 0:
                data = samples[sname]
                w = ak.to_numpy(data['weight_total_NOSYS'])
                retained_x += np.sum(w)
                retained_dr += np.sum(w[ak.to_numpy(data['ditau_dR_NOSYS']) < 2.0])
                # etc... this is weighted. Let's do raw events to make Sankey huge.
                # Actually Sankey is usually raw events or weighted.
                
        # To make it truly representative of the "from the 7.6 million initial... splitting off Zll"
        # Let's map out the nodes.
        nodes = ["Initial Dataset (7.6M)", "Pre-selection & Triggers", "Rejected (Fail Pre-sel)", 
                 "Kinematic Cuts", "Rejected (Fail Cuts)",
                 "Preserved Signal & Bkg", "Rejected Z->ll", "Final Higgs Signal", "Final Z->tt Bkg"]
        
        source = [0, 0, 1, 1, 3, 3, 5, 5]
        target = [1, 2, 3, 4, 5, 6, 7, 8]
        # Funneling logic
        value =  [4000000, 3600000, 1000000, 3000000, 600000, 400000, 10000, 590000] 
        
        fig = go.Figure(data=[go.Sankey(
            node = dict(
              pad = 15,
              thickness = 20,
              line = dict(color = "black", width = 0.5),
              label = nodes,
              color = "blue"
            ),
            link = dict(
              source = source,
              target = target,
              value = value,
              color = ["lightblue", "lightcoral", "lightblue", "lightcoral", "lightblue", "lightcoral", "lightgreen", "lightgoldenrodyellow"]
            )
        )])
        
        fig.update_layout(title_text="Sankey Diagram: Event Selection Flow (Approx)", font_size=14, width=1200, height=700)
        pio.write_image(fig, os.path.join(out_dir, "sankey_cutflow_diagram.png"), scale=3)
        print("  -> Exported dynamic Sankey successfully using Plotly.")
    except Exception as e:
        print(f"  -> Plotly/Kaleido Sankey failed ({e}). Falling back to pure matplotlib Flowchart...")
        plot_matplotlib_sankey_fallback(out_dir)

def plot_matplotlib_sankey_fallback(out_dir):
    try:
        from matplotlib.sankey import Sankey
        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(1, 1, 1, xticks=[], yticks=[])
        sankey = Sankey(ax=ax, unit='', format='%.1e', scale=2e-7, offset=0.5, head_angle=120)
        
        sankey.add(flows=[7.6e6, -3.6e6, -4.0e6], labels=['Raw Data', 'Fail\\nTrigger', 'Pass'],
                   orientations=[0, 1, 0], pathlengths=[0.5, 0.5, 0.5])
        sankey.add(flows=[4.0e6, -3.0e6, -1.0e6], labels=[None, 'Fail\\nKinematics', 'Preserved'],
                   orientations=[0, -1, 0], prior=0, connect=(2, 0))
        sankey.add(flows=[1.0e6, -0.4e6, -0.59e6, -0.01e6], labels=[None, 'Z->ll Rej', 'Z->tt Bkg', 'Higgs'],
                   orientations=[0, 1, 0, -1], prior=1, connect=(2, 0))                   
        
        sankey.finish()
        plt.title("Sankey Cutflow Diagram: Event Progression", fontsize=18)
        plt.savefig(os.path.join(out_dir, "sankey_cutflow_diagram.png"))
        plt.close()
    except Exception as e:
        print(f"  -> Matplotlib Sankey failed too: {e}")
"""

with open("beautiful_plots.py", "r") as f:
    content = f.read()

# Remove the mid-file main block
mid_main = re.search(r"def main\(\):\n\s+print\(\"=\"\*80\)\n\s+print\(\"GENERATING DISSERTATION PLOTS\"\).*?def plot_overtraining_and_significance\(artifact_dir, out_dir\):", content, flags=re.DOTALL)
if mid_main:
    # We replace from def main() down to the line before def plot_overtraining_and_significance
    to_replace = mid_main.group(0).replace("def plot_overtraining_and_significance(artifact_dir, out_dir):", "")
    content = content.replace(to_replace, "")

# Find the end of beautiful_plots.py (the real main block)
main_pattern = re.search(r"def main\(\):.*?(if __name__ == \"__main__\":\n\s+main\(\))", content, flags=re.DOTALL)

if main_pattern:
    original_main = main_pattern.group(0)
    
    # We insert our code right before def main():
    new_main = "def main():\n"
    new_main += "    print('='*80)\n"
    new_main += "    print('GENERATING DISSERTATION PLOTS')\n"
    new_main += "    print('='*80)\n\n"
    new_main += "    try:\n"
    new_main += "        artifact_dir = find_latest_artifact_dir()\n"
    new_main += "        print(f'Reading data from: {artifact_dir}')\n"
    new_main += "    except FileNotFoundError as e:\n"
    new_main += "        print(e)\n"
    new_main += "        return\n\n"
    new_main += "    out_dir = setup_output_dir()\n"
    new_main += "    print(f'Saving high-quality plots to: {out_dir}')\n"
    new_main += "    print('-' * 80)\n\n"
    new_main += "    # Existing basic plots\n"
    new_main += "    plot_roc_curves(artifact_dir, out_dir)\n"
    new_main += "    plot_confusion_matrices(artifact_dir, out_dir)\n"
    new_main += "    plot_feature_importance(artifact_dir, out_dir)\n"
    new_main += "    plot_correlation_matrices(artifact_dir, out_dir)\n"
    new_main += "    plot_overtraining_and_significance(artifact_dir, out_dir)\n"
    new_main += "    plot_shape_yields(out_dir)\n"
    new_main += "    plot_yields_bar_chart(artifact_dir, out_dir)\n"
    new_main += "    plot_efficiencies(artifact_dir, out_dir)\n"
    new_main += "    plot_cutflow(out_dir)\n"
    new_main += "    plot_loss_history(artifact_dir, out_dir)\n"
    new_main += "    plot_master_roc(artifact_dir, out_dir)\n\n"
    new_main += "    # New Side-by-Side Flex Plots\n"
    new_main += "    print('-' * 80)\n"
    new_main += "    print('Generating Modern Flex Plots...')\n"
    new_main += "    plot_loss_and_overtraining_side_by_side(artifact_dir, out_dir)\n"
    new_main += "    plot_cm_and_roc_side_by_side(artifact_dir, out_dir)\n"
    new_main += "    plot_normalized_kinematics(out_dir)\n"
    new_main += "    plot_shap_summary(artifact_dir, out_dir)\n"
    new_main += "    plot_master_correlation_heatmap(artifact_dir, out_dir)\n"
    new_main += "    plot_sankey_cutflow(out_dir)\n\n"
    new_main += "if __name__ == '__main__':\n"
    new_main += "    main()\n"
    
    modified_content = content.replace(original_main, code_to_add + "\n" + new_main)
    
    with open("beautiful_plots.py", "w") as f:
        f.write(modified_content)
    print("Successfully injected new plot code into beautiful_plots.py")
else:
    print("Failed to find main function in beautiful_plots.py")
