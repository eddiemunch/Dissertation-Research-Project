import uproot
import awkward as ak
from json import load
from sys import argv
from time import gmtime, strftime
import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ============================================================================
# 1. CONFIGURATION & SETUP
# ============================================================================

configname = "config_sf.json"
if len(argv) > 1:
    configname = argv[1]

print(f"Loading config: {configname}")
with open(configname) as f:
    config = load(f)

# --- LOAD FILE PATHS ---
INPUTFNAME_Higgs = config.get("infile_Higgs", []) 
INPUTFNAME_Ztt   = config["infile_Ztt"]
INPUTFNAME_Top   = config["infile_Top"]
INPUTFNAME_Zee   = config["infile_Zee"]
INPUTFNAME_Zmm   = config["infile_Zmm"]
INPUTFNAME_VV    = config["infile_VV"]

outfolder = strftime("%Y_%m_%d_%Hpy_%M_%S", gmtime()) + "_Analysis_Artifacts/"
if not os.path.exists(outfolder):
    os.mkdir(outfolder)

# Define file access (append :reco tree)
input_files_Higgs = [f + ":reco" for f in INPUTFNAME_Higgs]
input_files_Ztt   = [f + ":reco" for f in INPUTFNAME_Ztt]
input_files_Top   = [f + ":reco" for f in INPUTFNAME_Top]
input_files_Zee   = [f + ":reco" for f in INPUTFNAME_Zee]
input_files_Zmm   = [f + ":reco" for f in INPUTFNAME_Zmm]
input_files_VV    = [f + ":reco" for f in INPUTFNAME_VV]

# Selection Cut (Pre-filtering)
cut = "(pass_HttSel_NOSYS == 1)"

# --- BRANCHES TO LOAD ---
branches_to_load = [
    # Kinematics
    "lep0_tight_pt_NOSYS", "lep1_tight_pt_NOSYS", 
    "lep0_tight_eta_NOSYS", "lep1_tight_eta_NOSYS",
    "lep0_tight_phi_NOSYS", "lep1_tight_phi_NOSYS",
    "met_NOSYS", 
    
    # Jets 
    "jet_pt_NOSYS",    
    "njets30_NOSYS",   
    
    # Complex/Weights
    "weight_total_NOSYS", 
    "higgspt_NOSYS",
    "coll_approx_x1_NOSYS", "coll_approx_x2_NOSYS",
    "ditau_dR_NOSYS",

    # Added MMC Mass!
    "mmc_mlm_mass_NOSYS",
    
    # Object Tagger Variables
    "lep0_pdgId_tau", "lep1_pdgId_tau",
    "lep0_d0_NOSYS", "lep1_d0_NOSYS",
    "lep0_d0sig_NOSYS", "lep1_d0sig_NOSYS",
    "lep0_z0sintheta_NOSYS", "lep1_z0sintheta_NOSYS",
    "lep0_z0sinthetasig_NOSYS", "lep1_z0sinthetasig_NOSYS"
]

print("="*80)
print("LOADING DATA")
print("="*80)

def load_safe(files, branches, cut, name):
    if not files: 
        print(f"  [Warning] No files defined for {name} in config.json")
        return ak.Array([])
    try:
        print(f"  Loading {name} ({len(files)} files)...")
        data = uproot.concatenate(files, expressions=branches, cut=cut)
        print(f"    -> Loaded {len(data)} events.")
        return data
    except Exception as e:
        print(f"  [Error] Failed to load {name}: {e}")
        return ak.Array([])

branches_Higgs = load_safe(input_files_Higgs, branches_to_load, cut, "Higgs")
branches_Ztt   = load_safe(input_files_Ztt, branches_to_load, cut, "Ztt")
branches_Zee   = load_safe(input_files_Zee, branches_to_load, cut, "Zee")
branches_Zmm   = load_safe(input_files_Zmm, branches_to_load, cut, "Zmm")
branches_Top   = load_safe(input_files_Top, branches_to_load, cut, "Top")
branches_VV    = load_safe(input_files_VV, branches_to_load, cut, "VV")

# ============================================================================
# 2. PACKING DATA
# ============================================================================

samples = {
    'Higgs': branches_Higgs,
    'Ztt': branches_Ztt,
    'Top': branches_Top,
    'Zee': branches_Zee,
    'Zmm': branches_Zmm,
    'VV': branches_VV
}

print("\n" + "="*80)
print("COMPILING YIELD BENCHMARKS")
print("="*80)

yield_records = []
for name, data in samples.items():
    if len(data) > 0:
        raw_events = len(data)
        # Sum the weights to get the expected physical yield
        weighted_yield = ak.sum(data['weight_total_NOSYS'])
    else:
        raw_events = 0
        weighted_yield = 0.0
        
    yield_records.append({
        "Sample": name,
        "Raw_Events": raw_events,
        "Weighted_Yield": float(weighted_yield)
    })

# Save to CSV for easy copy-pasting into your dissertation
df_yields = pd.DataFrame(yield_records)
df_yields.to_csv(outfolder + "yield_benchmarks.csv", index=False)
print(f"✓ Saved yield benchmarks to {outfolder}yield_benchmarks.csv")

masks = {}
for name, data in samples.items():
    if len(data) > 0:
        masks[name] = {'no_sel': ak.ones_like(data.weight_total_NOSYS, dtype=bool)}
    else:
        # FIXED: Correct way to create empty boolean array in Awkward
        masks[name] = {'no_sel': ak.from_numpy(np.array([], dtype=bool))}

print("\n" + "="*80)
print("SAVING DATA BRIDGE")
print("="*80)

bridge_data = {
    "samples": samples,
    "masks": masks,
    "outfolder": outfolder,
    "config": config
}

with open('data_bridge.pkl', 'wb') as f:
    pickle.dump(bridge_data, f)

print(f"✓ Data successfully saved to 'data_bridge.pkl'.")
print(f"  Higgs Events: {len(branches_Higgs)}")
print(f"  Ztt Events:   {len(branches_Ztt)}")
print(f"  Backgrounds:  {len(branches_Zee) + len(branches_Zmm) + len(branches_Top) + len(branches_VV)}")