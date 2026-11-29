"""Load the main-study archive (calibration runs, held-out transfer runs, exact
optima and the frozen configurations selected for every package).

A package is one combination of problem size N, compression order k and
controller (DE or SPSA).
"""
import glob, json, pandas as pd, numpy as np
import os
# Folder that contains final_instances.json at data/ and the extracted archive at data/fleet_results/.
# Set EVOP_DATA_ROOT to point elsewhere; by default this script's own folder is used.
S=os.environ.get("EVOP_DATA_ROOT", os.path.dirname(os.path.abspath(__file__)))
D=S+"/data/fleet_results/main_track"   # main-study run records


def load():
    """Return (cal, tr, base, sel).

    cal  : calibration runs on the development instances (108 configurations x 5 seeds per package)
    tr   : held-out transfer runs with the frozen configurations (seeds 6-15)
    base : exact optimum of every instance, keyed by instance key ({"profit": P*, ...})
    sel  : frozen configuration per package, keyed "N{N}_k{k}_{controller}"
    """
    # calibration records are sharded; concatenate all shards
    cal=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D+"/calibration_runs_shard_*.csv"))],ignore_index=True)
    # one CSV per package and size for the held-out runs
    tr=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D+"/transfers/*/*.csv"))],ignore_index=True)
    base=json.load(open(D+"/exact_baselines.json"))
    # merge the per-size selection files into a single dictionary
    sel={}
    for f in glob.glob(D+"/selections/*/selected_configurations.json"):
        sel.update(json.load(open(f)))
    # short controller labels used throughout the experiment scripts
    for df in (cal,tr):
        df['ctrl']=df.controller.map({'differential_evolution':'DE','spsa':'SPSA'})
    return cal,tr,base,sel
