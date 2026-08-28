#%%
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import numpy as np
import re


def get_title_from_args(pathname: str):
    with open(f"{pathname}/args.txt", "r") as f:
        lines = f.readlines()
        args = lines[0].strip()[10:-1].split(", ")
    weightlist = [None,None,None,None,None]
    for a in args:
        if a.startswith("posw"):
            weightlist[0] = float(a.split("=")[1])
        elif a.startswith("klw"):
            weightlist[1] = float(a.split("=")[1])
        elif a.startswith("emdw"):
            weightlist[2] = float(a.split("=")[1])
        elif a.startswith("miw"):
            weightlist[3] = float(a.split("=")[1])
        elif a.startswith("gradwcm"):
            weightlist[4] = float(a.split("=")[1])
    return weightlist



def get_title(pathname: str):
    splits = re.findall(r"output_(.*)_w([0-9]+_.*)_bs[0-9]+_ps", pathname)
    print(splits)
    if splits:
        title = splits[0][0]
        weights = splits[0][1].split("_")
        weights = [float(w)/100 for w in weights]
        return title, weights
    else:
        if pathname.startswith("output_"):
            nejm = pathname[7:]
        else: 
            nejm = pathname
        return nejm, get_title_from_args(pathname)
    
    
def plot_training_curves(log_dir: Path):
    print(log_dir.name)
    title = get_title(log_dir.name)
    csv = pd.read_csv(log_dir / "losses.csv")
    csv.plot(y=["total_loss","pos_loss","kl_loss","emd_loss","intensity_loss","grad_loss_cm", "val_mi"]) #, title=f"{title[0]} - Loss", logy=True)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["Train Loss", "L+", "KL", "EMD", "MI", "Gcm", "Validation MI"])
    plt.title(f"{title[0]} (weights: +{title[1][0]}, kl{title[1][1]}, emd{title[1][2]}, mi{title[1][3]}, gcm{title[1][4]})")
    plt.savefig(log_dir / "loss_plot.png")
    plt.close()
# %%
