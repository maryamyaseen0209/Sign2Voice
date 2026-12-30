"""Add-on for the supplied Sign2Voice_Final archive. No changes to its scripts or results."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, sys, subprocess
from datetime import datetime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RU = ROOT / "research_upgrade"
WORK = ROOT / "PaperRuns"
OUT = WORK / "research_upgrade"
sys.path.insert(0, str(ROOT))
ARCH = ["No_Transformer","No_MSR_Blocks","Plain_Conv","Mean_Pool","E1_No_Aug","E2_No_LS","E3_No_Aug_No_LS"]
BASE = ["raw_transformer_matched","hgn_transformer_matched","raw_bilstm_matched","raw_bigru_matched","motion_transformer_adapted","skeleton_gcn_adapted"]
EXTRA = ["raw_tcnn_original","raw_transformer_original"]
SEEDS = ["21","63","84","105"]
GROUPS = {"first":ARCH[:1],"arch":ARCH,"baselines":BASE,"seeds":SEEDS,"all":ARCH+BASE+SEEDS,"original":EXTRA}
FILES = {"arch":("phase3/architecture_ablation_results.csv","variant"),
         "base":("phase4/baseline_comparison_v3.csv","tag"),
         "seed":("phase5/multiseed_results.csv","seed")}

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for b in iter(lambda:fp.read(1048576),b""):
            h.update(b)
    return h.hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))

def save(path, records):
    fields=list(dict.fromkeys(k for record in records for k in record))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp,path)

def check_root():
    for rel in ["src/ablation_v3.py","configs/config_v3.yaml","data/processed/dataset.npz",
                "research_upgrade/phase1/preprocessors/scaler_params.json","research_upgrade/phase3/hgn_ablation_results.csv"]:
        if not (ROOT/rel).is_file():
            sys.exit(f"Missing {rel}. Put the whole PaperRunner folder inside the extracted Sign2Voice_Final folder, next to src and run.bat.")
    if {r['variant'] for r in rows(RU/'phase3/hgn_ablation_results.csv')}!={f'HGN-{n}' for n in range(6)}:
        sys.exit("Use a fresh extraction of your original ZIP. The six saved HGN variant names are required.")

def prepare():
    check_root()
    for group,(rel,key) in FILES.items():
        dest=OUT/rel
        if dest.exists():
            continue
        records=rows(RU/rel)
        for row in records:
            if group=="arch" and not row[key] and row['description']=="Full MATS-Net v3 without temperature scaling" and float(row['temperature'])==1:
                row[key]="No_Temp_Cal"
        names=[row[key] for row in records]
        if not all(names) or len(names)!=len(set(names)):
            sys.exit(f"Missing/duplicate {key} in {rel}. Start from the supplied original project ZIP.")
        dest.parent.mkdir(parents=True,exist_ok=True)
        save(dest,records)
    for folder in ("phase1","phase3","phase5","phase6","phase7/figures"):
        for p in (RU/folder).rglob("*"):
            if p.suffix not in [".csv",".json"] and not (folder=="phase7/figures" and p.name.startswith(("fig_07_","fig_09_"))):
                continue
            target=OUT/p.relative_to(RU)
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,target)
    (WORK/"experiments").mkdir(exist_ok=True)
    if not (WORK/"experiments/lab4_master_comparison.csv").exists():
        shutil.copy2(ROOT/"experiments/lab4_master_comparison.csv",WORK/"experiments")
    shutil.copy2(HERE/"refresh_paper.py",WORK/"refresh_paper.py")
    cfg=ROOT/'configs/config_v3.yaml'
    frozen=WORK/cfg.name
    if frozen.exists() and sha(frozen)!=sha(cfg):
        sys.exit("Training configuration changed. Rename PaperRuns before starting a separate study.")
    if not frozen.exists():
        shutil.copy2(cfg,frozen)

def group_for(name):
    return "seed" if name in SEEDS else "arch" if name in ARCH else "base"

def complete(name):
    group=group_for(name)
    rel,key=FILES[group]
    for row in rows(OUT/rel):
        if row[key]==name and row.get("cross_device_macro_f1","").strip():
            if group!="seed" or row.get("status")=="executed":
                return True
    return False

def merge(name,record):
    rel,key=FILES[group_for(name)]
    target=OUT/rel
    records=rows(target)
    new={key:name,**record}
    for i,item in enumerate(records):
        if item[key]==name:
            records[i]=new
            break
    else:
        records.append(new)
    if str(new[key])!=name:
        raise ValueError("Unexpected result name")
    save(target,records)

def load_data():
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    p=RU/"phase1/preprocessors"
    sc=load(p/"scaler_params.json")
    scaler=StandardScaler()
    scaler.mean_=np.array(sc["mean"])
    scaler.scale_=np.array(sc["scale"])
    scaler.n_features_in_=sc["n_features_in"]
    scaler.n_samples_seen_=sc["n_samples_seen"]
    scaler.var_=scaler.scale_**2
    names=load(p/"class_map.json")["class_names"]
    idx=load(p/"split_indices.json")["indices"]
    if len(names)!=67 or len(set(idx["train"]+idx["validation"]+idx["test"]))!=3280:
        raise ValueError("Unexpected class count or overlapping v3 indices")
    data={"scaler":scaler,"class_names":names}
    def norm(x):
        return scaler.transform(x.reshape(-1,126)).reshape(x.shape).astype(np.float32)
    with np.load(ROOT/"data/processed/dataset.npz",allow_pickle=False) as z:
        x,y=z["X"],z["y"]
        for k,expected in [("train",2276),("validation",505),("test",499)]:
            ii=np.array(idx[k])
            if len(ii)!=expected: raise ValueError("Unexpected split size")
            data[k]=(norm(x[ii]),y[ii])
        for k in ["mobile_data","webcam_data"]:
            data["external_"+k]=(norm(z[k+"_X"]),z[k+"_y"])
    for k,n,c in [("train",2276,67),("validation",505,67),("test",499,67),("external_mobile_data",2236,67),("external_webcam_data",1219,61)]:
        x,y=data[k]
        if x.shape!=(n,60,126) or y.shape!=(n,) or len(np.unique(y))!=c or not np.isfinite(x).all():
            raise ValueError(f"Unexpected input data for {k}.")
        print(f"{k}: {n} clips, {c} classes")
    return data

def train(queue):
    import torch, sklearn, numpy as np
    from src.ablation_v3 import ARCH_VARIANTS,train_v3_variant,evaluate_v3_model
    from src.compare_baselines_v3 import EXPERIMENTS,train_and_eval_p4
    from src.data_pipeline_v3 import load_v3_config
    from src.metrics import predict_proba
    from src.utils import get_device
    cfg=load_v3_config()
    device=get_device()
    print(f"Using {device}. PyTorch {torch.__version__}, scikit-learn {sklearn.__version__}")
    data=load_data()
    for j,name in enumerate(queue,1):
        group=group_for(name)
        tag="HGN-5_seed"+name if group=="seed" else name
        print(f"\n[{j}/{len(queue)}] Starting {tag}",flush=True)
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder=WORK/"runs"/tag/stamp
        folder.mkdir(parents=True)
        ckpt=folder/(tag+".pt")
        settings={**cfg,"seed":int(name) if group=="seed" else cfg["seed"]}
        meta=dict(tag=tag,seed=settings["seed"],device=str(device),torch=str(torch.__version__),sklearn=sklearn.__version__,numpy=np.__version__,python=sys.version)
        (folder/"environment.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        if group=="base":
            _,arch,hgn,policy=next(t for t in EXPERIMENTS if t[0]==name)
            record=train_and_eval_p4(settings,data,name,arch,hgn,policy,ckpt,device)
        else:
            if group=="arch":
                _,desc,kw,aug,ls,cal=next(t for t in ARCH_VARIANTS if t[0]==name)
            else:
                kw,aug,ls,cal={"hgn_mode":"hgn5"},True,True,True
            model,ck=train_v3_variant(settings,data,tag,kw,aug,ls,cal,ckpt,folder,device)
            record=evaluate_v3_model(model,ck,data,device)
            if group=="arch":
                record.update(description=desc,augment=aug,label_smoothing=ck["label_smoothing"])
            else:
                record.update(variant=tag,status="executed")
                np.savez_compressed(folder/"predictions.npz",**{key+"_prob":predict_proba(model,data[split][0],device) for key,split in
                  [("test","test"),("mobile","external_mobile_data"),("webcam","external_webcam_data")]})
            del model,ck
        record["sha256"]=sha(ckpt)
        save(folder/"result.csv",[{FILES[group][1]:name,**record}])
        merge(name,record)
        print(f"Saved {tag} | external mean Macro-F1 {record['cross_device_macro_f1']:.4f}",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("job",choices=[*GROUPS,"check","status","refresh"])
    args=ap.parse_args()
    prepare()
    if args.job=="check":
        load_data()
        import torch
        from src import ablation_v3,compare_baselines_v3
        print("Training imports OK. Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    elif args.job=="refresh":
        subprocess.run([sys.executable,str(WORK/"refresh_paper.py")],check=True,cwd=WORK)
    elif args.job in GROUPS:
        queue=[k for k in GROUPS[args.job] if not complete(k)]
        if queue:
            train(queue)
        else:
            print("These runs are already complete.")
    for k in ("arch","baselines","seeds","original"):
        todo=[x for x in GROUPS[k] if not complete(x)]
        print(k, "remaining:",", ".join(todo) or "none")
    print("Results:",OUT)

if __name__=="__main__":
    try:
        main()
    except ModuleNotFoundError as e:
        print("Missing module:", e.name)
        sys.exit("In the project terminal run: python -m pip install torch numpy pandas matplotlib scikit-learn pyyaml")
    except KeyboardInterrupt:
        sys.exit("Stopped. Completed runs are saved. Re-run to restart the interrupted experiment.")
