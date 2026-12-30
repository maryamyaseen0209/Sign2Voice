"""Refresh Sign2Voice paper outputs from saved CSV/JSON results. Adapted from src/build_phase7_artifacts.py.
Copy this file next to run.bat and run python refresh_paper.py. No model training or loading.
"""
from pathlib import Path
import json
import html
import shutil
import sys
import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RU = PROJECT_ROOT / "research_upgrade"
if not (RU / 'phase3/hgn_ablation_results.csv').is_file():
    sys.exit("Place refresh_paper.py in Sign2Voice_Final next to run.bat and research_upgrade, then run it again.")
OUT = RU / 'phase7_refresh'
if OUT.exists():
    OUT = RU / ('phase7_refresh_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
CAPTIONS = {}
def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def tex(value):
    if pd.isna(value):
        return '--'
    if isinstance(value, (np.floating, float)):
        value = f'{value:.4f}'
    return ''.join(('\\'+ch if ch in '_%#$&{}' else ch) for ch in str(value))

def save_table(df, out_dir, name, caption, label):
    CAPTIONS[name] = caption
    df.to_csv(out_dir / (name+'.csv'), index=False)
    bs = chr(92)
    lines = [r'% Needs booktabs and graphicx', r'\begin{table*}[htbp]',r'\centering',
             r'\caption{'+tex(caption)+'}',r'\label{'+label+'}',r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{'+''.join('r' if pd.api.types.is_numeric_dtype(t) else 'l' for t in df.dtypes)+'}',
             r'\toprule',' & '.join(tex(x) for x in df.columns)+' '+bs*2,r'\midrule']
    for row in df.itertuples(index=False, name=None):
        lines.append(' & '.join(map(tex,row))+' '+bs*2)
    lines += [r'\bottomrule',r'\end{tabular}}',r'\end{table*}']
    (out_dir / (name+'.tex')).write_text('\n'.join(lines)+'\n', encoding='utf-8')

def save_fig(fig, fig_dir, name):
    fig.savefig(fig_dir/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.16)
    fig.savefig(fig_dir/(name+'.pdf'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)

def build_tables(tab_dir: Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    ru = PROJECT_ROOT / "research_upgrade"

    # Table I: Dataset characteristics and class distribution
    ds_sum = load_json(ru / "phase1/dataset_summary.json")
    manifest = pd.read_csv(ru / "phase1/dataset_manifest.csv")
    kept = manifest.sample_status.str.startswith("kept_")
    t1_rows = []
    for subset in ["laptop_data","mobile_data","webcam_data","Total"]:
        src = manifest if subset=="Total" else manifest.loc[manifest.source_subset==subset]
        use = src.loc[kept.loc[src.index]]
        counts = use.sample_status.value_counts()
        t1_rows.append(dict(Subset=subset, Original=len(src), Kept_Eval=len(use),
             Train=counts.get("kept_for_training",0), Val=counts.get("kept_for_validation",0),
             Test=counts.get("kept_for_testing",0), External=counts.get("kept_for_external_evaluation",0),
             Excluded=len(src)-len(use), Classes=use.class_label.nunique()))
    if len(manifest)!=ds_sum["total_original_clips"]:
        raise ValueError("Manifest and dataset summary disagree")
    save_table(pd.DataFrame(t1_rows), tab_dir, "table_01_dataset_characteristics",
               "Dataset characteristics and reconciled clip accounting (v3).", "tab:dataset")

    # Table II: Split & leakage verification
    leak_df = pd.read_csv(ru / "phase1/split_leakage_comparison.csv")
    save_table(leak_df, tab_dir, "table_02_split_leakage",
               "Split strategy and nearest-neighbour leakage verification.", "tab:split_leakage")

    # Table III: Baseline architecture comparison (v2.0 + v3.0 executed)
    v2_master = pd.read_csv(PROJECT_ROOT / "experiments/lab4_master_comparison.csv")
    p4_df = pd.read_csv(ru / "phase4/baseline_comparison_v3.csv")
    hgn5_df = pd.read_csv(ru / "phase3/hgn_ablation_results.csv")
    hgn5_df = hgn5_df.sort_values("variant")
    if set(hgn5_df.variant) != {f"HGN-{k}" for k in range(6)} or len(hgn5_df)!=6:
        raise ValueError("Expected one row for each HGN-0 through HGN-5. Check phase3/hgn_ablation_results.csv for lost names or duplicate runs.")
    scores = hgn5_df[["test_macro_f1","mobile_macro_f1","webcam_macro_f1","cross_device_macro_f1"]]
    if not ((scores>=0)&(scores<=1)).all().all() or not np.allclose(scores.iloc[:,1:3].mean(axis=1),scores.iloc[:,3],atol=0.00011):
        raise ValueError("Check phase 3 scores and external means.")
    t3_rows = []
    for _, r in v2_master.iterrows():
        t3_rows.append({
            "Version": "v2.0", "Model": r["Model"], "Params_M": r["Params (M)"],
            "Accuracy": r["Accuracy"], "Macro_F1": r["Macro-F1"], "Weighted_F1": r["Weighted-F1"],
            "Top5_Acc": r["Top-5 accuracy"], "Log_Loss": r["Log-loss"], "ECE": r["ECE"],
        })
    for _, r in p4_df.iterrows():
        t3_rows.append({
            "Version": "v3.0", "Model": r["tag"], "Params_M": r["params_M"],
            "Accuracy": r["accuracy"], "Macro_F1": r["macro_f1"], "Weighted_F1": r["weighted_f1"],
            "Top5_Acc": r["top5_accuracy"], "Log_Loss": r["log_loss"], "ECE": r["ece"],
        })
    for _, r in hgn5_df.iterrows():
        t3_rows.append({
            "Version": "v3.0", "Model": r["variant"], "Params_M": r["params_M"],
            "Accuracy": r["test_accuracy"], "Macro_F1": r["test_macro_f1"], "Weighted_F1": r["test_weighted_f1"],
            "Top5_Acc": np.nan, "Log_Loss": r["test_log_loss"], "ECE": r["test_ece"],
        })
    save_table(pd.DataFrame(t3_rows), tab_dir, "table_03_baseline_comparison",
               "Held-out test comparison across v2.0 and executed v3.0 models.", "tab:baselines")

    # Table IV: Cross-recording performance
    t4_rows = [
        {"Version": "v2.0", "Model": r["Model"], "Test_F1": r["Macro-F1"], "Phone_67_F1": r["Phone Macro-F1"], "Webcam_61_F1": r["Webcam Macro-F1"], "Cross_Device_Mean": r["Cross-device Macro-F1"]}
        for _, r in v2_master.iterrows()
    ]
    for _, r in p4_df.iterrows():
        t4_rows.append({"Version": "v3.0", "Model": r["tag"], "Test_F1": r["macro_f1"], "Phone_67_F1": r["phone_macro_f1"], "Webcam_61_F1": r["webcam_macro_f1"], "Cross_Device_Mean": r["cross_device_macro_f1"]})
    for _, r in hgn5_df.iterrows():
        t4_rows.append({"Version": "v3.0", "Model": r["variant"], "Test_F1": r["test_macro_f1"], "Phone_67_F1": r["mobile_macro_f1"], "Webcam_61_F1": r["webcam_macro_f1"], "Cross_Device_Mean": r["cross_device_macro_f1"]})
    save_table(pd.DataFrame(t4_rows), tab_dir, "table_04_cross_recording",
               "Cross-recording Macro-F1 across laptop test, phone, and webcam.", "tab:cross_recording")

    # Table V: Common 61-class device comparison
    c61_df = pd.read_csv(ru / "phase1/common_class_comparison.csv")
    save_table(c61_df, tab_dir, "table_05_common61_device",
               "Legacy v2 comparison of full and shared vocabulary.", "tab:common61")

    # Table VI: HGN feature ablation
    hgn_all = []
    done_hgn = hgn5_df.set_index("variant").to_dict(orient="index")
    for tag, desc, dim in [
        ("HGN-0", "Raw 126-D landmarks", 126),
        ("HGN-1", "Wrist-centred only", 126),
        ("HGN-2", "Wrist-centred + palm scale", 126),
        ("HGN-3", "HGN-2 + wrist trajectory", 132),
        ("HGN-4", "HGN-3 + temporal velocity", 264),
        ("HGN-5", "Complete HGN + hand presence", 266),
    ]:
        if tag in done_hgn:
            r = done_hgn[tag]
            hgn_all.append({"Variant": tag, "Description": desc, "Dim": dim, "Status": "executed", "Test_F1": r["test_macro_f1"], "Phone_F1": r["mobile_macro_f1"], "Webcam_F1": r["webcam_macro_f1"], "Cross_Device_F1": r["cross_device_macro_f1"]})
        else:
            hgn_all.append({"Variant": tag, "Description": desc, "Dim": dim, "Status": "configured_not_run", "Test_F1": np.nan, "Phone_F1": np.nan, "Webcam_F1": np.nan, "Cross_Device_F1": np.nan})
    save_table(pd.DataFrame(hgn_all), tab_dir, "table_06_hgn_ablation",
               "HGN feature-level ablation status and executed results (v3).", "tab:hgn_ablation")

    # Table VII: Architectural ablation (executed No_Temp_Cal + HGN-5 + pending variants)
    arch_df = pd.read_csv(ru / "phase3/architecture_ablation_results.csv")
    # An older exporter dropped the variant key on the uncalibrated row.
    missing = arch_df.variant.isna() & arch_df.description.eq("Full MATS-Net v3 without temperature scaling") & arch_df.temperature.eq(1)
    arch_df.loc[missing,"variant"]="No_Temp_Cal"
    if arch_df.variant.isna().any() or arch_df.variant.duplicated().any():
        raise ValueError("An architecture result has no unique name. Check architecture_ablation_results.csv.")
    done_arch = arch_df.set_index("variant").to_dict(orient="index")
    arch_all = []
    for tag, desc in [
        ("Full_MATSNet_v3", "Full MATS-Net v3 (HGN-5)"),
        ("No_MSR_Blocks", "Remove MSR blocks"),
        ("Plain_Conv", "Replace MSR with plain conv"),
        ("No_Transformer", "Remove Transformer encoder"),
        ("Mean_Pool", "Replace attention pooling with mean"),
        ("E1_No_Aug", "E1: Aug off, LS on"),
        ("E2_No_LS", "E2: Aug on, LS off"),
        ("E3_No_Aug_No_LS", "E3: Aug off, LS off"),
        ("No_Temp_Cal", "Uncalibrated (T=1.0)"),
    ]:
        src_r = done_arch.get(tag) or (done_hgn.get("HGN-5") if tag == "Full_MATSNet_v3" else None)
        if src_r:
            arch_all.append({"Variant": tag, "Description": desc, "Status": "executed", "Test_F1": src_r["test_macro_f1"], "Log_Loss": src_r["test_log_loss"], "ECE": src_r["test_ece"], "Cross_Device_F1": src_r["cross_device_macro_f1"]})
        else:
            arch_all.append({"Variant": tag, "Description": desc, "Status": "configured_not_run", "Test_F1": np.nan, "Log_Loss": np.nan, "ECE": np.nan, "Cross_Device_F1": np.nan})
    save_table(pd.DataFrame(arch_all), tab_dir, "table_07_arch_ablation",
               "Architectural and training ablation status and executed results (v3).", "tab:arch_ablation")

    # Table VIII: Multi-seed mean & std
    ms_df = pd.read_csv(ru / "phase5/multiseed_results.csv")
    save_table(ms_df, tab_dir, "table_08_multiseed",
               "Seed-level results and execution status.", "tab:multiseed")

    # Table IX: Statistical significance & CIs
    st_df = pd.read_csv(ru / "phase5/statistical_results.csv")
    save_table(st_df, tab_dir, "table_09_statistical_ci",
               "Cluster-aware bootstrap (10,000 replicates) 95% CIs and paired p-values.", "tab:stats")

    # Table X: Synthetic robustness
    rob_df = pd.read_csv(ru / "phase5/robustness_results.csv")
    rob_piv = rob_df.pivot(index=["perturbation", "level"], columns="model", values="test_macro_f1").reset_index()
    save_table(rob_piv, tab_dir, "table_10_synthetic_robustness",
               "Synthetic perturbation test Macro-F1 (not real external devices).", "tab:robustness")

    # Table XI: Complexity and latency
    lat_df = pd.read_csv(ru / "phase6/latency_benchmark_v3.csv")[["model", "scope", "device", "num_threads", "repeats", "mean_ms", "median_ms", "p95_ms"]]
    save_table(lat_df, tab_dir, "table_11_complexity_latency",
               "CPU latency by scope. Repetition counts vary by row.", "tab:latency")

    # Table XII: Calibration comparison
    cal_df = pd.read_csv(ru / "phase6/calibration_results_v3.csv")
    save_table(cal_df, tab_dir, "table_12_calibration",
               "Uncalibrated (T=1.0) vs validation-fitted temperature scaling calibration metrics.", "tab:calibration")


def build_figures(fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    ru = PROJECT_ROOT / "research_upgrade"

    import matplotlib.patches as patches
    # Fig 1: MATS-Net architecture diagram
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis("off")
    boxes = [
        ("Input\n[B,60,126]", "#E8EEF5"),
        ("HGN-5\n[B,60,266]", "#D5E8D4"),
        ("1x1 Conv Stem\n[B,128,60]", "#DAE8FC"),
        ("2x MSR + SE\n(d=1,2,4)", "#FFE6CC"),
        ("Transformer\n1L, 4H, Pos", "#E1D5E7"),
        ("Attn Pooling\n[B,128] + w", "#F8CECC"),
        ("Head / Temp\n[B,67]", "#FFF2CC"),
    ]
    for i, (txt, col) in enumerate(boxes):
        x0 = i * 1.65
        rect = patches.FancyBboxPatch((x0, 0.3), 1.35, 0.9, boxstyle="round,pad=0.06", facecolor=col, edgecolor="#333333")
        ax.add_patch(rect)
        ax.text(x0 + 0.675, 0.75, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x0 + 1.63, 0.75), xytext=(x0 + 1.37, 0.75), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.set_xlim(-0.2, len(boxes) * 1.65)
    ax.set_ylim(0.1, 1.4)
    ax.set_title("MATS-Net Architecture (398,820 parameters)", fontsize=11)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig_01_matsnet_architecture")

    # Fig 2: Dataset splitting diagram
    fig, ax = plt.subplots(figsize=(10, 3.2))
    leak = pd.read_csv(ru / "phase1/split_leakage_comparison.csv")
    x = np.arange(len(leak))
    ax.bar(x, leak["nn_is_adjacent_take_rate"] * 100, color=["#C44E52", "#DD8452", "#55A868"])
    ax.set_xticks(x, ["Random Stratified", "v2 Take-Block", "v3 Contiguous + Guard=1"])
    ax.set_ylabel("Adjacent-Take NN Rate (%)")
    ax.set_title("Split Leakage Verification: Adjacent-Take Nearest-Neighbour Rate (|dt| <= 1)")
    for i, v in enumerate(leak["nn_is_adjacent_take_rate"] * 100):
        ax.text(i, v + 0.25, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 12)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig_02_dataset_splitting")

    navy, teal, amber = '#193852','#00796D','#B65422'
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#CCD6DE','text.color':navy,
                         'axes.labelcolor':navy,'axes.titleweight':'bold','font.size':10,
                         'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42})
    t4 = pd.read_csv(OUT/'tables/table_04_cross_recording.csv')
    def nice(n):
        return {'raw_tcnn_matched':'Raw + Temporal CNN','hgn_tcnn_matched':'HGN-5 + Temporal CNN'}.get(n,'MATS-Net / '+n if n.startswith("HGN-") else n.replace('_',' '))
    labels = [v+'    '+nice(n) for v,n in zip(t4.Version,t4.Model)]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9,.36*len(labels)+1.25),layout='constrained')
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.22)
    ax.set_axisbelow(True)
    for i,v in enumerate(t4.Test_F1*100):
        c = teal if t4.Version.iloc[i]=='v3.0' else navy
        ax.scatter(v,i,s=46,color=c)
        ax.text(v+.08,i,f'{v:.2f}',va='center',fontsize=9,color=c)
    ax.set_xlim(min(97,int(t4.Test_F1.min()*100)-1),100.7)
    ax.set_title('Laptop test performance by protocol',pad=14)
    ax.set_xlabel('Macro-F1 (%)')
    save_fig(fig,fig_dir,'fig_03_model_performance')

    def heat(df, labels, title, filename, fields, heads):
        data = df[fields].to_numpy()*100
        fig,ax=plt.subplots(figsize=(9,.38*len(df)+1.1),layout='constrained')
        ax.imshow(data,aspect='auto',cmap='Blues',vmin=25,vmax=105)
        ax.set_xticks(range(len(fields)),heads)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(df)),labels)
        ax.tick_params(length=0,pad=7)
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,f'{v:.2f}',color='white' if v>72 else navy,ha='center',va='center',weight='medium')
        ax.set_title(title,pad=14)
        save_fig(fig,fig_dir,filename)
    heat(t4,labels,'Macro-F1 (%) across recording setups','fig_04_cross_recording_f1',
         ['Test_F1','Phone_67_F1','Webcam_61_F1'],['Laptop (67)','Mobile (67)','Webcam (61)'])
    matched=t4[t4.Version=='v3.0'].set_index('Model').loc[['raw_tcnn_matched','hgn_tcnn_matched','HGN-5']]
    heat(matched,[nice(x) for x in matched.index],'Matched v3 comparisons  /  Macro-F1 (%)','fig_05_hgn_ablation',
         ['Phone_67_F1','Webcam_61_F1'],['Mobile (67)','Webcam (61)'])
    hgn=pd.read_csv(OUT/'tables/table_06_hgn_ablation.csv')
    heat(hgn,[f'{v}    {d}' for v,d in zip(hgn.Variant,['Raw landmarks','Wrist centring','+ palm scaling','+ wrist trajectory','+ velocity','+ presence mask'])],
         'MATS-Net feature ablation  /  v3 Macro-F1 (%)','fig_05b_hgn_progression',
         ['Test_F1','Phone_F1','Webcam_F1','Cross_Device_F1'],['Laptop (67)','Mobile (67)','Webcam (61)','External mean'])

    fig, axes = plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    for ax,tag,title in zip(axes,['test_67','mobile_67','webcam_61'],['Laptop (67)','Mobile (67)','Webcam (61)']):
        cm=pd.read_csv(ru/f'phase5/classwise/HGN5_{tag}_cm.csv',index_col=0).to_numpy()
        norm = np.divide(cm,np.maximum(cm.sum(1,keepdims=True),1))
        norm[cm.sum(1)==0]=np.nan
        cmap=plt.get_cmap('Blues').copy()
        cmap.set_bad('#DDDAD4')
        im=ax.imshow(norm,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
        ax.set(title=title,xlabel='Predicted class',ylabel='True class')
    fig.colorbar(im,ax=axes,shrink=.72,label='Within-class proportion')
    fig.suptitle('HGN-5 MATS-Net  /  grey rows have no test examples',weight='bold')
    save_fig(fig,fig_dir,'fig_06_confusion_matrices')

    # Copy existing inference-only figures as references. Never infer bins from aggregate ECE.
    for stem in ['fig_07_reliability_diagram','fig_09_explainability']:
        for ext in ['.png','.pdf']:
            path = ru/'phase7/figures'/(stem+ext)
            if path.is_file():
                shutil.copyfile(path,fig_dir/(stem+'_original'+ext))
            else:
                print('Missing original, skipping',path)
    rob=pd.read_csv(ru/'phase5/robustness_results.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,kind,title in zip(axes,['translation','missing_frames'],['Translation offset','Fraction of frames missing']):
        for m,c,style,label in [('HGN-5_MATSNet_v3',navy,'o-','HGN-5 + MATS-Net'),('HGN_TCNN_v3',teal,'s--','HGN-5 + CNN'),('Raw_TCNN_v3',amber,'^:','Raw + CNN')]:
            sub=rob[(rob.perturbation.isin([kind,'clean']))&(rob.model==m)].sort_values('level')
            ax.plot(sub.level,sub.test_macro_f1*100,style,color=c,label=label,lw=2,ms=5)
        ax.set(ylim=(45,103),xlabel=title,ylabel='Laptop Macro-F1 (%)')
        ax.grid(axis='y',alpha=.25)
    fig.suptitle('Synthetic robustness tests on laptop recordings',weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    save_fig(fig,fig_dir,'fig_08_robustness_curves')
    top=pd.read_csv(ru/'phase5/classwise/HGN5_mobile_top_confusions.csv').head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    bars=ax.barh([a+' → '+b for a,b in zip(top.true,top.pred)],top['count'],color=teal,height=.64)
    ax.bar_label(bars,padding=5)
    ax.set_xlim(0,top['count'].max()*1.12)
    ax.set_xlabel('Misclassified mobile clips')
    ax.set_title('HGN-5 MATS-Net  /  true sign → predicted sign',pad=12)
    save_fig(fig,fig_dir,'fig_10_failure_analysis')

def index_page():
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign2Voice-PK | Paper tables and figures</title>
<style>body{font:16px/1.55 system-ui;color:#193852;margin:3rem auto;max-width:1050px;padding:0 4%}h1,h2{line-height:1.2}h2{margin-top:2em}a{color:#00685e}img{width:100%;display:block;margin:1em 0}section{border-top:1px solid #cad7de;margin:2em 0}div{overflow:auto}table{font-size:14px;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:6px 10px}th{background:#193852;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eff5f5}p{max-width:80ch}small{color:#465b68}</style>
<h1>Sign2Voice-PK paper tables and figures</h1>
<p>Start with <a href="#table_06_hgn_ablation">Table 6</a> and <a href="#fig_05b_hgn_progression">Figure 5b</a>. The tables store F1 as a fraction. The figures show percentages. The external mean gives equal weight to mobile (67 classes) and webcam (61 classes).</p>
<p>These results come from the saved experiments. Training runs with different protocols are identified as v2 and v3. Missing scores are shown as dashes. Figures 7 and 9 are original exports. Figure 9 uses the legacy application model.</p>''']
    figs=list(sorted((OUT/'figures').glob('*.png')))
    def showfig(file):
        base=file.stem
        page.append(f'<section id="{base}"><h3>{base.replace("_"," ")}</h3><a href="figures/{base}.png">PNG</a> · <a href="figures/{base}.pdf">PDF</a><img src="figures/{base}.png" alt="{base}"></section>')
    for name in sorted(CAPTIONS,key=lambda n:(n[6:8]!="06",n)):
        df=pd.read_csv(OUT/'tables'/(name+'.csv'))
        page.append(f'<section id="{name}"><h2>Table {int(name[6:8])} · {html.escape(CAPTIONS[name])}</h2><a href="tables/{name}.csv">CSV</a> · <a href="tables/{name}.tex">LaTeX</a><div>'+df.to_html(index=False,border=0,na_rep="—",float_format=lambda v:f'{v:.4f}')+'</div></section>')
        if name[6:8]=="06":
            showfig(next(f for f in figs if '05b' in f.stem))
    for file in figs:
        if '05b' not in file.stem:
            showfig(file)
    (OUT/'index.html').write_text('\n'.join(page)+'</html>',encoding='utf-8')

if __name__=='__main__':
    build_tables(OUT/'tables')
    build_figures(OUT/'figures')
    index_page()
    print('Open',OUT/'index.html')
    print('Tables 3, 4 and 6 include all six HGN variants. No models were retrained.')
