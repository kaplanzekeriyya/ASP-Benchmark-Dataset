# -*- coding: utf-8 -*-
# tw_cps_lppt_instances.py
# TW ve CPS modellerini Lizbon Havalimanı (LPPT) gerçek veri senaryoları üzerinde çözer.
# Model (kısıtlar ve amaç fonksiyonları) tw_cps_random_instances.py ve tw_cps_given_instances.py ile aynıdır.
#
# Girdi : SCEN_FOLDER içindeki "LPPT_N<uçak sayısı>_<yoğunluk>.xlsx" dosyaları; her sayfa bir senaryodur.
#         Gerekli sütunlar: FCFS (FCFS sırası), T_i (s) (hedef operasyon zamanı, s),
#         Operation (A/D) (A = varış, D = kalkış), Category (L/M/H) (iz türbülansı kategorisi).
# Çıktı : OUT_FOLDER altında her koşu için bir Excel dosyası ve özet dosyası (LPPT_summary.csv / .xlsx).
#
# Notlar:
#  - Üç amaç (z1: toplam gecikme, z2: toplam uçuş süresi, z3: makespan) aynı model üzerinde sırayla çözülür.
#  - Süre sınırında hiç olurlu çözüm bulunamazsa değerler boş bırakılır (SolCount > 0 kontrolü).
#  - Her koşudan sonra özet CSV'ye eklenir; yeniden çalıştırıldığında tamamlanan koşular atlanır.
#  - Pozisyon kaymaları her amacın çözümü için ayrı hesaplanır.

import gurobipy as gp
from gurobipy import GRB, quicksum
import pandas as pd
import numpy as np
import os, glob, re

# -------------------------
# Kullanıcı ayarları
# -------------------------
SCEN_FOLDER = os.path.join("scenarios", "LPPT")   # senaryo dosyalarının klasörü (göreli yol)
OUT_FOLDER  = os.path.join("results", "LPPT")     # sonuç klasörü (göreli yol)

TW_SAPMA_VALUES = [200, 300, 400]   # TW genişlikleri (s)
CPS_S_VALUES    = [1, 2, 3]

# Sadece belirli grupları koşturmak için (boş bırakılırsa hepsi), örn. ["N20_Low", "N20_Medium"]
ONLY_GROUPS = []

M = 100000
TIME_LIMIT = 600
MIP_GAP = 0.0

OP_MAP  = {"A": 1, "D": 2}            # 1 = varış, 2 = kalkış
CAT_MAP = {"L": 1, "M": 2, "H": 3}    # 1 = Light, 2 = Medium, 3 = Heavy

os.makedirs(OUT_FOLDER, exist_ok=True)
SUMMARY_CSV = os.path.join(OUT_FOLDER, "LPPT_summary.csv")

# -------------------------
# Senaryo okuma
# -------------------------
def load_scenario(df_raw):
    """Senaryo sayfasını model girdisine çevirir: i, o, c, e, e_cum"""
    df = df_raw.sort_values("FCFS").reset_index(drop=True)
    e_cum = df["T_i (s)"].astype(int).to_numpy()
    e = np.diff(np.concatenate([[0], e_cum]))
    return pd.DataFrame({
        "i": range(1, len(df) + 1),
        "o": df["Operation (A/D)"].map(OP_MAP).astype(int),
        "c": df["Category (L/M/H)"].map(CAT_MAP).astype(int),
        "e": e,
        "e_cum": e_cum,
    })

# -------------------------
# Yardımcı fonksiyonlar
# -------------------------
def build_sep(i_kum, o, c):
    """Ayırma süreleri (s), Tablo 1."""
    sep = {}
    sep_11 = {(1,1):82,(1,2):69,(1,3):60,
              (2,1):131,(2,2):69,(2,3):60,
              (3,1):196,(3,2):157,(3,3):96}
    sep_12 = {(ci,cj):75 for ci in (1,2,3) for cj in (1,2,3)}
    sep_21 = {(ci,cj):60 for ci in (1,2,3) for cj in (1,2,3)}
    sep_22 = {(1,1):60,(1,2):60,(1,3):60,
              (2,1):60,(2,2):60,(2,3):60,
              (3,1):120,(3,2):120,(3,3):90}
    for i in i_kum:
        for j in i_kum:
            if o[i]==1 and o[j]==1:   sep[i,j] = sep_11[(c[i],c[j])]
            elif o[i]==1 and o[j]==2: sep[i,j] = sep_12[(c[i],c[j])]
            elif o[i]==2 and o[j]==1: sep[i,j] = sep_21[(c[i],c[j])]
            else:                     sep[i,j] = sep_22[(c[i],c[j])]
    return sep

def compute_fcfs_values(df_params_local, sep_local):
    df_ord = df_params_local.sort_values("e_cum", kind="stable").reset_index(drop=True)
    order = df_ord["i"].tolist()
    t_fcfs = {order[0]: float(df_ord.loc[0, "e_cum"])}
    for idx in range(1, len(order)):
        cur, prev = int(order[idx]), int(order[idx-1])
        t_fcfs[cur] = max(float(df_ord.loc[idx, "e_cum"]), t_fcfs[prev] + sep_local[(prev, cur)])
    e_map = df_params_local.set_index("i")["e_cum"].to_dict()
    d_fcfs = {i: max(0.0, t_fcfs[i] - float(e_map[i])) for i in order}
    df_fcfs_vars = pd.DataFrame({"uçak (i)": order,
                                 "t(i)": [t_fcfs[i] for i in order],
                                 "d(i)": [d_fcfs[i] for i in order]})
    return df_fcfs_vars, sum(d_fcfs.values()), sum(t_fcfs.values()), max(t_fcfs.values())

# -------------------------
# Model
# -------------------------
def solve_model(name, i_kum, o, e, sep, start_pos_dict, sapma=None, S=None):
    k_kum = i_kum
    env = gp.Env(empty=True); env.setParam("OutputFlag", 0); env.start()
    mdl = gp.Model(name, env=env)
    mdl.Params.TimeLimit = TIME_LIMIT
    mdl.Params.MIPGap = MIP_GAP

    x = mdl.addVars(i_kum, k_kum, vtype=GRB.BINARY, name="x")
    t = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
    d = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="d")
    w = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="w")
    Cenb = mdl.addVar(vtype=GRB.CONTINUOUS, name="Cenb")
    z1 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z1")
    z2 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z2")
    z3 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z3")

    mdl.addConstrs((t[i] >= -M*(1-x[i,1]) for i in i_kum), name="k1")
    mdl.addConstrs((t[j] >= t[i] + sep[i,j] - M*(2-x[i,k-1]-x[j,k]) + w[j]
                    for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k2")
    mdl.addConstrs((t[j] <= t[i] + sep[i,j] + M*(2-x[i,k-1]-x[j,k]) + w[j]
                    for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k3")
    mdl.addConstrs((d[i] >= t[i] - e[i] for i in i_kum), name="k4")
    mdl.addConstrs((quicksum(x[i,k] for i in i_kum) == 1 for k in k_kum), name="k5")
    mdl.addConstrs((quicksum(x[i,k] for k in k_kum) == 1 for i in i_kum), name="k6")
    mdl.addConstrs((t[i] >= e[i] for i in i_kum), name="k7")

    if sapma is not None:   # TW
        mdl.addConstrs((t[i] <= e[i] + sapma for i in i_kum), name="k8")
    if S is not None:       # CPS
        pos = mdl.addVars(i_kum, vtype=GRB.INTEGER, name="pos")
        mdl.addConstrs((pos[i] == quicksum(k * x[i,k] for k in k_kum) for i in i_kum), name="pos_def")
        mdl.addConstrs((pos[i] - start_pos_dict[i] <= S for i in i_kum), name="CPS_up")
        mdl.addConstrs((start_pos_dict[i] - pos[i] <= S for i in i_kum), name="CPS_down")

    def extract():
        x_sol = [[i, k] for i in i_kum for k in k_kum if x[i,k].X > 0.5]
        df_x = pd.DataFrame(x_sol, columns=["uçak (i)", "sıra (k)"])
        df_td = pd.DataFrame({"uçak (i)": i_kum,
                              "t(i)": [t[i].X for i in i_kum],
                              "d(i)": [d[i].X for i in i_kum],
                              "w(i)": [w[i].X for i in i_kum]})
        return pd.merge(df_x, df_td, on="uçak (i)", how="left")

    empty = pd.DataFrame(columns=["uçak (i)", "sıra (k)", "t(i)", "d(i)", "w(i)"])

    def run(zvar):
        mdl.setObjective(zvar, GRB.MINIMIZE)
        mdl.optimize()
        status, rt = mdl.Status, mdl.Runtime
        if mdl.SolCount > 0:
            gap = mdl.MIPGap if mdl.MIPGap < 1e10 else None
            return zvar.X, extract(), status, rt, gap, True
        return None, empty.copy(), status, rt, None, False

    res = {}
    c1 = mdl.addConstr(z1 == quicksum(d[i] for i in i_kum), name="amac1")
    res["z1"] = run(z1)
    mdl.remove(c1)
    c2 = mdl.addConstr(z2 == quicksum(t[i] for i in i_kum), name="amac2")
    res["z2"] = run(z2)
    mdl.remove(c2)
    mdl.addConstrs((Cenb >= t[i] for i in i_kum), name="k9")
    mdl.addConstr(z3 == Cenb, name="amac3")
    res["z3"] = run(z3)
    mdl.dispose(); env.dispose()
    return res

# -------------------------
# Yeniden başlatma desteği
# -------------------------
done = set()
if os.path.exists(SUMMARY_CSV):
    prev = pd.read_csv(SUMMARY_CSV)
    done = set(zip(prev["Senaryo"], prev["ModelType"], prev["ParamValue"].astype(str)))

def append_summary(row):
    pd.DataFrame([row]).to_csv(SUMMARY_CSV, mode="a", index=False,
                               header=not os.path.exists(SUMMARY_CSV), encoding="utf-8-sig")

# -------------------------
# Pipeline
# -------------------------
files = sorted(glob.glob(os.path.join(SCEN_FOLDER, "LPPT_N*_*.xlsx")),
               key=lambda p: (int(re.search(r"_N(\d+)_", p).group(1)), p))
for fpath in files:
    group = os.path.basename(fpath).replace("LPPT_", "").replace(".xlsx", "")   # örn. N20_Low
    if ONLY_GROUPS and group not in ONLY_GROUPS:
        continue
    N_str, density = group.split("_")
    xls = pd.ExcelFile(fpath)
    grp_out = os.path.join(OUT_FOLDER, group)
    os.makedirs(grp_out, exist_ok=True)

    for sheet in xls.sheet_names:
        scen_id = f"{group}_{sheet}"
        df_params = load_scenario(pd.read_excel(xls, sheet))
        i_kum = df_params["i"].tolist()
        o = df_params.set_index("i")["o"].to_dict()
        c = df_params.set_index("i")["c"].to_dict()
        e = df_params.set_index("i")["e_cum"].to_dict()
        sep = build_sep(i_kum, o, c)
        df_fcfs_order = df_params.sort_values(by="e_cum", kind="stable").reset_index(drop=True)
        start_pos_dict = {int(r["i"]): idx + 1 for idx, r in df_fcfs_order.iterrows()}
        df_fcfs_vars, z1_fcfs, z2_fcfs, z3_fcfs = compute_fcfs_values(df_params, sep)

        runs = [("TW", s, s, None) for s in TW_SAPMA_VALUES] + [("CPS", s, None, s) for s in CPS_S_VALUES]

        for model_type, pval, sapma, S in runs:
            if (scen_id, model_type, str(pval)) in done:
                continue
            print(f"\n===== {scen_id} | {model_type} {pval} =====")
            res = solve_model(f"{scen_id}_{model_type}_{pval}", i_kum, o, e, sep, start_pos_dict, sapma, S)

            # pozisyon kaymaları: her amacın çözümü için ayrı
            shift_vals = {}
            for zk in ("z1", "z2", "z3"):
                dfz = res[zk][1]
                if dfz.empty:
                    vals = (None, None, None, None)
                else:
                    mp = dict(zip(dfz["uçak (i)"], dfz["sıra (k)"]))
                    sh = [abs(int(mp[i]) - start_pos_dict[i]) for i in i_kum]
                    vals = (sum(1 for v in sh if v != 0), float(np.mean(sh)), int(np.sum(sh)), int(np.max(sh)))
                for key, v in zip(("num_changed", "avg_shift", "total_shift", "max_shift"), vals):
                    shift_vals[f"{key}_{zk}"] = v

            row = {"Senaryo": scen_id, "N": int(N_str[1:]), "Density": density, "Instance": sheet,
                   "ModelType": model_type, "ParamValue": pval,
                   "Model_z1": res["z1"][0], "FCFS_z1": z1_fcfs,
                   "Model_z2": res["z2"][0], "FCFS_z2": z2_fcfs,
                   "Model_z3": res["z3"][0], "FCFS_z3": z3_fcfs,
                   "Time_z1": res["z1"][3], "Time_z2": res["z2"][3], "Time_z3": res["z3"][3],
                   "Gap_z1": res["z1"][4], "Gap_z2": res["z2"][4], "Gap_z3": res["z3"][4],
                   "Status_z1": res["z1"][2], "Status_z2": res["z2"][2], "Status_z3": res["z3"][2],
                   "Feasible_z1": res["z1"][5], "Feasible_z2": res["z2"][5], "Feasible_z3": res["z3"][5],
                   **shift_vals}
            append_summary(row)

            out_name = os.path.join(grp_out, f"{scen_id}_{model_type}_{str(pval).replace(',', '_')}.xlsx")
            with pd.ExcelWriter(out_name) as writer:
                dfp = df_params.copy(); dfp["start_pos"] = dfp["i"].map(start_pos_dict)
                dfp.to_excel(writer, sheet_name="Parametreler", index=False)
                df_fcfs_vars.to_excel(writer, sheet_name="FCFS_Değişkenler", index=False)
                res["z1"][1].to_excel(writer, sheet_name="Delay", index=False)
                res["z2"][1].to_excel(writer, sheet_name="Flight Time", index=False)
                res["z3"][1].to_excel(writer, sheet_name="Makespan", index=False)
                pd.DataFrame({"Amaç": ["Total Delay", "Total Flight Time", "Makespan"],
                              "Model Değeri": [res[k][0] for k in ("z1", "z2", "z3")],
                              "Solution Time": [res[k][3] for k in ("z1", "z2", "z3")],
                              "MIPGap": [res[k][4] for k in ("z1", "z2", "z3")],
                              "Status": [res[k][2] for k in ("z1", "z2", "z3")],
                              "FCFS Değeri": [z1_fcfs, z2_fcfs, z3_fcfs]}).to_excel(writer, sheet_name="FCFS_Kıyas", index=False)
            print(f"Saved: {out_name}")

# Tüm özet → Excel
if os.path.exists(SUMMARY_CSV):
    pd.read_csv(SUMMARY_CSV).to_excel(os.path.join(OUT_FOLDER, "LPPT_summary.xlsx"), index=False)
    print("\nSummary saved.")
