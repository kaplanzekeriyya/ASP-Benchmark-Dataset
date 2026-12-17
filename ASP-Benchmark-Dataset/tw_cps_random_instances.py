# -*- coding: utf-8 -*-
# tw_cps_random_instances.py — rastgele senaryo üretip çözen sürüm
#TW ve CPS modelleri için senaryolar sırasıyla koşturuluyor
#Pozisyon kaymaları her amacın (z1, z2, z3) çözümü için ayrı hesaplanıyor
import gurobipy as gp
from gurobipy import GRB, quicksum
import pandas as pd
import numpy as np
import os

# -------------------------
# Kullanıcı ayarları
# -------------------------
N_AC = 20
cat_probs = {1: 0.1, 2: 0.6, 3: 0.3}
lambda_exp = 1/100
tw_lower = None
tw_upper = None

# TW parametre setleri
TW_SAPMA_VALUES = [200, 300, 400]   # TW modelinde kullanılacak "sapma" değerleri
# CPS parametre setleri
CPS_S_VALUES = [1, 2, 3]            # CPS modelinde kullanılacak S değerleri

SAYI_SENARYO = 1
OUT_FOLDER = "results"   # göreli çıktı klasörü
os.makedirs(OUT_FOLDER, exist_ok=True)

# Solver ayarları
M = 100000
TIME_LIMIT = 600
MIP_GAP = 0.0

# -------------------------
# Yardımcı fonksiyonlar
# -------------------------
def no_more_than_k_consecutive(lst, k=3):
    lst = lst.copy()
    while True:
        np.random.shuffle(lst)
        valid = True
        count = 1
        for i in range(1, len(lst)):
            if lst[i] == lst[i-1]:
                count += 1
                if count > k:
                    valid = False
                    break
            else:
                count = 1
        if valid:
            return lst

def generate_parameters(N, cat_probs, lambda_exp):
    while True:
        i_list = list(range(1, N+1))
        o_list = [1]*(N//2) + [2]*(N - N//2)
        o_list = no_more_than_k_consecutive(o_list, k=2)
        categories = list(cat_probs.keys())
        probs = list(cat_probs.values())
        c_list = np.random.choice(categories, size=N, p=probs).tolist()
        c_list = no_more_than_k_consecutive(c_list, k=3)
        e_list = np.random.exponential(scale=1/lambda_exp, size=N).astype(int)
        if tw_lower is not None and tw_upper is not None:
            if tw_lower <= sum(e_list) <= tw_upper:
                break
        else:
            break
    e_cum = np.cumsum(e_list)
    df_params = pd.DataFrame({
        "i": i_list,
        "o": o_list,
        "c": c_list,
        "e": e_list,
        "e_cum": e_cum
    })
    return df_params

def compute_fcfs_values(df_params_local, sep_local):
    df_ord = df_params_local.sort_values("e_cum").reset_index(drop=True)
    order = df_ord["i"].tolist()
    t_fcfs = {}
    t_fcfs[order[0]] = float(df_ord.loc[0,"e_cum"])
    for idx in range(1, len(order)):
        cur = int(order[idx])
        prev = int(order[idx-1])
        ecur = float(df_ord.loc[idx,"e_cum"])
        sep_time = sep_local[(prev, cur)]
        t_fcfs[cur] = max(ecur, t_fcfs[prev] + sep_time)
    d_fcfs = {i: max(0.0, t_fcfs[i] - float(df_params_local.loc[df_params_local["i"]==i,"e_cum"].values[0])) for i in order}
    df_fcfs_vars = pd.DataFrame({
        "uçak (i)": order,
        "t(i)": [t_fcfs[i] for i in order],
        "d(i)": [d_fcfs[i] for i in order]
    })
    z1_fcfs = sum(d_fcfs.values())
    z2_fcfs = sum(t_fcfs.values())
    z3_fcfs = max(t_fcfs.values())
    return df_fcfs_vars, z1_fcfs, z2_fcfs, z3_fcfs

def compute_shifts(df_sol, start_pos_dict):
    """Bir amacın çözümündeki pozisyonların FCFS pozisyonlarından mutlak farkları.
    Döndürür: (yeri değişen uçak sayısı, uçak başına ortalama kayma, toplam kayma, en büyük kayma)"""
    if df_sol is None or df_sol.empty:
        return None, None, None, None
    shifts = [abs(int(k) - start_pos_dict[int(i)])
              for i, k in zip(df_sol["uçak (i)"], df_sol["sıra (k)"])]
    return (sum(1 for v in shifts if v != 0), float(np.mean(shifts)),
            int(np.sum(shifts)), int(np.max(shifts)))

# -------------------------
# Summary ayarları
# -------------------------
cols_summary = [
    "Senaryo", "ModelType", "ParamValue", "S_Or_Sapma",
    "Model_z1", "FCFS_z1",
    "Model_z2", "FCFS_z2",
    "Model_z3", "FCFS_z3",
    "Time_z1", "Time_z2", "Time_z3",
    "Gap_z1", "Gap_z2", "Gap_z3",
    "Status_z1", "Status_z2", "Status_z3",
    "num_changed_z1", "avg_shift_z1", "total_shift_z1", "max_shift_z1",
    "num_changed_z2", "avg_shift_z2", "total_shift_z2", "max_shift_z2",
    "num_changed_z3", "avg_shift_z3", "total_shift_z3", "max_shift_z3"
]
summary_rows = []


# -------------------------
# Pipeline: senaryolar
# -------------------------
for senaryo in range(1, SAYI_SENARYO+1):
    print(f"\n===== SENARYO {senaryo} =====")
    df_params = generate_parameters(N_AC, cat_probs, lambda_exp)

    # kümeler ve param sözlükleri
    i_kum = df_params["i"].tolist()
    k_kum = i_kum
    o = df_params.set_index("i")["o"].to_dict()
    c = df_params.set_index("i")["c"].to_dict()
    e = df_params.set_index("i")["e_cum"].to_dict()  # modelde e_cum kullanılıyor

    # sep matrisi oluştur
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
            if o[i]==1 and o[j]==1:
                sep[i,j] = sep_11[(c[i],c[j])]
            elif o[i]==1 and o[j]==2:
                sep[i,j] = sep_12[(c[i],c[j])]
            elif o[i]==2 and o[j]==1:
                sep[i,j] = sep_21[(c[i],c[j])]
            elif o[i]==2 and o[j]==2:
                sep[i,j] = sep_22[(c[i],c[j])]

    # FCFS başlangıç pozisyonu (start_pos_dict) - BU HİÇBİR ZAMAN NONE OLMAMALI
    df_fcfs_order = df_params.sort_values(by="e_cum").reset_index(drop=True)
    start_pos_dict = { int(row['i']): idx+1 for idx, row in df_fcfs_order.iterrows() }

    # Güvenlik kontrolü (opsiyonel)
    if any(v is None for v in start_pos_dict.values()):
        raise ValueError("start_pos_dict içinde None var! Bu olmamalı.")

    # Model tipleri: TW (sapma parametreleri) ve CPS (S parametreleri)
    # 1) TW modelleri (sapma değerleriyle)
    for sapma in TW_SAPMA_VALUES:
        model_type = "TW"
        param_value = sapma
        print(f"\n--- {model_type} model, sapma = {sapma} ---")

        # Model oluştur
        mdl = gp.Model(f"SC{senaryo}_TW_sapma{sapma}")
        mdl.Params.TimeLimit = TIME_LIMIT
        mdl.Params.MIPGap = MIP_GAP

        # Değişkenler (ortak)
        x = mdl.addVars(i_kum, k_kum, vtype=GRB.BINARY, name="x")
        t = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
        d = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="d")
        w = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="w")
        Cenb = mdl.addVar(vtype=GRB.CONTINUOUS, name="Cenb")
        z1 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z1")
        z2 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z2")
        z3 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z3")

        # Kısıtlar (ortak)
        mdl.addConstrs((t[i] >= -M*(1-x[i,1]) for i in i_kum), name="k1")
        mdl.addConstrs((t[j] >= t[i] + sep[i,j] - M*(2-x[i,k-1]-x[j,k]) + w[j]
                        for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k2")
        mdl.addConstrs((t[j] <= t[i] + sep[i,j] + M*(2-x[i,k-1]-x[j,k]) + w[j]
                        for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k3")
        mdl.addConstrs((d[i] >= t[i] - e[i] for i in i_kum), name="k4")
        mdl.addConstrs((quicksum(x[i,k] for i in i_kum) == 1 for k in k_kum), name="k5")
        mdl.addConstrs((quicksum(x[i,k] for k in k_kum) == 1 for i in i_kum), name="k6")

        # TW özel kısıtları (sapma parametresi ile)
        mdl.addConstrs((t[i] >= e[i] for i in i_kum), name="k7")
        mdl.addConstrs((t[i] <= e[i] + (sapma if o[i]==1 else sapma) for i in i_kum), name="k8")
        # (Not: burada sapma_inis/sapma_kalkis yerine tek sapma kullandım — eğer inis/kalkış ayrımı istersen ayarla.)

        # Extract fonksiyonu
        def extract_sol_local(xvars, tvars, dvars, wvars):
            x_sol = []
            for i in i_kum:
                for k in k_kum:
                    if xvars[i,k].X > 0.5:
                        x_sol.append([i,k])
            df_x = pd.DataFrame(x_sol, columns=["uçak (i)","sıra (k)"])
            df_td = pd.DataFrame({
                "uçak (i)": i_kum,
                "t(i)": [tvars[i].X for i in i_kum],
                "d(i)": [dvars[i].X for i in i_kum],
                "w(i)": [wvars[i].X for i in i_kum]
            })
            return pd.merge(df_x, df_td, on="uçak (i)", how="left")

        # --- Aşamalar: z1,z2,z3 (TW model)
        # 1) z1
        cons_delay = mdl.addConstr(z1 == quicksum(d[i] for i in i_kum), name="amac1")
        mdl.setObjective(z1, GRB.MINIMIZE)
        mdl.optimize()
        status1 = mdl.Status; time1 = mdl.Runtime; gap1 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z1_opt = z1.X; df_merged1 = extract_sol_local(x, t, d, w)
        else:
            print(f"TW sapma={sapma} - Z1 infeasible/no incumbent.")
            z1_opt = None
            df_merged1 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_TW_sapma{sapma}_z1.ilp"))
            except Exception:
                pass

        # 2) z2
        mdl.remove(cons_delay)
        cons_time = mdl.addConstr(z2 == quicksum(t[i] for i in i_kum), name="amac2")
        mdl.setObjective(z2, GRB.MINIMIZE)
        mdl.optimize()
        status2 = mdl.Status; time2 = mdl.Runtime; gap2 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z2_opt = z2.X; df_merged2 = extract_sol_local(x, t, d, w)
        else:
            print(f"TW sapma={sapma} - Z2 infeasible/no incumbent.")
            z2_opt = None
            df_merged2 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_TW_sapma{sapma}_z2.ilp"))
            except Exception:
                pass

        # 3) z3
        mdl.remove(cons_time)
        mdl.addConstrs((Cenb >= t[i] for i in i_kum), name="k9")
        cons_cenb = mdl.addConstr(z3 == Cenb, name="amac3")
        mdl.setObjective(z3, GRB.MINIMIZE)
        mdl.optimize()
        status3 = mdl.Status; time3 = mdl.Runtime; gap3 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z3_opt = z3.X; df_merged3 = extract_sol_local(x, t, d, w)
        else:
            print(f"TW sapma={sapma} - Z3 infeasible/no incumbent.")
            z3_opt = None
            df_merged3 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_TW_sapma{sapma}_z3.ilp"))
            except Exception:
                pass

        # FCFS for comparison
        df_fcfs_vars, z1_fcfs, z2_fcfs, z3_fcfs = compute_fcfs_values(df_params, sep)

        # Pozisyon kaymaları: her amacın çözümü için ayrı
        shift_vals = {}
        for zk, df_sol in ((1, df_merged1), (2, df_merged2), (3, df_merged3)):
            nc, avg_s, tot_s, max_s = compute_shifts(df_sol, start_pos_dict)
            shift_vals.update({f"num_changed_z{zk}": nc, f"avg_shift_z{zk}": avg_s,
                               f"total_shift_z{zk}": tot_s, f"max_shift_z{zk}": max_s})

        # summary kaydı
        summary_rows.append({
            "Senaryo": senaryo, "ModelType": "TW", "ParamValue": sapma, "S_Or_Sapma": sapma,
            "Model_z1": z1_opt, "FCFS_z1": z1_fcfs,
            "Model_z2": z2_opt, "FCFS_z2": z2_fcfs,
            "Model_z3": z3_opt, "FCFS_z3": z3_fcfs,
            "Time_z1": time1, "Time_z2": time2, "Time_z3": time3,
            "Gap_z1": gap1, "Gap_z2": gap2, "Gap_z3": gap3,
            "Status_z1": status1, "Status_z2": status2, "Status_z3": status3,
            **shift_vals
        })

        # Excel çıktı (her sapma için ayrı dosya)
        out_name = os.path.join(OUT_FOLDER, f"scenario{senaryo}_TW_sapma{sapma}.xlsx")
        with pd.ExcelWriter(out_name) as writer:
            df_params_copy = df_params.copy()
            df_params_copy["start_pos"] = df_params_copy["i"].map(start_pos_dict)
            df_params_copy.to_excel(writer, sheet_name="Parametreler", index=False)
            df_fcfs_vars.to_excel(writer, sheet_name="FCFS_Değişkenler", index=False)
            df_merged1.to_excel(writer, sheet_name="Delay", index=False)
            df_merged2.to_excel(writer, sheet_name="Flight Time", index=False)
            df_merged3.to_excel(writer, sheet_name="Cenb", index=False)
            pd.DataFrame({
                "Amaç": ["Total Delay","Total Flight Time","Cenb"],
                "Model Değeri": [z1_opt, z2_opt, z3_opt],
                "Solution Time": [time1, time2, time3],
                "MIPGap": [gap1, gap2, gap3],
                "Status": [status1, status2, status3],
                "FCFS Değeri": [z1_fcfs, z2_fcfs, z3_fcfs],
                "num_changed": [shift_vals[f"num_changed_z{zk}"] for zk in (1, 2, 3)],
                "avg_shift": [shift_vals[f"avg_shift_z{zk}"] for zk in (1, 2, 3)],
                "total_shift": [shift_vals[f"total_shift_z{zk}"] for zk in (1, 2, 3)],
                "max_shift": [shift_vals[f"max_shift_z{zk}"] for zk in (1, 2, 3)]
            }).to_excel(writer, sheet_name="FCFS_Kıyas", index=False)
        print(f"Saved: {out_name}")

    # 2) CPS modelleri (S değerleriyle)
    for S in CPS_S_VALUES:
        model_type = "CPS"
        param_value = S
        print(f"\n--- {model_type} model, S = {S} ---")

        # Model oluştur
        mdl = gp.Model(f"SC{senaryo}_CPS_S{S}")
        mdl.Params.TimeLimit = TIME_LIMIT
        mdl.Params.MIPGap = MIP_GAP

        # Değişkenler (ortak)
        x = mdl.addVars(i_kum, k_kum, vtype=GRB.BINARY, name="x")
        t = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
        d = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="d")
        w = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="w")
        Cenb = mdl.addVar(vtype=GRB.CONTINUOUS, name="Cenb")
        z1 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z1")
        z2 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z2")
        z3 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z3")
        # CPS-specific
        pos = mdl.addVars(i_kum, vtype=GRB.INTEGER, name="pos")

        # Kısıtlar (ortak)
        mdl.addConstrs((t[i] >= -M*(1-x[i,1]) for i in i_kum), name="k1")
        mdl.addConstrs((t[j] >= t[i] + sep[i,j] - M*(2-x[i,k-1]-x[j,k]) + w[j]
                        for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k2")
        mdl.addConstrs((t[j] <= t[i] + sep[i,j] + M*(2-x[i,k-1]-x[j,k]) + w[j]
                        for i in i_kum for j in i_kum for k in k_kum if k>1 and i!=j), name="k3")
        mdl.addConstrs((d[i] >= t[i] - e[i] for i in i_kum), name="k4")
        mdl.addConstrs((quicksum(x[i,k] for i in i_kum) == 1 for k in k_kum), name="k5")
        mdl.addConstrs((quicksum(x[i,k] for k in k_kum) == 1 for i in i_kum), name="k6")
        # TW özel kısıtları (sapma parametresi ile)
        mdl.addConstrs((t[i] >= e[i] for i in i_kum), name="k7")
        # CPS özel kısıtları
        mdl.addConstrs((pos[i] == quicksum(k * x[i,k] for k in k_kum) for i in i_kum), name="pos_def")
        mdl.addConstrs((pos[i] - start_pos_dict[i] <= S for i in i_kum), name="CPS_up")
        mdl.addConstrs((start_pos_dict[i] - pos[i] <= S for i in i_kum), name="CPS_down")

        # Extract fonksiyonu (aynı)
        def extract_sol_local(xvars, tvars, dvars, wvars):
            x_sol = []
            for i in i_kum:
                for k in k_kum:
                    if xvars[i,k].X > 0.5:
                        x_sol.append([i,k])
            df_x = pd.DataFrame(x_sol, columns=["uçak (i)","sıra (k)"])
            df_td = pd.DataFrame({
                "uçak (i)": i_kum,
                "t(i)": [tvars[i].X for i in i_kum],
                "d(i)": [dvars[i].X for i in i_kum],
                "w(i)": [wvars[i].X for i in i_kum]
            })
            return pd.merge(df_x, df_td, on="uçak (i)", how="left")

        # --- Aşamalar: z1,z2,z3 (CPS model) ---
        # z1
        cons_delay = mdl.addConstr(z1 == quicksum(d[i] for i in i_kum), name="amac1")
        mdl.setObjective(z1, GRB.MINIMIZE)
        mdl.optimize()
        status1 = mdl.Status; time1 = mdl.Runtime; gap1 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z1_opt = z1.X; df_merged1 = extract_sol_local(x, t, d, w)
        else:
            print(f"CPS S={S} - Z1 infeasible/no incumbent.")
            z1_opt = None
            df_merged1 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_CPS_S{S}_z1.ilp"))
            except Exception:
                pass

        # z2
        mdl.remove(cons_delay)
        cons_time = mdl.addConstr(z2 == quicksum(t[i] for i in i_kum), name="amac2")
        mdl.setObjective(z2, GRB.MINIMIZE)
        mdl.optimize()
        status2 = mdl.Status; time2 = mdl.Runtime; gap2 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z2_opt = z2.X; df_merged2 = extract_sol_local(x, t, d, w)
        else:
            print(f"CPS S={S} - Z2 infeasible/no incumbent.")
            z2_opt = None
            df_merged2 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_CPS_S{S}_z2.ilp"))
            except Exception:
                pass

        # z3
        mdl.remove(cons_time)
        mdl.addConstrs((Cenb >= t[i] for i in i_kum), name="k9")
        cons_cenb = mdl.addConstr(z3 == Cenb, name="amac3")
        mdl.setObjective(z3, GRB.MINIMIZE)
        mdl.optimize()
        status3 = mdl.Status; time3 = mdl.Runtime; gap3 = mdl.MIPGap if mdl.MIPGap < 1e10 else None
        if mdl.SolCount > 0:
            z3_opt = z3.X; df_merged3 = extract_sol_local(x, t, d, w)
        else:
            print(f"CPS S={S} - Z3 infeasible/no incumbent.")
            z3_opt = None
            df_merged3 = pd.DataFrame(columns=["uçak (i)","sıra (k)","t(i)","d(i)","w(i)"])
            try:
                mdl.computeIIS(); mdl.write(os.path.join(OUT_FOLDER, f"infeasible_SC{senaryo}_CPS_S{S}_z3.ilp"))
            except Exception:
                pass

        # FCFS
        df_fcfs_vars, z1_fcfs, z2_fcfs, z3_fcfs = compute_fcfs_values(df_params, sep)

        # Pozisyon kaymaları: her amacın çözümü için ayrı
        shift_vals = {}
        for zk, df_sol in ((1, df_merged1), (2, df_merged2), (3, df_merged3)):
            nc, avg_s, tot_s, max_s = compute_shifts(df_sol, start_pos_dict)
            shift_vals.update({f"num_changed_z{zk}": nc, f"avg_shift_z{zk}": avg_s,
                               f"total_shift_z{zk}": tot_s, f"max_shift_z{zk}": max_s})

        # summary kaydı
        summary_rows.append({
            "Senaryo": senaryo, "ModelType": "CPS", "ParamValue": S, "S_Or_Sapma": S,
            "Model_z1": z1_opt, "FCFS_z1": z1_fcfs,
            "Model_z2": z2_opt, "FCFS_z2": z2_fcfs,
            "Model_z3": z3_opt, "FCFS_z3": z3_fcfs,
            "Time_z1": time1, "Time_z2": time2, "Time_z3": time3,
            "Gap_z1": gap1, "Gap_z2": gap2, "Gap_z3": gap3,
            "Status_z1": status1, "Status_z2": status2, "Status_z3": status3,
            **shift_vals
        })

        # Excel çıktı
        out_name = os.path.join(OUT_FOLDER, f"scenario{senaryo}_CPS_S{S}.xlsx")
        with pd.ExcelWriter(out_name) as writer:
            df_params_copy = df_params.copy()
            df_params_copy["start_pos"] = df_params_copy["i"].map(start_pos_dict)
            df_params_copy.to_excel(writer, sheet_name="Parametreler", index=False)
            df_fcfs_vars.to_excel(writer, sheet_name="FCFS_Değişkenler", index=False)
            df_merged1.to_excel(writer, sheet_name="Delay", index=False)
            df_merged2.to_excel(writer, sheet_name="Flight Time", index=False)
            df_merged3.to_excel(writer, sheet_name="Cenb", index=False)
            pd.DataFrame({
                "Amaç": ["Total Delay","Total Flight Time","Cenb"],
                "Model Değeri": [z1_opt, z2_opt, z3_opt],
                "Solution Time": [time1, time2, time3],
                "MIPGap": [gap1, gap2, gap3],
                "Status": [status1, status2, status3],
                "FCFS Değeri": [z1_fcfs, z2_fcfs, z3_fcfs],
                "num_changed": [shift_vals[f"num_changed_z{zk}"] for zk in (1, 2, 3)],
                "avg_shift": [shift_vals[f"avg_shift_z{zk}"] for zk in (1, 2, 3)],
                "total_shift": [shift_vals[f"total_shift_z{zk}"] for zk in (1, 2, 3)],
                "max_shift": [shift_vals[f"max_shift_z{zk}"] for zk in (1, 2, 3)]
            }).to_excel(writer, sheet_name="FCFS_Kıyas", index=False)
        print(f"Saved: {out_name}")
        

# Tüm özetleri tek excelde kaydet
df_summary = pd.DataFrame(summary_rows)
summary_path = os.path.join(OUT_FOLDER, "TW_vs_CPS_sensitivity_summary.xlsx")
df_summary.to_excel(summary_path, index=False)
print(f"\nSummary saved: {summary_path}")
