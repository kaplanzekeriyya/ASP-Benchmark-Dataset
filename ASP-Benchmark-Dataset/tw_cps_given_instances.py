# -*- coding: utf-8 -*-
"""
tw_cps_given_instances.py — TW ve CPS kısıtlarının karşılaştırmalı analizi (Aircraft Sequencing Problem)
Paylaşım sürümü

Çalışma modları
---------------
MODE = "read"     : SCEN_FOLDER içindeki senaryo dosyalarını (.xlsx) okur ve çözer.
                    Makaledeki sonuçları yeniden üretmek için bu mod kullanılır.
MODE = "generate" : N_LIST x DENSITIES x N_SCEN kadar yeni senaryo üretir (SEED ile),
                    senaryoları SCEN_FOLDER'a kaydeder ve çözer.

Senaryo dosyası biçimi (ilk sayfa veya "Parametreler" sayfası)
--------------------------------------------------------------
i        : uçak numarası
o        : operasyon tipi (1 = varış, 2 = kalkış)
c        : iz türbülansı kategorisi (1 = Light, 2 = Medium, 3 = Heavy)
e        : ardışık iki operasyon arasındaki süre (s)
e_cum    : hedef operasyon zamanı (s)
start_pos: FCFS sırasındaki pozisyon (yoksa e_cum'a göre hesaplanır)

Her senaryo için TW (200/300/400 s) ve CPS (k = 1/2/3) modelleri kurulur ve üç amaç
(z1: toplam gecikme, z2: toplam uçuş süresi [sum t_i], z3: makespan) aynı model
üzerinde sırasıyla çözülür. Pozisyon kaymaları her amacın çözümü için ayrı hesaplanır.
"""
import glob
import os

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB, quicksum

# -------------------------
# Kullanıcı ayarları
# -------------------------
MODE = "read"                 # "read" veya "generate"
SCEN_FOLDER = "scenarios"     # senaryo dosyalarının klasörü (alt klasörler dahil taranır)
OUT_FOLDER = "results"        # sonuç klasörü
SKIP_EXISTING = True          # sonucu zaten olan koşuları atla (kesilen çalışmaya devam etmek için)

# "generate" modu ayarları
SEED = 2026
N_LIST = [20, 25, 30, 35, 40]                         # uçak sayıları
DENSITIES = {"Low": 115, "Medium": 95, "High": 75}    # ortalama gelişler arası süre (s)
N_SCEN = 25                                           # her (N, yoğunluk) için senaryo sayısı
cat_probs = {1: 0.1, 2: 0.6, 3: 0.3}                  # L / M / H oranları

# Model parametreleri
TW_SAPMA_VALUES = [200, 300, 400]   # TW genişliği (s)
CPS_S_VALUES = [1, 2, 3]            # CPS en büyük pozisyon kayması

# Solver ayarları
M = 100000
TIME_LIMIT = 600
MIP_GAP = 0.0

OBJ_NAMES = {1: "Total Delay", 2: "Total Flight Time", 3: "Makespan"}
SOL_COLS = ["uçak (i)", "sıra (k)", "t(i)", "d(i)", "w(i)"]

# Ayırma süreleri (s), Tablo 1 – kategori kodu c: 1=L, 2=M, 3=H
SEP_11 = {(1, 1): 82, (1, 2): 69, (1, 3): 60,          # varış -> varış
          (2, 1): 131, (2, 2): 69, (2, 3): 60,
          (3, 1): 196, (3, 2): 157, (3, 3): 96}
SEP_12 = {(ci, cj): 75 for ci in (1, 2, 3) for cj in (1, 2, 3)}   # varış -> kalkış
SEP_21 = {(ci, cj): 60 for ci in (1, 2, 3) for cj in (1, 2, 3)}   # kalkış -> varış
SEP_22 = {(1, 1): 60, (1, 2): 60, (1, 3): 60,          # kalkış -> kalkış
          (2, 1): 60, (2, 2): 60, (2, 3): 60,
          (3, 1): 120, (3, 2): 120, (3, 3): 90}


# -------------------------
# Senaryo üretimi ("generate" modu)
# -------------------------
def no_more_than_k_consecutive(lst, rng, k=3):
    """Listeyi, aynı değerden en fazla k tanesi art arda gelecek şekilde karıştırır."""
    lst = list(lst)
    while True:
        rng.shuffle(lst)
        count, valid = 1, True
        for i in range(1, len(lst)):
            count = count + 1 if lst[i] == lst[i - 1] else 1
            if count > k:
                valid = False
                break
        if valid:
            return lst


def generate_parameters(N, cat_probs, mean_iat, rng):
    """Eşit sayıda varış/kalkış (art arda en fazla 2 aynı tip), art arda en fazla 3 aynı
    kategori, üstel dağılımlı ve tam saniyeye aşağı yuvarlanmış gelişler arası süreler."""
    o_list = [1] * (N // 2) + [2] * (N - N // 2)
    o_list = no_more_than_k_consecutive(o_list, rng, k=2)
    c_list = rng.choice(list(cat_probs.keys()), size=N, p=list(cat_probs.values())).tolist()
    c_list = no_more_than_k_consecutive(c_list, rng, k=3)
    e_list = rng.exponential(scale=mean_iat, size=N).astype(int)
    df = pd.DataFrame({"i": range(1, N + 1), "o": o_list, "c": c_list,
                       "e": e_list, "e_cum": np.cumsum(e_list)})
    df["start_pos"] = df["e_cum"].rank(method="first").astype(int)
    return df


def generate_scenarios():
    """Senaryoları üretir, SCEN_FOLDER'a kaydeder ve dosya yollarını döndürür."""
    rng = np.random.default_rng(SEED)
    paths = []
    for N in N_LIST:
        for dens, mean_iat in DENSITIES.items():
            folder = os.path.join(SCEN_FOLDER, f"N{N}")
            os.makedirs(folder, exist_ok=True)
            for s in range(1, N_SCEN + 1):
                df = generate_parameters(N, cat_probs, mean_iat, rng)
                path = os.path.join(folder, f"N{N}_{dens}_{s:02d}.xlsx")
                df.to_excel(path, sheet_name="Parametreler", index=False)
                paths.append(path)
    print(f"{len(paths)} senaryo üretildi -> {SCEN_FOLDER}")
    return paths


# -------------------------
# Senaryo okuma ("read" modu)
# -------------------------
def load_scenario(path):
    xls = pd.ExcelFile(path)
    sheet = "Parametreler" if "Parametreler" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet)
    df.columns = [str(col).strip() for col in df.columns]
    missing = {"i", "o", "c", "e_cum"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: eksik sütun(lar) {missing}")
    df = df.dropna(subset=["i"]).copy()
    for col in ("i", "o", "c"):
        df[col] = df[col].astype(int)
    df["e_cum"] = df["e_cum"].astype(float)
    if "start_pos" not in df.columns or df["start_pos"].isna().any():
        df["start_pos"] = df["e_cum"].rank(method="first").astype(int)
    df["start_pos"] = df["start_pos"].astype(int)
    return df.reset_index(drop=True)


# -------------------------
# Yardımcı fonksiyonlar
# -------------------------
def build_sep(o, c, i_kum):
    sep = {}
    for i in i_kum:
        for j in i_kum:
            if o[i] == 1 and o[j] == 1:
                sep[i, j] = SEP_11[(c[i], c[j])]
            elif o[i] == 1 and o[j] == 2:
                sep[i, j] = SEP_12[(c[i], c[j])]
            elif o[i] == 2 and o[j] == 1:
                sep[i, j] = SEP_21[(c[i], c[j])]
            else:
                sep[i, j] = SEP_22[(c[i], c[j])]
    return sep


def compute_fcfs_values(df_params, sep):
    """FCFS sırası start_pos'a göre alınır (eşit hedef zamanlarda sıra tutarlı kalır)."""
    df_ord = df_params.sort_values("start_pos").reset_index(drop=True)
    order = df_ord["i"].tolist()
    e = dict(zip(df_ord["i"], df_ord["e_cum"]))
    t_fcfs = {order[0]: e[order[0]]}
    for idx in range(1, len(order)):
        cur, prev = order[idx], order[idx - 1]
        t_fcfs[cur] = max(e[cur], t_fcfs[prev] + sep[prev, cur])
    d_fcfs = {i: max(0.0, t_fcfs[i] - e[i]) for i in order}
    df_fcfs_vars = pd.DataFrame({"uçak (i)": order,
                                 "t(i)": [t_fcfs[i] for i in order],
                                 "d(i)": [d_fcfs[i] for i in order]})
    return df_fcfs_vars, sum(d_fcfs.values()), sum(t_fcfs.values()), max(t_fcfs.values())


def compute_shifts(df_sol, start_pos_dict):
    """Çözümdeki pozisyonların FCFS pozisyonlarından mutlak farkları."""
    if df_sol.empty:
        return None, None, None, None
    shifts = [abs(int(k) - start_pos_dict[int(i)])
              for i, k in zip(df_sol["uçak (i)"], df_sol["sıra (k)"])]
    return (sum(1 for s in shifts if s != 0),   # yeri değişen uçak sayısı
            float(np.mean(shifts)),             # uçak başına ortalama kayma
            int(np.sum(shifts)),                # toplam kayma
            int(np.max(shifts)))                # en büyük kayma


# -------------------------
# Model kurma ve çözme
# -------------------------
def solve_model(df_params, model_type, param, scen_id):
    i_kum = df_params["i"].tolist()
    k_kum = list(range(1, len(i_kum) + 1))
    o = dict(zip(df_params["i"], df_params["o"]))
    c = dict(zip(df_params["i"], df_params["c"]))
    e = dict(zip(df_params["i"], df_params["e_cum"]))
    start_pos_dict = dict(zip(df_params["i"], df_params["start_pos"]))
    sep = build_sep(o, c, i_kum)

    mdl = gp.Model(f"{scen_id}_{model_type}{param}")
    mdl.Params.TimeLimit = TIME_LIMIT
    mdl.Params.MIPGap = MIP_GAP

    # Değişkenler
    x = mdl.addVars(i_kum, k_kum, vtype=GRB.BINARY, name="x")
    t = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="t")
    d = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="d")
    w = mdl.addVars(i_kum, lb=0.0, vtype=GRB.CONTINUOUS, name="w")
    Cenb = mdl.addVar(vtype=GRB.CONTINUOUS, name="Cenb")
    z1 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z1")
    z2 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z2")
    z3 = mdl.addVar(vtype=GRB.CONTINUOUS, name="z3")

    # Ortak kısıtlar
    mdl.addConstrs((t[i] >= -M * (1 - x[i, 1]) for i in i_kum), name="k1")
    mdl.addConstrs((t[j] >= t[i] + sep[i, j] - M * (2 - x[i, k - 1] - x[j, k]) + w[j]
                    for i in i_kum for j in i_kum for k in k_kum if k > 1 and i != j), name="k2")
    mdl.addConstrs((t[j] <= t[i] + sep[i, j] + M * (2 - x[i, k - 1] - x[j, k]) + w[j]
                    for i in i_kum for j in i_kum for k in k_kum if k > 1 and i != j), name="k3")
    mdl.addConstrs((d[i] >= t[i] - e[i] for i in i_kum), name="k4")
    mdl.addConstrs((quicksum(x[i, k] for i in i_kum) == 1 for k in k_kum), name="k5")
    mdl.addConstrs((quicksum(x[i, k] for k in k_kum) == 1 for i in i_kum), name="k6")
    mdl.addConstrs((t[i] >= e[i] for i in i_kum), name="k7")   # erken operasyon yok

    # Modele özel kısıtlar
    if model_type == "TW":
        mdl.addConstrs((t[i] <= e[i] + param for i in i_kum), name="k8")
    else:  # CPS
        pos = mdl.addVars(i_kum, vtype=GRB.INTEGER, name="pos")
        mdl.addConstrs((pos[i] == quicksum(k * x[i, k] for k in k_kum) for i in i_kum), name="pos_def")
        mdl.addConstrs((pos[i] - start_pos_dict[i] <= param for i in i_kum), name="CPS_up")
        mdl.addConstrs((start_pos_dict[i] - pos[i] <= param for i in i_kum), name="CPS_down")

    def extract_sol():
        x_sol = [[i, k] for i in i_kum for k in k_kum if x[i, k].X > 0.5]
        df_x = pd.DataFrame(x_sol, columns=["uçak (i)", "sıra (k)"])
        df_td = pd.DataFrame({"uçak (i)": i_kum,
                              "t(i)": [t[i].X for i in i_kum],
                              "d(i)": [d[i].X for i in i_kum],
                              "w(i)": [w[i].X for i in i_kum]})
        return pd.merge(df_x, df_td, on="uçak (i)", how="left").sort_values("sıra (k)")

    def run(zvar):
        mdl.setObjective(zvar, GRB.MINIMIZE)
        mdl.optimize()
        status, runtime = mdl.Status, mdl.Runtime
        if mdl.SolCount > 0:
            gap = mdl.MIPGap if mdl.MIPGap < 1e10 else None
            return zvar.X, extract_sol(), status, runtime, gap
        print(f"{scen_id} {model_type}={param}: olurlu çözüm bulunamadı (status {status}).")
        return None, pd.DataFrame(columns=SOL_COLS), status, runtime, None

    # Amaçlar aynı model üzerinde sırasıyla çözülür
    res = {}
    cons = mdl.addConstr(z1 == quicksum(d[i] for i in i_kum), name="amac1")
    res[1] = run(z1)
    mdl.remove(cons)
    cons = mdl.addConstr(z2 == quicksum(t[i] for i in i_kum), name="amac2")
    res[2] = run(z2)
    mdl.remove(cons)
    mdl.addConstrs((Cenb >= t[i] for i in i_kum), name="k9")
    mdl.addConstr(z3 == Cenb, name="amac3")
    res[3] = run(z3)
    mdl.dispose()

    df_fcfs_vars, *fcfs = compute_fcfs_values(df_params, sep)

    row = {"Senaryo": scen_id, "N": len(i_kum), "ModelType": model_type, "ParamValue": param}
    for z in (1, 2, 3):
        val, sol, status, runtime, gap = res[z]
        row[f"Model_z{z}"] = val
        row[f"FCFS_z{z}"] = fcfs[z - 1]
        row[f"Per.Imp_{z}"] = (100 * (fcfs[z - 1] - val) / fcfs[z - 1]
                               if val is not None and fcfs[z - 1] > 0 else None)
        row[f"Time_z{z}"] = runtime
        row[f"Gap_z{z}"] = gap
        row[f"Status_z{z}"] = status
        nc, avg_s, tot_s, max_s = compute_shifts(sol, start_pos_dict)
        row[f"num_changed_z{z}"] = nc
        row[f"avg_shift_z{z}"] = avg_s
        row[f"total_shift_z{z}"] = tot_s
        row[f"max_shift_z{z}"] = max_s
    return row, res, df_fcfs_vars


def save_run(path, df_params, res, df_fcfs_vars, row):
    with pd.ExcelWriter(path) as writer:
        df_params.to_excel(writer, sheet_name="Parametreler", index=False)
        df_fcfs_vars.to_excel(writer, sheet_name="FCFS_Değişkenler", index=False)
        res[1][1].to_excel(writer, sheet_name="Delay", index=False)
        res[2][1].to_excel(writer, sheet_name="Flight Time", index=False)
        res[3][1].to_excel(writer, sheet_name="Makespan", index=False)
        pd.DataFrame({
            "Amaç": [OBJ_NAMES[z] for z in (1, 2, 3)],
            "Model Değeri": [row[f"Model_z{z}"] for z in (1, 2, 3)],
            "FCFS Değeri": [row[f"FCFS_z{z}"] for z in (1, 2, 3)],
            "İyileşme (%)": [row[f"Per.Imp_{z}"] for z in (1, 2, 3)],
            "Solution Time": [row[f"Time_z{z}"] for z in (1, 2, 3)],
            "MIPGap": [row[f"Gap_z{z}"] for z in (1, 2, 3)],
            "Status": [row[f"Status_z{z}"] for z in (1, 2, 3)],
            "num_changed": [row[f"num_changed_z{z}"] for z in (1, 2, 3)],
            "avg_shift": [row[f"avg_shift_z{z}"] for z in (1, 2, 3)],
            "total_shift": [row[f"total_shift_z{z}"] for z in (1, 2, 3)],
            "max_shift": [row[f"max_shift_z{z}"] for z in (1, 2, 3)],
        }).to_excel(writer, sheet_name="FCFS_Kıyas", index=False)


# -------------------------
# Ana akış
# -------------------------
def main():
    os.makedirs(OUT_FOLDER, exist_ok=True)
    if MODE == "generate":
        scen_paths = generate_scenarios()
    elif MODE == "read":
        scen_paths = sorted(p for p in glob.glob(os.path.join(SCEN_FOLDER, "**", "*.xlsx"), recursive=True)
                            if not os.path.basename(p).startswith("~$"))
        if not scen_paths:
            raise FileNotFoundError(f"'{SCEN_FOLDER}' klasöründe senaryo dosyası bulunamadı.")
    else:
        raise ValueError('MODE "read" veya "generate" olmalıdır.')

    summary_path = os.path.join(OUT_FOLDER, "TW_vs_CPS_summary.csv")
    runs = ([("TW", v) for v in TW_SAPMA_VALUES] + [("CPS", v) for v in CPS_S_VALUES])

    for path in scen_paths:
        scen_id = os.path.splitext(os.path.basename(path))[0]
        df_params = load_scenario(path)
        print(f"\n===== {scen_id} (N = {len(df_params)}) =====")
        for model_type, param in runs:
            out_name = os.path.join(OUT_FOLDER, f"{scen_id}_{model_type}{param}.xlsx")
            if SKIP_EXISTING and os.path.exists(out_name):
                print(f"Atlandı (mevcut): {out_name}")
                continue
            row, res, df_fcfs_vars = solve_model(df_params, model_type, param, scen_id)
            save_run(out_name, df_params, res, df_fcfs_vars, row)
            pd.DataFrame([row]).to_csv(summary_path, mode="a", index=False,
                                       header=not os.path.exists(summary_path))
            print(f"Kaydedildi: {out_name}")

    print(f"\nÖzet: {summary_path}")


if __name__ == "__main__":
    main()
