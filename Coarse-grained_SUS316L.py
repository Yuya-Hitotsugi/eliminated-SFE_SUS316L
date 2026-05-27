import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# =========================
# ユーザーが編集するパラメータ
# =========================

# 入力ファイル名（この .py と同じフォルダに置く想定）
COARSE_FILE = r"C:\Users\yuyah\OneDrive\デスクトップ\材料力学研究室\SFE推定スクリプト用\260525-SFE_nanoSUS_Dummy.xlsx"

# 材料定数（SUS316L を想定）
B_NM = 0.255   # バーガースベクトルの大きさ [nm]
M_SCHMID = 0.40   # Schmid 因子（無次元）

# Hall–Petch 係数 k_HP [MPa * μm^0.5]
K_HP = 100.0

# 平均結晶粒径 [μm]
D_COARSE_UM = 60.0

# 粗大粒材の SFE を基準値としてキャリブレーション [mJ/m^2]
SFE_REF_COARSE = 35.0

# 加工硬化率の平滑化割合（7%）
SMOOTH_FRAC = 0.07


# =========================
# 基本関数群
# =========================

def load_stress_strain(path: str):
    """
    Excel ファイルから応力・ひずみを読み込む。
    必要な列名: 'stress', 'strain' （公称応力 [MPa], 公称ひずみ [-]）
    """
    df = pd.read_excel(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    s = df["stress"].astype(float).to_numpy()
    e = df["strain"].astype(float).to_numpy()

    m = np.isfinite(s) & np.isfinite(e)
    s, e = s[m], e[m]

    # ひずみで昇順ソート
    order = np.argsort(e)
    return s[order], e[order]


def fit_youngs_modulus(stress, strain):
    """
    弾性域近傍でヤング率を線形回帰で求める。
    念のため二段階でウィンドウを試す。
    """
    mask = (strain >= 0.0005) & (strain <= 0.0015)
    if mask.sum() < 5:
        mask = (strain >= 0.0003) & (strain <= 0.0020)
    E, intercept = np.polyfit(strain[mask], stress[mask], 1)
    return E, intercept


def compute_true_stress_strain(stress_eng, strain_eng):
    """
    公称応力・ひずみ → 真応力・真ひずみ
    """
    stress_true = stress_eng * (1.0 + strain_eng)
    strain_true = np.log1p(strain_eng)
    return stress_true, strain_true


def compute_true_plastic_strain(stress_true, strain_true, E):
    """
    真ひずみ → 真塑性ひずみ
    ε_p = ε_true - σ_true / E
    """
    return strain_true - stress_true / E


def smooth_theta(theta_raw, frac=0.07):
    """
    加工硬化率 θ(ε_p) を中央値→移動平均の二段ローパスで平滑化。
    frac: ウィンドウ幅の全データに対する割合
    """
    n = len(theta_raw)
    win = max(5, int(n * frac))
    if win % 2 == 0:
        win += 1

    ser = pd.Series(theta_raw)
    med = ser.rolling(win, center=True, min_periods=1).median()
    smoothed = med.rolling(win, center=True, min_periods=1).mean().to_numpy()
    return smoothed, win


def find_sigma_crit(stress_eng, strain_eng, smooth_frac=0.07):
    """
    応力–ひずみ線図から、
      ・ヤング率 E
      ・真応力–真ひずみ
      ・真塑性ひずみ ε_p
      ・加工硬化率 θ = dσ_true/dε_p（7%平滑）
      ・θ のピーク位置（ε_p_peak）
      ・θ の半値位置（ε_p_crit）に対応する σ_crit_true
    を求める。
    """
    # 1. E を推定
    E, intercept = fit_youngs_modulus(stress_eng, strain_eng)

    # 2. 真応力・真ひずみ
    stress_true_all, strain_true_all = compute_true_stress_strain(stress_eng, strain_eng)

    # 3. 真塑性ひずみ
    eps_p_all = compute_true_plastic_strain(stress_true_all, strain_true_all, E)

    # 4. 塑性域のみ（ε_p > 0）に制限
    mask_p = eps_p_all > 0
    if not mask_p.any():
        raise RuntimeError("塑性域データが検出できませんでした。")

    first = int(np.argmax(mask_p))
    stress_true = stress_true_all[first:]
    strain_true = strain_true_all[first:]
    eps_p = eps_p_all[first:]

    # 5. 加工硬化率 θ = dσ_true / dε_p
    theta_raw = np.gradient(stress_true, eps_p)
    theta, win = smooth_theta(theta_raw, frac=smooth_frac)

    # 6. θ のピーク
    ip = int(np.nanargmax(theta))
    theta_peak = theta[ip]
    eps_p_peak = eps_p[ip]

    # 7. θ がピーク値の 50% に低下する点（包絡線ベース）
    tail = theta[ip:].copy()
    tail_env = np.minimum.accumulate(tail)
    target = 0.5 * theta_peak

    idx_rel = np.where(tail_env <= target)[0]
    if len(idx_rel) == 0:
        ic = len(theta) - 1
        eps_p_crit = eps_p[ic]
    else:
        j = idx_rel[0]
        ic = ip + j
        if ic > ip:
            # 線形補間で ε_p_crit を求める
            x1, y1 = eps_p[ic - 1], theta[ic - 1]
            x2, y2 = eps_p[ic], theta[ic]
            if y2 != y1:
                eps_p_crit = x1 + (target - y1) * (x2 - x1) / (y2 - y1)
            else:
                eps_p_crit = eps_p[ic]
        else:
            eps_p_crit = eps_p[ic]

    # 8. ε_p_crit に最も近い点の真応力を σ_crit_true とする
    j_crit = int(np.argmin(np.abs(eps_p_all - eps_p_crit)))
    sigma_crit_true = stress_true_all[j_crit]

    return {
        "E": E,
        "eps_p_peak": eps_p_peak,
        "theta_peak": theta_peak,
        "eps_p_crit": eps_p_crit,
        "sigma_crit_true": sigma_crit_true,
        "eps_p_all": eps_p_all,
        "theta_smooth": theta,
        "eps_p_for_theta": eps_p,
    }


def estimate_sfe_with_grain_size(sigma_crit_true, d_um,
                                 b_nm=B_NM,
                                 m_schmid=M_SCHMID,
                                 k_hp=K_HP,
                                 sfe_ref=None,
                                 sigma_eff_ref=None):
    """
    粒径 d を考慮して SFE を推定する。
      γ_SFE(d) = C * m * b * [ σ_crit_true(d) - k_HP / sqrt(d) ]

    ここで C は粗大粒材などの基準点でキャリブレーションする。
    引数:
      - sigma_crit_true : この試料の σ_crit_true [MPa]
      - d_um            : 平均結晶粒径 [μm]
      - b_nm            : バーガースベクトル長さ [nm]
      - m_schmid        : Schmid 因子（無次元）
      - k_hp            : Hall–Petch 係数 [MPa * μm^0.5]
      - sfe_ref         : 基準試料の SFE [mJ/m^2]（coarse 用）
      - sigma_eff_ref   : 基準試料に対する (σ_crit_true - k_HP/√d)

    返り値:
      γ_sfe (mJ/m^2), τ_crit (MPa), σ_eff (MPa), C (無次元)
    """
    # 粒径補正済みの有効応力
    sigma_eff = sigma_crit_true - k_hp / np.sqrt(d_um)

    # 臨界せん断応力
    tau_crit = m_schmid * sigma_crit_true

    # C を決める（基準点が与えられている場合のみ）
    if sfe_ref is not None and sigma_eff_ref is not None:
        C = sfe_ref / (m_schmid * b_nm * sigma_eff_ref)
    else:
        C = None

    gamma_sfe = None
    if C is not None:
        gamma_sfe = C * m_schmid * b_nm * sigma_eff

    return gamma_sfe, tau_crit, sigma_eff, C


# =========================
# メイン処理
# =========================

def main():
    # --- データ読込 ---
    s_coarse, e_coarse = load_stress_strain(COARSE_FILE)

    # --- 7% 平滑で σ_crit_true を推定 ---
    res_coarse = find_sigma_crit(s_coarse, e_coarse, smooth_frac=SMOOTH_FRAC)

    sigma_crit_coarse = res_coarse["sigma_crit_true"]

    # --- 粒径補正付き SFE 推定 ---
    # まず粗大粒材を基準に C を決める
    _, _, sigma_eff_coarse_tmp, _ = estimate_sfe_with_grain_size(
        sigma_crit_true=sigma_crit_coarse,
        d_um=D_COARSE_UM,
        sfe_ref=None,
        sigma_eff_ref=None
    )
    # C を求める
    _, tau_crit_coarse, sigma_eff_coarse, C = estimate_sfe_with_grain_size(
        sigma_crit_true=sigma_crit_coarse,
        d_um=D_COARSE_UM,
        sfe_ref=SFE_REF_COARSE,
        sigma_eff_ref=sigma_eff_coarse_tmp
    )

    # 粗大粒側の γ_sfe（理論上は SFE_REF_COARSE に等しくなるはず）
    gamma_sfe_coarse = C * M_SCHMID * B_NM * sigma_eff_coarse

    # --- 結果の表整理 ---
    rows = []
    rows.append({
        "Material": "Coarse-grained SUS316L",
        "Grain size d (μm)": D_COARSE_UM,
        "sigma_crit_true (MPa)": sigma_crit_coarse,
        "tau_crit (MPa)": tau_crit_coarse,
        "b (nm)": B_NM,
        "m (Schmid)": M_SCHMID,
        "k_HP (MPa*μm^0.5)": K_HP,
        "sigma_eff = sigma_crit - k_HP/sqrt(d) (MPa)": sigma_eff_coarse,
        "C (dimensionless)": C,
        "Estimated SFE (mJ/m^2)": gamma_sfe_coarse,
    })

    df_res = pd.DataFrame(rows)
    df_res_rounded = df_res.round({
        "Grain size d (μm)": 1,
        "sigma_crit_true (MPa)": 1,
        "tau_crit (MPa)": 1,
        "sigma_eff = sigma_crit - k_HP/sqrt(d) (MPa)": 1,
        "C (dimensionless)": 4,
        "Estimated SFE (mJ/m^2)": 2,
    })

    print("=== SFE estimation with grain-size correction (7% smoothing) ===")
    print(df_res_rounded.to_string(index=False))

    # CSV 保存
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, "SFE_estimation_7pct_grain_size_corrected.csv")

    df_res_rounded.to_csv(out_path, index=False)
    print("\n結果を 'SFE_estimation_7pct_grain_size_corrected.csv' として保存しました。")


if __name__ == "__main__":
    main()
