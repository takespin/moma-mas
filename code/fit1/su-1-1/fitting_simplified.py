from pathlib import Path
import re
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import wofz

# ==================== 設定 ====================

INPUT_CSV = "complex_nmr_data.csv"
OUTPUT_DIR = "complex_fit_output"

CENTER_PPM = 178.33
SB_INTERVAL = 10                 # サイドバンド間隔の初期値[ppm]
MAX_SIDEBAND_ORDER = 5
FIT_WINDOW_PPM = 1.0             # 各ピーク中心からのフィット範囲 [ppm]

SIGMA_MIN, SIGMA_MAX = 0.01, 0.20  # Gaussian標準偏差 [ppm]
PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM = -0.5, 0.5
SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM = -0.05, 0.05

SHIFT_ONLY_OPT_XATOL = 1.0e-4
SB_INTERVAL_ONLY_OPT_XATOL = 1.0e-5

# ==================== 複素Gaussian・最小二乗 ====================

def complex_basis(dx, sigma):
    """Gaussian作成"""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    v = wofz((dx + 0j) / (sigma * np.sqrt(2.0))) / (sigma * np.sqrt(2.0 * np.pi))
    return v.real - 1j * v.imag

def build_matrix(ppm, peak_ppm, sigma):
    """0列目が定数ベースライン、1列目以降が各SBの複素行列"""
    xmat = np.empty((len(ppm), len(peak_ppm) + 1), dtype=np.complex128)
    xmat[:, 0] = 1.0
    for k, p0 in enumerate(peak_ppm):
        xmat[:, k + 1] = complex_basis(ppm - p0, sigma)
    return xmat

def solve_complex(ppm, z, peak_ppm, sigma):
    """各ピークの複素強度を決定"""
    xmat = build_matrix(ppm, peak_ppm, sigma)
    coef, *_ = np.linalg.lstsq(xmat, z, rcond=None)
    return coef, xmat @ coef

def calc_sse(ppm, z, peak_ppm, sigma):
    """非線形探索の目的関数となる複素残差平方和。"""
    try:
        _, z_fit = solve_complex(ppm, z, peak_ppm, sigma)
    except np.linalg.LinAlgError:
        return np.inf #失敗した場合は選ばれないようにする
    return float(np.sum(np.abs(z - z_fit)**2))

# ==================== ピーク位置・フィット範囲 ====================

def peak_positions(orders, shift=0.0, delta=0.0):
    """指定されたシフト・SB間隔で各ピーク位置を計算する。"""
    return CENTER_PPM + orders * (SB_INTERVAL + delta) + shift

def select_points(ppm, centers=None, window_ppm=None, *, orders=None, shift_bounds=None, delta_bounds=None):
    """フィッティングに使用する部分だけTrueのデータラベルを返す"""
    use_points = np.zeros_like(ppm, dtype=bool)
    if window_ppm is None:
        window_ppm = FIT_WINDOW_PPM
    if orders is None: #中心ピークからの距離固定
        for p0 in centers:
            use_points |= np.abs(ppm - p0) <= window_ppm
    else:
        for order in orders: #SB間隔から中心ピークからの距離計算
            candidates = [peak_positions(order, s, d) for d in delta_bounds for s in shift_bounds]
            use_points |= (ppm >= min(candidates) - window_ppm) & (ppm <= max(candidates) + window_ppm)
    return use_points

# ==================== 非線形最適化 ====================

def first_fit(ppm, z, orders, bounds):
    """sigma・シフト・SB間隔を同時探索した最適値を返す"""
    sigma_base = abs(SB_INTERVAL) / 100.0
    guesses = [ #局所解を避けるため複数の初期値から始める
        (sigma_base, 0.0, 0.0),
        (sigma_base, -0.25, 0.0), (sigma_base, 0.25, 0.0),
        (sigma_base, 0.0, SB_INTERVAL_DELTA_MIN_PPM),
        (sigma_base, 0.0, SB_INTERVAL_DELTA_MAX_PPM),
        (0.03, 0.0, 0.0), (0.10, 0.0, 0.0), (0.05, 0.0, 0.0),
        (0.12, 0.0, 0.0), (0.04, 0.0, 0.0), (0.18, 0.0, 0.0),
    ]
    # 探索範囲に収めた初期値を、元の順序を保って重複除去する。
    low, high = np.asarray(bounds).T
    unique = {}
    for guess in np.clip(guesses, low, high):
        unique.setdefault(tuple(round(float(v), 8) for v in guess), guess)

    def objective(params):
        """与えられたパラメーターについて実験と計算の残差平方和を返す"""
        sigma, shift, delta = params
        return calc_sse(ppm, z, peak_positions(orders, shift, delta), sigma)

    best = None
    for guess in unique.values():
        result = minimize(objective, x0=guess, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result

    if best is None:
        raise RuntimeError("preliminary optimization failed(T_T): no finite result")
    if not best.success:
        print(f"Warning: preliminary optimization did not fully converge. {best.message}")
    return tuple(float(v) for v in best.x)

def optimize_scalar(objective, bounds, xatol, label):
    """1変数最適化"""
    result = minimize_scalar(objective, bounds=bounds, method="bounded",
                             options={"xatol": xatol})
    if not np.isfinite(result.fun):
        raise RuntimeError(f"{label} optimization failed: no finite result")
    return float(result.x)

def fit_final_pair(ppm, z, finite, orders, base_peak_ppm, shift_fit_points, shape):
    """共通sigmaを固定し、シフト→間隔→複素係数の順に求める。"""
    sigma = shape["sigma"]
    shift_bounds = (PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM)
    delta_bounds = (SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM)
    ppm_opt, z_opt = ppm[shift_fit_points], z[shift_fit_points]

    #共通シフトの最適化
    def shift_objective(shift):
        return calc_sse(ppm_opt, z_opt, base_peak_ppm + shift, sigma)

    shift = optimize_scalar(shift_objective, shift_bounds, SHIFT_ONLY_OPT_XATOL, "shift-only")

    # シフトを固定してSB間隔だけを最適化する。
    interval_fit_points = select_points(ppm, orders=orders, shift_bounds=(shift,), delta_bounds=delta_bounds) & finite
    ppm_interval, z_interval = ppm[interval_fit_points], z[interval_fit_points]

    def interval_objective(delta):
        return calc_sse(ppm_interval, z_interval, peak_positions(orders, shift, delta), sigma)
    
    delta = optimize_scalar(interval_objective, delta_bounds, SB_INTERVAL_ONLY_OPT_XATOL, "interval-only")

    # 最終ピーク位置の周囲で複素係数を決め、全ppm範囲の計算スペクトルを作る。
    peak_ppm = peak_positions(orders, shift, delta)
    final_fit_points = select_points(ppm, peak_ppm, FIT_WINDOW_PPM) & finite

    coef, _ = solve_complex(ppm[final_fit_points], z[final_fit_points], peak_ppm, sigma)
    z_fit = build_matrix(ppm, peak_ppm, sigma) @ coef

    info = {
        **calc_r2(z[final_fit_points], z_fit[final_fit_points]), **shape,
        "peak_shift_ppm": shift,
        "sb_interval_fit": SB_INTERVAL + delta,
        "sb_interval_delta_ppm": delta,
        "center_ppm_fit": CENTER_PPM + shift,
    }
    return coef, z_fit, info

# ==================== フィット精度・出力データ ====================

def calc_r2(z_obs, z_fit):
    """複素全体・実部・虚部のR2を共通の式で求める。"""
    result = {}
    for label, obs, fit in (("complex", z_obs, z_fit),
                            ("real", z_obs.real, z_fit.real),
                            ("imag", z_obs.imag, z_fit.imag)):
        ss_res = np.sum(np.abs(obs - fit)**2)
        ss_tot = np.sum(np.abs(obs - np.mean(obs))**2)
        result[f"R2_{label}"] = np.nan if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return result

def coefficient_rows(spectrum_id, orders, base_peak_ppm, coef, info, shape):
    """各SBの複素係数・強度・位相とピーク位置をCSV用にまとめる。"""
    shift, delta = info["peak_shift_ppm"], info["sb_interval_delta_ppm"]
    fit_base = peak_positions(orders, delta=delta)
    peak_ppm = fit_base + shift
    baseline = coef[0]
    rows = []

    for order, base, fitted_base, peak, c in zip(orders, base_peak_ppm, fit_base, peak_ppm, coef[1:]):
        rows.append({
            "pair": f"pair{spectrum_id}", "suffix": spectrum_id,
            "order": int(order), "basePeakPPM": base,
            "fitBasePeakPPM": fitted_base, "peakPPM": peak,
            "peak_shift_ppm": shift,
            "sb_interval_fit": info["sb_interval_fit"],
            "sb_interval_delta_ppm": delta,
            "baseline_real": baseline.real, "baseline_imag": baseline.imag,
            "C_real": c.real, "C_imag": c.imag,
            "intensity": abs(c), "phase_rad": math.atan2(c.imag, c.real),
            **shape,
        })
    return rows

def add_r2(r2_df):
    """R2の平均・最大・最小を末尾に追加する。"""
    targets = [col for col in r2_df.columns if col.startswith("R2_")]
    rows = []
    for label, method in (("average", "mean"), ("max", "max"), ("min", "min")):
        row = {"pair": label, "suffix": label}
        for col in targets:
            row[col] = getattr(r2_df[col], method)(skipna=True)
        rows.append(row)
    return pd.concat([r2_df, pd.DataFrame(rows, columns=r2_df.columns)], ignore_index=True)


def write_csv(df, path):
    df.to_csv(path, index=False, float_format="%.15g")
    print(f"wrote: {path.name}")

def write_sideband_csv(coeff_df, output_dir):
    """0~N次の複素強度を出力する。"""
    pairs = sorted(coeff_df["pair"].unique(), key=lambda p: int(p[4:]))
    for value_col, label in (("intensity", "intensity"), ("phase_rad", "phase")):
        wide = coeff_df.pivot(index=["order", "basePeakPPM"], columns="pair", values=value_col)
        wide = wide.reindex(columns=pairs).reset_index()
        wide.columns.name = None
        for radius in range(MAX_SIDEBAND_ORDER + 1):
            sub = wide[np.abs(wide["order"]) <= radius]
            write_csv(sub, output_dir / f"SB{radius}_{label}.csv")

# ==================== メイン処理 ====================

def find_spectrum_ids(df):
    """realXXとimagXXがそろっているスペクトル番号を数値順に取得する。"""
    return sorted([m.group(1) for col in df.columns
                   if (m := re.fullmatch(r"real(\d+)", col)) and f"imag{m.group(1)}" in df.columns], key=int)

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_CSV)
    if "ppm" not in df.columns:
        raise ValueError("入力CSVに ppm 列がありません。")
    spectrum_ids = find_spectrum_ids(df)
    if not spectrum_ids:
        raise ValueError("realXX / imagXX のペアが見つかりません。")

    ppm = df["ppm"].to_numpy(dtype=float)
    orders = np.arange(-MAX_SIDEBAND_ORDER, MAX_SIDEBAND_ORDER + 1)
    base_peak_ppm = peak_positions(orders)
    shift_bounds = (PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM)
    delta_bounds = (SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM)
    bounds = [(SIGMA_MIN, SIGMA_MAX), shift_bounds, delta_bounds]
    if any(not np.isfinite([low, high]).all() or low > high for low, high in bounds):
        raise ValueError("探索範囲は有限値かつ下限<=上限にしてください。")
    if SIGMA_MIN <= 0 or SB_INTERVAL + SB_INTERVAL_DELTA_MIN_PPM <= 0:
        raise ValueError("sigmaとSB間隔は探索範囲全体で正にしてください。")

    first_fit_candidate_points = select_points(ppm, orders=orders, shift_bounds=shift_bounds, delta_bounds=delta_bounds)
    shift_candidate_points = select_points(ppm, base_peak_ppm,
                                      FIT_WINDOW_PPM + max(map(abs, shift_bounds)))

    # 1. 各pairの予備フィットと共通sigmaの決定
    first_fit_sigmas = []
    pairs = {}
    finite_ppm = np.isfinite(ppm)
    print(f"found pairs: {spectrum_ids}")
    for spectrum_id in spectrum_ids:
        real = df[f"real{spectrum_id}"].to_numpy(dtype=float)
        imag = df[f"imag{spectrum_id}"].to_numpy(dtype=float)
        z = real + 1j * imag
        finite = finite_ppm & np.isfinite(real) & np.isfinite(imag)
        use_points = first_fit_candidate_points & finite

        sigma, shift, delta = first_fit(ppm[use_points], z[use_points], orders, bounds)
        first_fit_sigmas.append(sigma)
        pairs[spectrum_id] = (real, imag, z, finite)
        print(f"pair{spectrum_id}: preliminary sigma={sigma:.8g}, shift={shift:+.6f}, SB delta={delta:+.6f} ppm")

    common_sigma = float(np.median(first_fit_sigmas)) #中央値をとる
    shape = {"sigma": common_sigma,
             "gaussian_FWHM": 2.0 * np.sqrt(2.0 * np.log(2.0)) * common_sigma}
    print(f"common_sigma = {common_sigma:.10g} (median of {len(pairs)} pairs)")

    # 2. 共通sigma固定で各pairを再フィット
    spectra = {"ppm": ppm}
    coeff_rows, r2_rows = [], []
    for spectrum_id, (real, imag, z, finite) in pairs.items():
        use_points = shift_candidate_points & finite

        coef, z_fit, info = fit_final_pair(ppm, z, finite, orders, base_peak_ppm, use_points, shape)
        spectra.update({
            f"real_obs{spectrum_id}": real, f"imag_obs{spectrum_id}": imag,
            f"real_fit{spectrum_id}": z_fit.real, f"imag_fit{spectrum_id}": z_fit.imag,
        })
        coeff_rows.extend(coefficient_rows(spectrum_id, orders, base_peak_ppm, coef, info, shape))
        r2_rows.append({"pair": f"pair{spectrum_id}", "suffix": spectrum_id, **info})
        print(f"pair{spectrum_id}: final shift={info['peak_shift_ppm']:+.6f}, "
              f"SB interval={info['sb_interval_fit']:.8f}, R2_complex={info['R2_complex']:.6f}")

    # 3. 必要なCSVだけを出力
    coeff_df = pd.DataFrame(coeff_rows)
    write_csv(pd.DataFrame(spectra), output_dir / "complex_fit_spectra.csv")
    write_csv(coeff_df, output_dir / "complex_fit_coefficients.csv")
    write_csv(add_r2(pd.DataFrame(r2_rows)), output_dir / "complex_fit_R2.csv")
    write_sideband_csv(coeff_df, output_dir)
    print(f"finished(Ｔ▽Ｔ): {len(r2_rows)}/{len(pairs)} final fitted pairs, output directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
