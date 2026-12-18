# -*- coding: utf-8 -*-
"""
complex_nmr_fit_gaussian_only.py

Igorから出力したCSVを読み込み、複素NMRスペクトルをフィッティングするコード。

今回の改良点:
    1. まず各pairごとに gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm を同時に予備推定する。
    2. 予備推定された gamma, sigma の中央値を、全pair共通のピーク形状として採用する。
    3. 共通 gamma, sigma を固定したうえで、各pairごとに peak_shift_ppm を再フィットする。
    4. その後、共通 gamma, sigma と peak_shift_ppm を固定したまま、各pairごとにサイドバンド間隔を微調整する。
    5. peak_shift_ppm とサイドバンド間隔の調整幅は、設定欄で指定する。

モデル:
    nominalBasePeakPPM_n = CENTER_PPM + n * SB_INTERVAL

    サイドバンド間隔調整後の位置:
        fitBasePeakPPM_n = CENTER_PPM + n * sb_interval_fit

    実際に使うピーク位置:
        peakPPM_n = fitBasePeakPPM_n + peak_shift_ppm

    複素スペクトル:
        Z(x) = b + Σ C_n Phi(x - peakPPM_n)

    ここで、
        b     : 複素ベースライン
        C_n   : 各サイドバンドの複素係数
        Phi   : 複素 Gaussian 基底

想定する入力CSV:
    ppm, real00, imag00, real01, imag01, real02, imag02, ...

主な出力:
    complex_fit_spectra.csv
        ppm, real_obs00, imag_obs00, real_fit00, imag_fit00, ...

    complex_fit_coefficients.csv
        pair, order, basePeakPPM, peakPPM, peak_shift_ppm,
        C_real, C_imag, A, D, intensity, phase_rad, phase_deg, ...

    complex_fit_R2.csv
        pairごとの R2_complex, R2_real, R2_imag,
        gamma, sigma, peak_shift_ppm
        末尾に全pairのR2平均値・最大値・最小値を追加

    preliminary_shape_shift_parameters_by_pair.csv
        予備フィットで得られた各pairごとの gamma, sigma, peak_shift_ppm, sb_interval_fit

    shape_shift_parameters_by_pair.csv
        共通 gamma, sigma と、最終再フィットで得られた各pairごとの peak_shift_ppm, sb_interval_fit

    analysis_settings.csv
        解析設定

    SB0_intensity.csv, SB0_phase.csv
    SB1_intensity.csv, SB1_phase.csv
    ...

    fit_images/
        fit_overlay_real_pairXX.png
        fit_overlay_imag_pairXX.png

    residual_images/
        residual_real_pairXX.png
        residual_imag_pairXX.png
"""

import os
import re
import math
import numpy as np
import pandas as pd

# =====================================================
# matplotlib の Tk/Tcl 衝突回避
# =====================================================
os.environ.pop("TCL_LIBRARY", None)
os.environ.pop("TK_LIBRARY", None)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.optimize import minimize, minimize_scalar
from scipy.special import wofz


# =====================================================
# 基本設定
# =====================================================

# Igorから出力した入力CSV
INPUT_CSV = r"complex_nmr_data.csv"

# 解析結果の出力フォルダ
OUTPUT_DIR = r"complex_voigt_fit_output"

# フィット重ね描き画像専用サブフォルダ
IMAGE_SUBDIR_NAME = "fit_images"

# 残差スペクトル画像専用サブフォルダ
RESIDUAL_IMAGE_SUBDIR_NAME = "residual_images"

# センターバンド位置とサイドバンド間隔
CENTER_PPM = 178.33
SB_INTERVAL = 10

# 最大サイドバンド次数
# 3なら -3, -2, -1, 0, +1, +2, +3 をフィットに使う
MAX_SIDEBAND_ORDER = 5

# 各サイドバンド中心の周り、±何ppmをフィット対象にするか
FIT_WINDOW_PPM = 1.0

# ピーク位置の微調整範囲
# 最初に指定したピーク位置から、この範囲内でpairごとに共通シフトする
PEAK_SHIFT_MIN_PPM = -0.5
PEAK_SHIFT_MAX_PPM = 0.5

# 線幅探索範囲
# Gaussian-only: Lorentzian HWHM gamma は 0 に固定
GAMMA_MIN = 0.0
GAMMA_MAX = 0.0

# Gaussian 標準偏差 sigma の探索範囲
SIGMA_MIN = 0.01
SIGMA_MAX = 0.20


# 虚部の符号規約
IMAG_SIGN = -1

# gamma, sigma, peak_shift_ppm の最適化をマルチスタートにするか
# True の方が局所解に落ちにくいが、少し遅くなる
USE_MULTISTART_FIT = True

# 共通ピーク形状の代表値の決め方
# 現在は median のみを想定。外れpairに引っ張られにくい。
COMMON_SHAPE_REPRESENTATIVE = "median"

# 共通ピーク形状を決めるときに、予備フィットのR2でpairを除外するか
# Falseなら、予備フィットに成功した全pairの中央値を使う。
USE_COMMON_SHAPE_R2_FILTER = False
COMMON_SHAPE_R2_MIN = 0.0

# 共通形状固定後、各pairの peak_shift_ppm だけを再最適化するときの許容誤差
SHIFT_ONLY_OPT_XATOL = 1.0e-4

# peak_shift_ppm の最適化が終わった後に、各pairごとにサイドバンド間隔を微調整するか
OPTIMIZE_SB_INTERVAL_AFTER_SHIFT = True

# サイドバンド間隔の調整範囲 [ppm]
# 実際に使う間隔は
#     sb_interval_fit = SB_INTERVAL + sb_interval_delta_ppm
# になる。例えば ±0.05 ppm 調整したければ -0.05, +0.05 にする。
SB_INTERVAL_DELTA_MIN_PPM = -0.05
SB_INTERVAL_DELTA_MAX_PPM = 0.05

# サイドバンド間隔だけを1変数最適化するときの許容誤差 [ppm]
SB_INTERVAL_ONLY_OPT_XATOL = 1.0e-5

# 画像の横軸範囲
# Noneなら、フィットに使った -N~+N 次サイドバンドが見える範囲に自動設定
PLOT_PPM_LOW = None
PLOT_PPM_HIGH = None

# NMRスペクトルらしく高ppmを左にする
INVERT_PPM_AXIS = True

# 画像保存設定
PLOT_DPI = 300


# =====================================================
# Gaussian 線形状（Lorentzian 成分なし）
# =====================================================

def complex_voigt_profile(dx, gamma, sigma):
    """
    面積1で規格化された複素 Gaussian 関数を返す。

    Gaussian 吸収型と、それに対応する分散型を返す。

    このコードでは gamma を常に 0 に固定しているため、
    Faddeeva 関数による Voigt 表式は純粋な Gaussian 極限になる。

    Faddeeva 関数 w(z) を使って

        z = x / (sigma sqrt(2))

        G_complex(x) = w(z) / (sigma sqrt(2 pi))

    と表せる。

    戻り値の
        real part : 吸収型 Gaussian
        imag part : それに対応する分散型

    gamma:
        互換性のため引数として残しているが、Gaussian-only モードでは常に 0。

    sigma:
        Gaussian の標準偏差
        Gaussian FWHM = 2 * sqrt(2 ln 2) * sigma

    scipy.special.wofz は
        w(z) = exp(-z^2) erfc(-i z)
    を計算する。
    """
    if sigma <= 0.0:
        raise ValueError("sigma must be positive for the Voigt profile")

    z = (dx + 1j * gamma) / (sigma * np.sqrt(2.0))
    return wofz(z) / (sigma * np.sqrt(2.0 * np.pi))


def voigt_abs(dx, gamma, sigma):
    """Gaussian-only モードの吸収型成分。"""
    return complex_voigt_profile(dx, gamma, sigma).real


def voigt_disp(dx, gamma, sigma):
    """Gaussian-only モードの分散型成分。"""
    return complex_voigt_profile(dx, gamma, sigma).imag


def complex_basis(dx, gamma, sigma):
    """
    複素 Gaussian ピーク基底を作る。

    Phi = V_abs + i * s * V_disp

    s は IMAG_SIGN。

    複素係数 C を

        C = A - i*s*D

    と置くと、

        Re[C Phi] = A V_abs + D V_disp
        Im[C Phi] = s * (A V_disp - D V_abs)

    になる。

    これにより、実部・虚部をまとめて複素スペクトルとして扱える。
    """
    v = complex_voigt_profile(dx, gamma, sigma)
    return v.real + 1j * IMAG_SIGN * v.imag


# =====================================================
# CSV列名・サイドバンド位置・フィット範囲
# =====================================================

def find_suffixes(df):
    """
    CSVの列名から realXX / imagXX のペアを探す。

    例:
        real00 と imag00 が両方あれば suffix "00" を採用する。
    """
    suffixes = []

    for col in df.columns:
        m = re.fullmatch(r"real(\d+)", col)
        if m:
            suffix = m.group(1)
            if f"imag{suffix}" in df.columns:
                suffixes.append(suffix)

    suffixes = sorted(suffixes, key=lambda s: int(s))
    return suffixes


def make_orders_and_base_peaks():
    """
    サイドバンド次数と、初期ピーク位置を作る。

    basePeakPPM_n = CENTER_PPM + order_n * SB_INTERVAL

    ここでの basePeakPPM は、サイドバンド間隔調整前の
    nominal なピーク位置として扱う。
    """
    orders = np.arange(-MAX_SIDEBAND_ORDER, MAX_SIDEBAND_ORDER + 1)
    base_peak_ppm = CENTER_PPM + orders * SB_INTERVAL

    return orders, base_peak_ppm


def make_base_peaks_from_interval(orders, sb_interval):
    """
    指定したサイドバンド間隔から、各次数のbase peak位置を作る。

    sb_interval は pair ごとに微調整された値を許す。
    """
    return CENTER_PPM + orders * sb_interval


def peak_window_mask(ppm, peak_ppm, window_ppm):
    """
    指定したピーク中心の周り ± window_ppm の点を選ぶ。
    """
    mask = np.zeros_like(ppm, dtype=bool)

    for p0 in peak_ppm:
        mask |= np.abs(ppm - p0) <= window_ppm

    return mask


def make_optimization_mask(ppm, base_peak_ppm):
    """
    peak_shift_ppm だけを動かす最適化用の固定マスクを作る。

    共通shape固定後の shift-only 最適化で使う。
    最適化に使う点は初期ピーク位置の ±(FIT_WINDOW_PPM + shift_margin) に広げておく。
    """
    shift_margin = max(abs(PEAK_SHIFT_MIN_PPM), abs(PEAK_SHIFT_MAX_PPM))
    opt_window = FIT_WINDOW_PPM + shift_margin

    return peak_window_mask(ppm, base_peak_ppm, opt_window)


def make_preliminary_optimization_mask(ppm, orders):
    """
    Step 1 の5変数予備フィット用の固定マスクを作る。

    予備フィットでは、peak_shift_ppm だけでなく sb_interval_delta_ppm も動くため、
    各次数について

        CENTER_PPM + order * (SB_INTERVAL + delta) + shift

    が取りうる範囲全体を含むように、固定マスクを先に作っておく。
    こうしておくと、最適化中に使用点集合が不連続に変わらない。
    """
    mask = np.zeros_like(ppm, dtype=bool)

    for order in orders:
        p_candidates = [
            CENTER_PPM + order * (SB_INTERVAL + delta) + shift
            for delta in (SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM)
            for shift in (PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM)
        ]
        p_low = min(p_candidates) - FIT_WINDOW_PPM
        p_high = max(p_candidates) + FIT_WINDOW_PPM
        mask |= (ppm >= p_low) & (ppm <= p_high)

    return mask


# =====================================================
# 複素線形最小二乗
# =====================================================

def build_design_matrix(ppm, peak_ppm, gamma, sigma):
    """
    複素線形最小二乗用の設計行列を作る。

    モデル:
        Z(x) = b + Σ C_n Phi_n(x)

    b:
        複素ベースライン。ここでは定数項のみ。

    C_n:
        n次サイドバンドの複素係数。

    Phi_n:
        n次サイドバンド位置に置いた複素 Voigt 基底。
    """
    n_points = len(ppm)
    n_peaks = len(peak_ppm)

    xmat = np.empty((n_points, 1 + n_peaks), dtype=np.complex128)

    # 0列目は複素ベースライン
    xmat[:, 0] = 1.0 + 0j

    # 1列目以降が各サイドバンド基底
    for k, p0 in enumerate(peak_ppm):
        dx = ppm - p0
        xmat[:, 1 + k] = complex_basis(dx, gamma, sigma)

    return xmat


def solve_complex_lstsq(ppm, z, peak_ppm, gamma, sigma):
    """
    gamma, sigma, peak_ppm を固定した状態で、
    複素ベースライン b とサイドバンド係数 C_n を線形最小二乗で求める。
    """
    xmat = build_design_matrix(ppm, peak_ppm, gamma, sigma)

    coef, *_ = np.linalg.lstsq(xmat, z, rcond=None)
    z_fit = xmat @ coef

    return coef, z_fit


# =====================================================
# 各pairごとの線形状 + ピーク位置シフト + サイドバンド間隔決定
# =====================================================

def complex_sse_for_shape_shift_and_interval(params, ppm, z, orders):
    """
    gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm 最適化用の目的関数。

    非線形パラメータ:
        gamma
        sigma
        peak_shift_ppm
        sb_interval_delta_ppm

    線形パラメータ:
        複素ベースライン b
        各サイドバンドの複素係数 C_n

    与えられた非線形パラメータに対して、
    b と C_n は線形最小二乗で求める。
    """
    gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm = params

    if not (GAMMA_MIN <= gamma <= GAMMA_MAX):
        return np.inf

    if not (SIGMA_MIN <= sigma <= SIGMA_MAX):
        return np.inf

    if not (PEAK_SHIFT_MIN_PPM <= peak_shift_ppm <= PEAK_SHIFT_MAX_PPM):
        return np.inf

    if not (SB_INTERVAL_DELTA_MIN_PPM <= sb_interval_delta_ppm <= SB_INTERVAL_DELTA_MAX_PPM):
        return np.inf

    sb_interval_fit = SB_INTERVAL + sb_interval_delta_ppm
    if sb_interval_fit <= 0.0:
        return np.inf

    fit_base_peak_ppm = make_base_peaks_from_interval(orders, sb_interval_fit)
    peak_ppm = fit_base_peak_ppm + peak_shift_ppm

    try:
        _, z_fit = solve_complex_lstsq(
            ppm=ppm,
            z=z,
            peak_ppm=peak_ppm,
            gamma=gamma,
            sigma=sigma,
        )
    except np.linalg.LinAlgError:
        return np.inf

    residual = z - z_fit

    return float(np.sum(np.abs(residual)**2))


def make_initial_guesses_for_shape_shift_and_interval():
    """
    gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm 最適化の初期値を作る。

    Step 1 の予備フィット用。
    Gaussian-only モードでは Lorentzian 幅 gamma を 0 に固定する。
    実際に探索される線形状パラメータは sigma のみ。
    """
    gamma_base = abs(SB_INTERVAL) / 70.0
    sigma_base = abs(SB_INTERVAL) / 100.0

    guesses = [
        (gamma_base, sigma_base, 0.0, 0.0),
    ]

    if USE_MULTISTART_FIT:
        guesses.extend([
            (gamma_base, sigma_base, -0.25, 0.0),
            (gamma_base, sigma_base,  0.25, 0.0),
            (gamma_base, sigma_base,  0.0, SB_INTERVAL_DELTA_MIN_PPM),
            (gamma_base, sigma_base,  0.0, SB_INTERVAL_DELTA_MAX_PPM),
            (0.03, 0.03, 0.0, 0.0),
            (0.05, 0.10, 0.0, 0.0),
            (0.10, 0.05, 0.0, 0.0),
            (0.12, 0.12, 0.0, 0.0),
            (0.18, 0.04, 0.0, 0.0),
            (0.04, 0.18, 0.0, 0.0),
        ])

    clipped = []

    for gamma, sigma, shift, interval_delta in guesses:
        gamma = float(np.clip(gamma, GAMMA_MIN, GAMMA_MAX))
        sigma = float(np.clip(sigma, SIGMA_MIN, SIGMA_MAX))
        shift = float(np.clip(shift, PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM))
        interval_delta = float(np.clip(
            interval_delta,
            SB_INTERVAL_DELTA_MIN_PPM,
            SB_INTERVAL_DELTA_MAX_PPM,
        ))

        clipped.append((gamma, sigma, shift, interval_delta))

    unique = []
    seen = set()

    for g in clipped:
        key = tuple(round(v, 8) for v in g)
        if key not in seen:
            seen.add(key)
            unique.append(g)

    return unique


def fit_shape_shift_and_interval_for_pair(ppm, z, orders):
    """
    1つのpairについて、
        gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm
    を同時に最適化する。
    """
    bounds = [
        (GAMMA_MIN, GAMMA_MAX),
        (SIGMA_MIN, SIGMA_MAX),
        (PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM),
        (SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM),
    ]

    best_result = None
    best_fun = np.inf

    for guess in make_initial_guesses_for_shape_shift_and_interval():
        x0 = np.array(guess, dtype=float)

        result = minimize(
            complex_sse_for_shape_shift_and_interval,
            x0=x0,
            args=(ppm, z, orders),
            method="L-BFGS-B",
            bounds=bounds,
        )

        if np.isfinite(result.fun) and result.fun < best_fun:
            best_fun = float(result.fun)
            best_result = result

    if best_result is None:
        raise RuntimeError("shape/shift/interval optimization failed: no finite result")

    if not best_result.success:
        print("Warning: shape/shift/interval optimization did not fully converge.")
        print(best_result.message)

    gamma, sigma, peak_shift_ppm, sb_interval_delta_ppm = best_result.x
    sb_interval_fit = SB_INTERVAL + sb_interval_delta_ppm

    return {
        "gamma": float(gamma),
        "sigma": float(sigma),
        "peak_shift_ppm": float(peak_shift_ppm),
        "sb_interval_delta_ppm": float(sb_interval_delta_ppm),
        "sb_interval_fit": float(sb_interval_fit),
        "shape_shift_interval_sse": float(best_result.fun),
        "shape_shift_interval_success": bool(best_result.success),
        "shape_shift_interval_message": str(best_result.message),
    }




def shift_sse_fixed_shape(shift, ppm, z, base_peak_ppm, gamma, sigma):
    """
    共通 gamma, sigma を固定した状態で、
    1つのpairの peak_shift_ppm だけを最適化するための目的関数。

    shift が決まれば peak_ppm も決まり、複素ベースラインと
    各サイドバンド係数は線形最小二乗で解く。
    """
    if not (PEAK_SHIFT_MIN_PPM <= shift <= PEAK_SHIFT_MAX_PPM):
        return np.inf

    peak_ppm = base_peak_ppm + shift

    try:
        _, z_fit = solve_complex_lstsq(
            ppm=ppm,
            z=z,
            peak_ppm=peak_ppm,
            gamma=gamma,
            sigma=sigma,
        )
    except np.linalg.LinAlgError:
        return np.inf

    residual = z - z_fit
    return float(np.sum(np.abs(residual)**2))


def fit_shift_for_pair_fixed_shape(ppm, z, base_peak_ppm, gamma, sigma):
    """
    共通 gamma, sigma を固定した状態で、
    1つのpairの peak_shift_ppm だけを1変数最適化する。

    4変数最適化ではなく1変数最適化なので、
    共通形状決定後の再フィットは比較的軽い。
    """
    result = minimize_scalar(
        shift_sse_fixed_shape,
        bounds=(PEAK_SHIFT_MIN_PPM, PEAK_SHIFT_MAX_PPM),
        method="bounded",
        args=(ppm, z, base_peak_ppm, gamma, sigma),
        options={"xatol": SHIFT_ONLY_OPT_XATOL},
    )

    if not np.isfinite(result.fun):
        raise RuntimeError("shift-only optimization failed: no finite result")

    if not result.success:
        print("Warning: shift-only optimization did not fully converge.")
        print(result.message)

    return {
        "peak_shift_ppm": float(result.x),
        "shift_only_sse": float(result.fun),
        "shift_only_success": bool(result.success),
        "shift_only_message": str(result.message),
    }


def make_interval_adjustment_mask(ppm, orders, peak_shift_ppm):
    """
    サイドバンド間隔を微調整するときの固定マスクを作る。

    peak_shift_ppm はすでに決まっているものとして固定し、
    sb_interval_delta_ppm が指定範囲内で動いたときに各ピークが取りうる範囲を
    すべて含むようにする。
    """
    mask = np.zeros_like(ppm, dtype=bool)

    delta_candidates = [SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM]

    for order in orders:
        p_candidates = [
            CENTER_PPM + order * (SB_INTERVAL + delta) + peak_shift_ppm
            for delta in delta_candidates
        ]
        p_low = min(p_candidates) - FIT_WINDOW_PPM
        p_high = max(p_candidates) + FIT_WINDOW_PPM

        mask |= (ppm >= p_low) & (ppm <= p_high)

    return mask


def interval_delta_sse_fixed_shape_and_shift(
    interval_delta_ppm,
    ppm,
    z,
    orders,
    peak_shift_ppm,
    gamma,
    sigma,
):
    """
    共通 gamma, sigma と pairごとの peak_shift_ppm を固定した状態で、
    サイドバンド間隔の微調整量だけを最適化するための目的関数。

    sb_interval_fit = SB_INTERVAL + interval_delta_ppm
    peakPPM_n = CENTER_PPM + n * sb_interval_fit + peak_shift_ppm
    """
    if not (SB_INTERVAL_DELTA_MIN_PPM <= interval_delta_ppm <= SB_INTERVAL_DELTA_MAX_PPM):
        return np.inf

    sb_interval_fit = SB_INTERVAL + interval_delta_ppm

    if sb_interval_fit <= 0.0:
        return np.inf

    fit_base_peak_ppm = make_base_peaks_from_interval(orders, sb_interval_fit)
    peak_ppm = fit_base_peak_ppm + peak_shift_ppm

    try:
        _, z_fit = solve_complex_lstsq(
            ppm=ppm,
            z=z,
            peak_ppm=peak_ppm,
            gamma=gamma,
            sigma=sigma,
        )
    except np.linalg.LinAlgError:
        return np.inf

    residual = z - z_fit
    return float(np.sum(np.abs(residual)**2))


def fit_interval_delta_for_pair_fixed_shape_and_shift(
    ppm,
    z,
    orders,
    peak_shift_ppm,
    gamma,
    sigma,
):
    """
    共通 shape と peak_shift_ppm が決まった後に、
    1つのpairのサイドバンド間隔だけを1変数最適化する。

    これにより、重い gamma/sigma の探索にはサイドバンド間隔を入れず、
    最後の微調整だけで計算量を抑える。
    """
    if not OPTIMIZE_SB_INTERVAL_AFTER_SHIFT:
        return {
            "sb_interval_delta_ppm": 0.0,
            "sb_interval_fit": float(SB_INTERVAL),
            "interval_only_sse": np.nan,
            "interval_only_success": True,
            "interval_only_message": "skipped",
        }

    if SB_INTERVAL_DELTA_MIN_PPM == SB_INTERVAL_DELTA_MAX_PPM:
        delta = float(SB_INTERVAL_DELTA_MIN_PPM)
        sse = interval_delta_sse_fixed_shape_and_shift(
            delta, ppm, z, orders, peak_shift_ppm, gamma, sigma
        )
        return {
            "sb_interval_delta_ppm": delta,
            "sb_interval_fit": float(SB_INTERVAL + delta),
            "interval_only_sse": float(sse),
            "interval_only_success": True,
            "interval_only_message": "fixed interval delta",
        }

    result = minimize_scalar(
        interval_delta_sse_fixed_shape_and_shift,
        bounds=(SB_INTERVAL_DELTA_MIN_PPM, SB_INTERVAL_DELTA_MAX_PPM),
        method="bounded",
        args=(ppm, z, orders, peak_shift_ppm, gamma, sigma),
        options={"xatol": SB_INTERVAL_ONLY_OPT_XATOL},
    )

    if not np.isfinite(result.fun):
        raise RuntimeError("sideband-interval optimization failed: no finite result")

    if not result.success:
        print("Warning: sideband-interval optimization did not fully converge.")
        print(result.message)

    delta = float(result.x)

    return {
        "sb_interval_delta_ppm": delta,
        "sb_interval_fit": float(SB_INTERVAL + delta),
        "interval_only_sse": float(result.fun),
        "interval_only_success": bool(result.success),
        "interval_only_message": str(result.message),
    }


def choose_common_shape_from_preliminary(prelim_df):
    """
    各pairの予備フィット結果から、共通 gamma, sigma を決める。

    基本は全pairの中央値。
    USE_COMMON_SHAPE_R2_FILTER=True の場合のみ、R2_complex が閾値以上のpairだけを使う。
    閾値で全pairが落ちた場合は、安全のため全pairに戻す。
    """
    if prelim_df.empty:
        raise ValueError("prelim_df is empty; cannot determine common shape.")

    if COMMON_SHAPE_REPRESENTATIVE != "median":
        raise ValueError(f"Unknown COMMON_SHAPE_REPRESENTATIVE: {COMMON_SHAPE_REPRESENTATIVE}")

    source_df = prelim_df.copy()

    if USE_COMMON_SHAPE_R2_FILTER:
        filtered = source_df[pd.to_numeric(source_df["prelim_R2_complex"], errors="coerce") >= COMMON_SHAPE_R2_MIN].copy()
        if filtered.empty:
            print(
                "Warning: R2 filter removed all preliminary pairs. "
                "Fallback to all preliminary successful pairs."
            )
        else:
            source_df = filtered

    common_gamma = float(np.nanmedian(pd.to_numeric(source_df["prelim_gamma"], errors="coerce")))
    common_sigma = float(np.nanmedian(pd.to_numeric(source_df["prelim_sigma"], errors="coerce")))

    if not np.isfinite(common_gamma):
        raise ValueError("common_gamma is not finite")
    if not np.isfinite(common_sigma):
        raise ValueError("common_sigma is not finite")

    return {
        "common_gamma": common_gamma,
        "common_sigma": common_sigma,
        "common_shape_source_pairs": int(len(source_df)),
        "common_shape_total_preliminary_pairs": int(len(prelim_df)),
        "common_shape_source_pair_names": ";".join(source_df["pair"].astype(str).tolist()),
    }

# =====================================================
# フィット精度
# =====================================================

def calc_r2(z_obs, z_fit):
    """
    complex, real, imag の R2 を計算する。

    R2_complex:
        複素残差 |Zobs - Zfit|^2 から計算。

    R2_real:
        実部のみで計算。

    R2_imag:
        虚部のみで計算。
    """
    res = z_obs - z_fit

    ss_res_complex = np.sum(np.abs(res)**2)
    ss_tot_complex = np.sum(np.abs(z_obs - np.mean(z_obs))**2)

    ss_res_real = np.sum((z_obs.real - z_fit.real)**2)
    ss_tot_real = np.sum((z_obs.real - np.mean(z_obs.real))**2)

    ss_res_imag = np.sum((z_obs.imag - z_fit.imag)**2)
    ss_tot_imag = np.sum((z_obs.imag - np.mean(z_obs.imag))**2)

    r2_complex = np.nan if ss_tot_complex <= 0 else 1.0 - ss_res_complex / ss_tot_complex
    r2_real = np.nan if ss_tot_real <= 0 else 1.0 - ss_res_real / ss_tot_real
    r2_imag = np.nan if ss_tot_imag <= 0 else 1.0 - ss_res_imag / ss_tot_imag

    return r2_complex, r2_real, r2_imag


def add_r2_summary_rows(r2_df):
    """
    pairごとのR2テーブルの末尾に、
    全pairの平均値・最大値・最小値を追加する。

    追加するのはR2関連の列だけにして、
    gamma, sigmaなどのpair固有パラメータは空欄にする。
    """
    if r2_df.empty:
        return r2_df

    summary_targets = [
        "R2_complex",
        "fitPercent_complex",
        "R2_real",
        "fitPercent_real",
        "R2_imag",
        "fitPercent_imag",
    ]

    summary_specs = [
        ("average", "mean"),
        ("max", "max"),
        ("min", "min"),
    ]

    summary_rows = []

    for label, method in summary_specs:
        row = {col: np.nan for col in r2_df.columns}
        row["pair"] = label
        row["suffix"] = label

        for col in summary_targets:
            if col in r2_df.columns:
                values = pd.to_numeric(r2_df[col], errors="coerce")
                if method == "mean":
                    row[col] = values.mean(skipna=True)
                elif method == "max":
                    row[col] = values.max(skipna=True)
                elif method == "min":
                    row[col] = values.min(skipna=True)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows, columns=r2_df.columns)
    return pd.concat([r2_df, summary_df], ignore_index=True)


# =====================================================
# サイドバンド範囲別 CSV 出力
# =====================================================

def pair_sort_key(pair_name):
    """
    pair00, pair01, ... を数値順に並べるためのキー。
    """
    m = re.fullmatch(r"pair(\d+)", pair_name)

    if m:
        return int(m.group(1))

    return 10**9


def pivot_sideband_value(sub, value_col, pairs):
    """
    サイドバンド次数を行、pairを列にしたwide形式へ変換する。

    peakPPMはpairごとに少し違うので、
    indexには共通の basePeakPPM を使う。
    """
    wide = sub.pivot(
        index=["order", "basePeakPPM"],
        columns="pair",
        values=value_col,
    ).reset_index()

    wide.columns.name = None

    for p in pairs:
        if p not in wide.columns:
            wide[p] = np.nan

    col_order = ["order", "basePeakPPM"] + pairs
    wide = wide[col_order]

    return wide


def write_sideband_subset_csv(coeff_df, output_dir):
    """
    0次のみ、-1~+1次、-2~+2次 ... -N~+N次について、
    強度・位相をCSV出力する。

    例:
        SB0_intensity.csv
        SB0_phase.csv

        SB1_intensity.csv
        SB1_phase.csv

    ※ SB*_peakPPM.csv は不要なので出力しない。
    """
    if coeff_df.empty:
        print("coeff_df が空なので SB intensity/phase CSV は出力しません。")
        return

    pairs = sorted(coeff_df["pair"].unique(), key=pair_sort_key)

    for radius in range(MAX_SIDEBAND_ORDER + 1):

        sub = coeff_df[np.abs(coeff_df["order"]) <= radius].copy()
        sub = sub.sort_values(["order", "basePeakPPM", "pair"])

        intensity_wide = pivot_sideband_value(sub, "intensity", pairs)
        phase_wide = pivot_sideband_value(sub, "phase_rad", pairs)

        intensity_file = os.path.join(output_dir, f"SB{radius}_intensity.csv")
        phase_file = os.path.join(output_dir, f"SB{radius}_phase.csv")

        intensity_wide.to_csv(intensity_file, index=False, float_format="%.15g")
        phase_wide.to_csv(phase_file, index=False, float_format="%.15g")

        print(f"wrote: SB{radius}_intensity.csv, SB{radius}_phase.csv")


# =====================================================
# 画像出力
# =====================================================

def get_plot_range(peak_ppm):
    """
    画像に表示するppm範囲を決める。

    手動指定があればそれを使い、
    Noneならフィットに使った全サイドバンド範囲が見えるように自動設定する。
    """
    if PLOT_PPM_LOW is None:
        x_low = np.min(peak_ppm) - FIT_WINDOW_PPM
    else:
        x_low = PLOT_PPM_LOW

    if PLOT_PPM_HIGH is None:
        x_high = np.max(peak_ppm) + FIT_WINDOW_PPM
    else:
        x_high = PLOT_PPM_HIGH

    return x_low, x_high


def draw_peak_guides(peak_ppm, x_low, x_high):
    """
    サイドバンド中心位置に薄い縦線を引く。
    """
    for p0 in peak_ppm:
        if min(x_low, x_high) <= p0 <= max(x_low, x_high):
            plt.axvline(p0, linewidth=0.7, alpha=0.25)


def save_single_overlay_image(
    ppm,
    obs,
    fit,
    plot_mask,
    peak_ppm,
    x_low,
    x_high,
    suffix,
    part_name,
    ylabel,
    output_path,
    peak_shift_ppm,
):
    """
    1枚の重ね描き画像を保存する。

    part_name:
        "real" または "imag"

    obs:
        実験データ

    fit:
        フィッティングスペクトル
    """
    plt.figure(figsize=(10, 5))

    plt.plot(
        ppm[plot_mask],
        obs[plot_mask],
        marker="o",
        linestyle="none",
        markersize=2,
        label=f"{part_name} obs {suffix}",
    )

    plt.plot(
        ppm[plot_mask],
        fit[plot_mask],
        linestyle="-",
        linewidth=1.5,
        label=f"{part_name} fit {suffix}",
    )

    draw_peak_guides(peak_ppm, x_low, x_high)

    plt.xlabel("ppm")
    plt.ylabel(ylabel)
    plt.title(
        f"{part_name.capitalize()} spectrum fit overlay: "
        f"pair{suffix}, shift={peak_shift_ppm:+.4f} ppm"
    )
    plt.legend()
    plt.tight_layout()

    if INVERT_PPM_AXIS:
        plt.gca().invert_xaxis()

    plt.savefig(output_path, dpi=PLOT_DPI)
    plt.close()


def make_overlay_plots_for_pair(
    spectra_out,
    suffix,
    peak_ppm,
    peak_shift_ppm,
    image_output_dir,
):
    """
    指定した pairXX について、実部画像と虚部画像を別々に保存する。

    出力:
        fit_overlay_real_pairXX.png
        fit_overlay_imag_pairXX.png
    """
    required_cols = [
        "ppm",
        f"real_obs{suffix}",
        f"imag_obs{suffix}",
        f"real_fit{suffix}",
        f"imag_fit{suffix}",
    ]

    for col in required_cols:
        if col not in spectra_out.columns:
            print(f"pair{suffix}: 画像作成をスキップしました。{col} がありません。")
            return

    ppm = spectra_out["ppm"].to_numpy(dtype=float)

    real_obs = spectra_out[f"real_obs{suffix}"].to_numpy(dtype=float)
    imag_obs = spectra_out[f"imag_obs{suffix}"].to_numpy(dtype=float)
    real_fit = spectra_out[f"real_fit{suffix}"].to_numpy(dtype=float)
    imag_fit = spectra_out[f"imag_fit{suffix}"].to_numpy(dtype=float)

    x_low, x_high = get_plot_range(peak_ppm)

    plot_mask = np.isfinite(ppm)
    plot_mask &= ppm >= min(x_low, x_high)
    plot_mask &= ppm <= max(x_low, x_high)

    if np.count_nonzero(plot_mask) == 0:
        print(f"pair{suffix}: 画像作成をスキップしました。指定ppm範囲に点がありません。")
        return

    real_file_name = f"fit_overlay_real_pair{suffix}.png"
    imag_file_name = f"fit_overlay_imag_pair{suffix}.png"

    real_out_path = os.path.join(image_output_dir, real_file_name)
    imag_out_path = os.path.join(image_output_dir, imag_file_name)

    save_single_overlay_image(
        ppm=ppm,
        obs=real_obs,
        fit=real_fit,
        plot_mask=plot_mask,
        peak_ppm=peak_ppm,
        x_low=x_low,
        x_high=x_high,
        suffix=suffix,
        part_name="real",
        ylabel="real intensity",
        output_path=real_out_path,
        peak_shift_ppm=peak_shift_ppm,
    )

    save_single_overlay_image(
        ppm=ppm,
        obs=imag_obs,
        fit=imag_fit,
        plot_mask=plot_mask,
        peak_ppm=peak_ppm,
        x_low=x_low,
        x_high=x_high,
        suffix=suffix,
        part_name="imag",
        ylabel="imag intensity",
        output_path=imag_out_path,
        peak_shift_ppm=peak_shift_ppm,
    )

    print(f"wrote: {real_file_name}")
    print(f"wrote: {imag_file_name}")


def save_single_residual_image(
    ppm,
    residual,
    plot_mask,
    peak_ppm,
    x_low,
    x_high,
    suffix,
    part_name,
    ylabel,
    output_path,
    peak_shift_ppm,
):
    """
    1枚の残差スペクトル画像を保存する。

    residual:
        実測値 - フィット値
    """
    plt.figure(figsize=(10, 5))

    plt.plot(
        ppm[plot_mask],
        residual[plot_mask],
        marker="o",
        linestyle="none",
        markersize=2,
        label=f"{part_name} residual {suffix}",
    )

    plt.axhline(0.0, linewidth=0.8, alpha=0.5)
    draw_peak_guides(peak_ppm, x_low, x_high)

    plt.xlabel("ppm")
    plt.ylabel(ylabel)
    plt.title(
        f"{part_name.capitalize()} residual spectrum: "
        f"pair{suffix}, shift={peak_shift_ppm:+.4f} ppm"
    )
    plt.legend()
    plt.tight_layout()

    if INVERT_PPM_AXIS:
        plt.gca().invert_xaxis()

    plt.savefig(output_path, dpi=PLOT_DPI)
    plt.close()


def make_residual_plots_for_pair(
    spectra_out,
    suffix,
    peak_ppm,
    peak_shift_ppm,
    residual_output_dir,
):
    """
    指定した pairXX について、実部残差画像と虚部残差画像を別々に保存する。

    出力:
        residual_real_pairXX.png
        residual_imag_pairXX.png
    """
    required_cols = [
        "ppm",
        f"real_res{suffix}",
        f"imag_res{suffix}",
    ]

    for col in required_cols:
        if col not in spectra_out.columns:
            print(f"pair{suffix}: 残差画像作成をスキップしました。{col} がありません。")
            return

    ppm = spectra_out["ppm"].to_numpy(dtype=float)

    real_res = spectra_out[f"real_res{suffix}"].to_numpy(dtype=float)
    imag_res = spectra_out[f"imag_res{suffix}"].to_numpy(dtype=float)

    x_low, x_high = get_plot_range(peak_ppm)

    plot_mask = np.isfinite(ppm)
    plot_mask &= ppm >= min(x_low, x_high)
    plot_mask &= ppm <= max(x_low, x_high)

    if np.count_nonzero(plot_mask) == 0:
        print(f"pair{suffix}: 残差画像作成をスキップしました。指定ppm範囲に点がありません。")
        return

    real_file_name = f"residual_real_pair{suffix}.png"
    imag_file_name = f"residual_imag_pair{suffix}.png"

    real_out_path = os.path.join(residual_output_dir, real_file_name)
    imag_out_path = os.path.join(residual_output_dir, imag_file_name)

    save_single_residual_image(
        ppm=ppm,
        residual=real_res,
        plot_mask=plot_mask,
        peak_ppm=peak_ppm,
        x_low=x_low,
        x_high=x_high,
        suffix=suffix,
        part_name="real",
        ylabel="real residual",
        output_path=real_out_path,
        peak_shift_ppm=peak_shift_ppm,
    )

    save_single_residual_image(
        ppm=ppm,
        residual=imag_res,
        plot_mask=plot_mask,
        peak_ppm=peak_ppm,
        x_low=x_low,
        x_high=x_high,
        suffix=suffix,
        part_name="imag",
        ylabel="imag residual",
        output_path=imag_out_path,
        peak_shift_ppm=peak_shift_ppm,
    )

    print(f"wrote: {real_file_name}")
    print(f"wrote: {imag_file_name}")


# =====================================================
# メイン処理
# =====================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_output_dir = os.path.join(OUTPUT_DIR, IMAGE_SUBDIR_NAME)
    os.makedirs(image_output_dir, exist_ok=True)

    residual_output_dir = os.path.join(OUTPUT_DIR, RESIDUAL_IMAGE_SUBDIR_NAME)
    os.makedirs(residual_output_dir, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    if "ppm" not in df.columns:
        raise ValueError("入力CSVに ppm 列がありません。")

    suffixes = find_suffixes(df)

    if len(suffixes) == 0:
        raise ValueError("realXX / imagXX のペアが見つかりません。")

    ppm_all = df["ppm"].to_numpy(dtype=float)

    orders, base_peak_ppm = make_orders_and_base_peaks()

    # Step 1 では peak_shift_ppm と sb_interval_delta_ppm の両方が動くため、
    # 予備フィット用の固定マスクを少し広めに作る。
    preliminary_optimization_mask_base = make_preliminary_optimization_mask(ppm_all, orders)

    # Step 2 以降の shift-only 最適化用マスク。
    optimization_mask_base = make_optimization_mask(ppm_all, base_peak_ppm)

    print(f"found pairs: {suffixes}")
    print(f"IMAG_SIGN = {IMAG_SIGN}")
    print("Step 1: estimate gamma, sigma, peak shift, and sideband interval independently for each pair.")
    print("Step 2: use the median of preliminary gamma, sigma as the common peak shape.")
    print("Step 3: refit each pair with common gamma, sigma and pair-specific peak shift.")
    print("Step 4: after shift optimization, refine sideband interval independently for each pair.")
    print(f"peak shift range: {PEAK_SHIFT_MIN_PPM} to {PEAK_SHIFT_MAX_PPM} ppm")
    print(f"sideband interval delta range: {SB_INTERVAL_DELTA_MIN_PPM} to {SB_INTERVAL_DELTA_MAX_PPM} ppm")

    # =====================================================
    # Step 1: 各pairごとの予備フィット
    # =====================================================

    preliminary_rows = []
    preliminary_successful_suffixes = []

    for suffix in suffixes:

        print("=" * 60)
        print(f"preliminary fit start pair{suffix}")

        real = df[f"real{suffix}"].to_numpy(dtype=float)
        imag = df[f"imag{suffix}"].to_numpy(dtype=float)

        z_all = real + 1j * imag

        finite = (
            np.isfinite(ppm_all)
            & np.isfinite(real)
            & np.isfinite(imag)
        )

        opt_mask = preliminary_optimization_mask_base & finite

        if np.count_nonzero(opt_mask) <= (1 + len(orders)):
            print(f"pair{suffix}: skipped in preliminary fit due to insufficient points")
            continue

        # 各pairごとに shape + shift + sideband interval を予備推定する。
        prelim_result = fit_shape_shift_and_interval_for_pair(
            ppm=ppm_all[opt_mask],
            z=z_all[opt_mask],
            orders=orders,
        )

        prelim_gamma = prelim_result["gamma"]
        prelim_sigma = prelim_result["sigma"]
        prelim_shift = prelim_result["peak_shift_ppm"]
        prelim_sb_interval_delta = prelim_result["sb_interval_delta_ppm"]
        prelim_sb_interval_fit = prelim_result["sb_interval_fit"]
        prelim_fit_base_peak_ppm = make_base_peaks_from_interval(orders, prelim_sb_interval_fit)
        prelim_peak_ppm = prelim_fit_base_peak_ppm + prelim_shift

        prelim_final_fit_mask = peak_window_mask(ppm_all, prelim_peak_ppm, FIT_WINDOW_PPM) & finite
        if np.count_nonzero(prelim_final_fit_mask) <= (1 + len(orders)):
            prelim_final_fit_mask = opt_mask

        _, z_fit_prelim = solve_complex_lstsq(
            ppm=ppm_all[prelim_final_fit_mask],
            z=z_all[prelim_final_fit_mask],
            peak_ppm=prelim_peak_ppm,
            gamma=prelim_gamma,
            sigma=prelim_sigma,
        )
        prelim_r2_complex, prelim_r2_real, prelim_r2_imag = calc_r2(
            z_all[prelim_final_fit_mask],
            z_fit_prelim,
        )

        preliminary_rows.append({
            "pair": f"pair{suffix}",
            "suffix": suffix,
            "prelim_gamma": prelim_gamma,
            "prelim_sigma": prelim_sigma,
            "prelim_peak_shift_ppm": prelim_shift,
            "prelim_sb_interval_initial": SB_INTERVAL,
            "prelim_sb_interval_fit": prelim_sb_interval_fit,
            "prelim_sb_interval_delta_ppm": prelim_sb_interval_delta,
            "prelim_center_ppm_fit": CENTER_PPM + prelim_shift,
            "prelim_R2_complex": prelim_r2_complex,
            "prelim_fitPercent_complex": 100.0 * prelim_r2_complex,
            "prelim_R2_real": prelim_r2_real,
            "prelim_fitPercent_real": 100.0 * prelim_r2_real,
            "prelim_R2_imag": prelim_r2_imag,
            "prelim_fitPercent_imag": 100.0 * prelim_r2_imag,
            "prelim_shape_shift_interval_sse": prelim_result["shape_shift_interval_sse"],
            "prelim_shape_shift_interval_success": prelim_result["shape_shift_interval_success"],
            "prelim_shape_shift_interval_message": prelim_result["shape_shift_interval_message"],
            "n_points_optimization": int(np.count_nonzero(opt_mask)),
            "n_points_prelim_final_fit": int(np.count_nonzero(prelim_final_fit_mask)),
        })

        preliminary_successful_suffixes.append(suffix)

        print(f"pair{suffix}: preliminary fit done")
        print(f"  prelim_gamma = {prelim_gamma}")
        print(f"  prelim_sigma = {prelim_sigma}")
        print(f"  prelim_shift = {prelim_shift:+.6f} ppm")
        print(f"  prelim_sb_interval_fit = {prelim_sb_interval_fit}")
        print(f"  prelim_sb_interval_delta = {prelim_sb_interval_delta:+.6f} ppm")
        print(f"  prelim_R2_complex = {prelim_r2_complex:.6f}")

    if len(preliminary_successful_suffixes) == 0:
        raise RuntimeError("予備フィットに成功したデータがありません。")

    prelim_df = pd.DataFrame(preliminary_rows)
    common_shape_info = choose_common_shape_from_preliminary(prelim_df)

    common_gamma = common_shape_info["common_gamma"]
    common_sigma = common_shape_info["common_sigma"]

    print("=" * 60)
    print("common peak shape determined from preliminary fits")
    print(f"  method       = {COMMON_SHAPE_REPRESENTATIVE}")
    print(f"  source pairs = {common_shape_info['common_shape_source_pairs']} / {common_shape_info['common_shape_total_preliminary_pairs']}")
    print(f"  common_gamma = {common_gamma}")
    print(f"  common_sigma = {common_sigma}")

    # =====================================================
    # Step 2: 共通 shape 固定で全pairを再フィット
    # =====================================================

    spectra_out = pd.DataFrame()
    spectra_out["ppm"] = ppm_all

    coeff_rows = []
    r2_rows = []
    shape_shift_rows = []
    successful_suffixes = []

    # 画像出力用に、pairごとの実際のピーク位置を保存しておく
    peak_ppm_by_suffix = {}
    peak_shift_by_suffix = {}
    sb_interval_by_suffix = {}

    for suffix in preliminary_successful_suffixes:

        print("=" * 60)
        print(f"final refit start pair{suffix}")

        real = df[f"real{suffix}"].to_numpy(dtype=float)
        imag = df[f"imag{suffix}"].to_numpy(dtype=float)

        z_all = real + 1j * imag

        finite = (
            np.isfinite(ppm_all)
            & np.isfinite(real)
            & np.isfinite(imag)
        )

        opt_mask = optimization_mask_base & finite

        if np.count_nonzero(opt_mask) <= (1 + len(orders)):
            print(f"pair{suffix}: skipped in final refit due to insufficient points")
            continue

        # 共通 shape を固定し、このpairの peak_shift_ppm だけを最適化する。
        shift_result = fit_shift_for_pair_fixed_shape(
            ppm=ppm_all[opt_mask],
            z=z_all[opt_mask],
            base_peak_ppm=base_peak_ppm,
            gamma=common_gamma,
            sigma=common_sigma,
        )

        peak_shift_ppm = shift_result["peak_shift_ppm"]

        # peak_shift_ppm が決まった後に、サイドバンド間隔だけをpairごとに微調整する。
        interval_mask = make_interval_adjustment_mask(ppm_all, orders, peak_shift_ppm) & finite

        if np.count_nonzero(interval_mask) <= (1 + len(orders)):
            print(
                f"pair{suffix}: interval optimization mask has insufficient points; "
                "fallback to shift optimization mask."
            )
            interval_mask = opt_mask

        interval_result = fit_interval_delta_for_pair_fixed_shape_and_shift(
            ppm=ppm_all[interval_mask],
            z=z_all[interval_mask],
            orders=orders,
            peak_shift_ppm=peak_shift_ppm,
            gamma=common_gamma,
            sigma=common_sigma,
        )

        sb_interval_delta_ppm = interval_result["sb_interval_delta_ppm"]
        sb_interval_fit = interval_result["sb_interval_fit"]
        fit_base_peak_ppm = make_base_peaks_from_interval(orders, sb_interval_fit)
        peak_ppm = fit_base_peak_ppm + peak_shift_ppm

        print(f"pair{suffix}: optimized shift and sideband interval with common shape")
        print(f"  common_gamma        = {common_gamma}")
        print(f"  common_sigma        = {common_sigma}")
        print(f"  peak_shift_ppm      = {peak_shift_ppm:+.6f}")
        print(f"  sb_interval_initial = {SB_INTERVAL}")
        print(f"  sb_interval_fit     = {sb_interval_fit}")
        print(f"  sb_interval_delta   = {sb_interval_delta_ppm:+.6f}")
        print(f"  shift_only_sse      = {shift_result['shift_only_sse']}")
        print(f"  interval_only_sse   = {interval_result['interval_only_sse']}")

        peak_ppm_by_suffix[suffix] = peak_ppm.copy()
        peak_shift_by_suffix[suffix] = peak_shift_ppm
        sb_interval_by_suffix[suffix] = sb_interval_fit

        # 最終的な係数計算には、間隔微調整後ピーク位置の ± FIT_WINDOW_PPM を使う。
        final_fit_mask = peak_window_mask(ppm_all, peak_ppm, FIT_WINDOW_PPM) & finite

        if np.count_nonzero(final_fit_mask) <= (1 + len(orders)):
            print(
                f"pair{suffix}: final fit mask has insufficient points; "
                "fallback to optimization mask."
            )
            final_fit_mask = opt_mask

        coef, _ = solve_complex_lstsq(
            ppm=ppm_all[final_fit_mask],
            z=z_all[final_fit_mask],
            peak_ppm=peak_ppm,
            gamma=common_gamma,
            sigma=common_sigma,
        )

        # 全ppm範囲でフィッティングスペクトルを作る
        x_all = build_design_matrix(ppm_all, peak_ppm, common_gamma, common_sigma)
        z_fit_all = x_all @ coef
        z_res_all = z_all - z_fit_all

        spectra_out[f"real_obs{suffix}"] = real
        spectra_out[f"imag_obs{suffix}"] = imag
        spectra_out[f"real_fit{suffix}"] = z_fit_all.real
        spectra_out[f"imag_fit{suffix}"] = z_fit_all.imag
        spectra_out[f"real_res{suffix}"] = z_res_all.real
        spectra_out[f"imag_res{suffix}"] = z_res_all.imag

        # R2 は、最終的にフィットしたピーク周りの点で計算する
        z_fit_mask = z_fit_all[final_fit_mask]
        r2_complex, r2_real, r2_imag = calc_r2(z_all[final_fit_mask], z_fit_mask)

        r2_rows.append({
            "pair": f"pair{suffix}",
            "suffix": suffix,
            "R2_complex": r2_complex,
            "fitPercent_complex": 100.0 * r2_complex,
            "R2_real": r2_real,
            "fitPercent_real": 100.0 * r2_real,
            "R2_imag": r2_imag,
            "fitPercent_imag": 100.0 * r2_imag,
            "gamma": common_gamma,
            "sigma": common_sigma,
            "lorentzian_FWHM": 2.0 * common_gamma,
            "gaussian_FWHM": 2.0 * np.sqrt(2.0 * np.log(2.0)) * common_sigma,
            "peak_shift_ppm": peak_shift_ppm,
            "sb_interval_initial": SB_INTERVAL,
            "sb_interval_fit": sb_interval_fit,
            "sb_interval_delta_ppm": sb_interval_delta_ppm,
            "center_ppm_initial": CENTER_PPM,
            "center_ppm_fit": CENTER_PPM + peak_shift_ppm,
            "shift_only_sse": shift_result["shift_only_sse"],
            "interval_only_sse": interval_result["interval_only_sse"],
            "n_points_optimization": int(np.count_nonzero(opt_mask)),
            "n_points_interval_optimization": int(np.count_nonzero(interval_mask)),
            "n_points_final_fit": int(np.count_nonzero(final_fit_mask)),
        })

        shape_shift_rows.append({
            "pair": f"pair{suffix}",
            "suffix": suffix,
            "gamma": common_gamma,
            "sigma": common_sigma,
            "lorentzian_FWHM": 2.0 * common_gamma,
            "gaussian_FWHM": 2.0 * np.sqrt(2.0 * np.log(2.0)) * common_sigma,
            "peak_shift_ppm": peak_shift_ppm,
            "sb_interval_initial": SB_INTERVAL,
            "sb_interval_fit": sb_interval_fit,
            "sb_interval_delta_ppm": sb_interval_delta_ppm,
            "center_ppm_initial": CENTER_PPM,
            "center_ppm_fit": CENTER_PPM + peak_shift_ppm,
            "shift_only_sse": shift_result["shift_only_sse"],
            "shift_only_success": shift_result["shift_only_success"],
            "shift_only_message": shift_result["shift_only_message"],
            "interval_only_sse": interval_result["interval_only_sse"],
            "interval_only_success": interval_result["interval_only_success"],
            "interval_only_message": interval_result["interval_only_message"],
            "n_points_optimization": int(np.count_nonzero(opt_mask)),
            "n_points_interval_optimization": int(np.count_nonzero(interval_mask)),
            "n_points_final_fit": int(np.count_nonzero(final_fit_mask)),
            "shape_mode": "gaussian_common_from_preliminary_median_interval_refit",
        })

        baseline = coef[0]
        c_peaks = coef[1:]

        for order, base_p0, fit_base_p0, p0, c in zip(orders, base_peak_ppm, fit_base_peak_ppm, peak_ppm, c_peaks):

            # C = A - i * IMAG_SIGN * D
            A = c.real
            D = -IMAG_SIGN * c.imag

            intensity = abs(c)
            phase_rad = math.atan2(D, A)
            phase_deg = phase_rad * 180.0 / math.pi

            coeff_rows.append({
                "pair": f"pair{suffix}",
                "suffix": suffix,
                "order": int(order),
                "basePeakPPM": base_p0,
                "fitBasePeakPPM": fit_base_p0,
                "peakPPM": p0,
                "peak_shift_ppm": peak_shift_ppm,
                "sb_interval_initial": SB_INTERVAL,
                "sb_interval_fit": sb_interval_fit,
                "sb_interval_delta_ppm": sb_interval_delta_ppm,
                "baseline_real": baseline.real,
                "baseline_imag": baseline.imag,
                "C_real": c.real,
                "C_imag": c.imag,
                "A": A,
                "D": D,
                "intensity": intensity,
                "phase_rad": phase_rad,
                "phase_deg": phase_deg,
                "gamma": common_gamma,
                "sigma": common_sigma,
                "lorentzian_FWHM": 2.0 * common_gamma,
                "gaussian_FWHM": 2.0 * np.sqrt(2.0 * np.log(2.0)) * common_sigma,
            })

        successful_suffixes.append(suffix)

        print(f"pair{suffix}: final refit done, R2_complex = {r2_complex:.6f}")

    if len(successful_suffixes) == 0:
        raise RuntimeError("最終フィットに成功したデータがありません。")

    # =====================================================
    # CSV出力
    # =====================================================

    spectra_path = os.path.join(OUTPUT_DIR, "complex_fit_spectra.csv")
    coeff_path = os.path.join(OUTPUT_DIR, "complex_fit_coefficients.csv")
    r2_path = os.path.join(OUTPUT_DIR, "complex_fit_R2.csv")
    preliminary_shape_shift_path = os.path.join(OUTPUT_DIR, "preliminary_shape_shift_parameters_by_pair.csv")
    shape_shift_path = os.path.join(OUTPUT_DIR, "shape_shift_parameters_by_pair.csv")
    settings_path = os.path.join(OUTPUT_DIR, "analysis_settings.csv")

    spectra_out.to_csv(
        spectra_path,
        index=False,
        float_format="%.15g",
    )

    coeff_df = pd.DataFrame(coeff_rows)

    coeff_df.to_csv(
        coeff_path,
        index=False,
        float_format="%.15g",
    )

    r2_df = pd.DataFrame(r2_rows)
    r2_df = add_r2_summary_rows(r2_df)

    r2_df.to_csv(
        r2_path,
        index=False,
        float_format="%.15g",
    )

    prelim_df.to_csv(
        preliminary_shape_shift_path,
        index=False,
        float_format="%.15g",
    )

    pd.DataFrame(shape_shift_rows).to_csv(
        shape_shift_path,
        index=False,
        float_format="%.15g",
    )

    settings_rows = [
        {"parameter": "line_shape_model", "value": "gaussian_only"},
        {"parameter": "gaussian_implementation", "value": "scipy.special.wofz_gamma_zero"},
        {"parameter": "imag_sign", "value": IMAG_SIGN},
        {"parameter": "center_ppm_initial", "value": CENTER_PPM},
        {"parameter": "sb_interval", "value": SB_INTERVAL},
        {"parameter": "max_sideband_order", "value": MAX_SIDEBAND_ORDER},
        {"parameter": "fit_window_ppm", "value": FIT_WINDOW_PPM},
        {"parameter": "peak_shift_min_ppm", "value": PEAK_SHIFT_MIN_PPM},
        {"parameter": "peak_shift_max_ppm", "value": PEAK_SHIFT_MAX_PPM},
        {"parameter": "gamma_min", "value": GAMMA_MIN},
        {"parameter": "gamma_max", "value": GAMMA_MAX},
        {"parameter": "sigma_min", "value": SIGMA_MIN},
        {"parameter": "sigma_max", "value": SIGMA_MAX},
        {"parameter": "use_multistart_fit", "value": USE_MULTISTART_FIT},
        {"parameter": "shape_fit_mode", "value": "gaussian_common_from_preliminary_median"},
        {"parameter": "preliminary_shape_fit_mode", "value": "gaussian_independent_per_pair_shape_shift_interval"},
        {"parameter": "common_shape_representative", "value": COMMON_SHAPE_REPRESENTATIVE},
        {"parameter": "use_common_shape_r2_filter", "value": USE_COMMON_SHAPE_R2_FILTER},
        {"parameter": "common_shape_r2_min", "value": COMMON_SHAPE_R2_MIN},
        {"parameter": "common_shape_source_pairs", "value": common_shape_info["common_shape_source_pairs"]},
        {"parameter": "common_shape_total_preliminary_pairs", "value": common_shape_info["common_shape_total_preliminary_pairs"]},
        {"parameter": "common_shape_source_pair_names", "value": common_shape_info["common_shape_source_pair_names"]},
        {"parameter": "common_gamma", "value": common_gamma},
        {"parameter": "common_sigma", "value": common_sigma},
        {"parameter": "shift_only_opt_xatol", "value": SHIFT_ONLY_OPT_XATOL},
        {"parameter": "optimize_sb_interval_after_shift", "value": OPTIMIZE_SB_INTERVAL_AFTER_SHIFT},
        {"parameter": "sb_interval_delta_min_ppm", "value": SB_INTERVAL_DELTA_MIN_PPM},
        {"parameter": "sb_interval_delta_max_ppm", "value": SB_INTERVAL_DELTA_MAX_PPM},
        {"parameter": "sb_interval_only_opt_xatol", "value": SB_INTERVAL_ONLY_OPT_XATOL},
        {"parameter": "peak_shift_mode", "value": "common_shift_per_pair_then_interval_per_pair"},
        {"parameter": "image_subdir", "value": IMAGE_SUBDIR_NAME},
        {"parameter": "residual_image_subdir", "value": RESIDUAL_IMAGE_SUBDIR_NAME},
        {"parameter": "number_of_preliminary_successful_pairs", "value": len(preliminary_successful_suffixes)},
        {"parameter": "number_of_successful_pairs", "value": len(successful_suffixes)},
    ]

    pd.DataFrame(settings_rows).to_csv(
        settings_path,
        index=False,
        float_format="%.15g",
    )

    # 0, -1~+1, ..., -N~+N の強度・位相CSV
    write_sideband_subset_csv(coeff_df, OUTPUT_DIR)

    # =====================================================
    # 全データ分の画像出力
    # =====================================================

    print("start writing fit overlay images...")

    for suffix in successful_suffixes:
        make_overlay_plots_for_pair(
            spectra_out=spectra_out,
            suffix=suffix,
            peak_ppm=peak_ppm_by_suffix[suffix],
            peak_shift_ppm=peak_shift_by_suffix[suffix],
            image_output_dir=image_output_dir,
        )

    print("start writing residual spectrum images...")

    for suffix in successful_suffixes:
        make_residual_plots_for_pair(
            spectra_out=spectra_out,
            suffix=suffix,
            peak_ppm=peak_ppm_by_suffix[suffix],
            peak_shift_ppm=peak_shift_by_suffix[suffix],
            residual_output_dir=residual_output_dir,
        )

    print("finished.")
    print(f"output directory: {OUTPUT_DIR}")
    print(f"image output directory: {image_output_dir}")
    print(f"residual image output directory: {residual_output_dir}")
    print(f"number of preliminary fitted pairs: {len(preliminary_successful_suffixes)}")
    print(f"number of final fitted pairs: {len(successful_suffixes)}")
    print(f"common_gamma = {common_gamma}")
    print(f"common_sigma = {common_sigma}")
    print(f"sideband interval adjustment range = {SB_INTERVAL_DELTA_MIN_PPM} to {SB_INTERVAL_DELTA_MAX_PPM} ppm")
    print(f"wrote: {spectra_path}")
    print(f"wrote: {coeff_path}")
    print(f"wrote: {r2_path}")
    print(f"wrote: {preliminary_shape_shift_path}")
    print(f"wrote: {shape_shift_path}")
    print(f"wrote: {settings_path}")


if __name__ == "__main__":
    main()