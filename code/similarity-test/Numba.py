# -*- coding: utf-8 -*-
import math
import numpy as np
from numba import njit, prange, literal_unroll

SQRT_3_OVER_2 = math.sqrt(3.0 / 2.0)
AXIS_SIGNS = ((1., 1., 1.), (1., -1., -1.), (-1., 1., -1.), (-1., -1., 1.))
# PC三角関数の列順: sin(a),cos(a),sin(2a),cos(2a),sin(b),cos(b),sin(2b),cos(2b),sin(2g),cos(2g)
PC_SIGNS = np.array([
    [ 1,  1,  1, 1, 1,  1,  1, 1, 1, 1],  # (a,b,g)
    [-1, -1,  1, 1, 1,  1,  1, 1, 1, 1],  # (a+180,b,g)
    [-1,  1, -1, 1, 1, -1, -1, 1, 1, 1],  # (-a,180-b,180+g)
    [ 1, -1, -1, 1, 1, -1, -1, 1, 1, 1],  # (180-a,180-b,180+g)
], dtype=np.float64)

# ===== 回転行列と対称等価なPC候補の除去 =====
@njit(cache=True) #←入れたら速くなるらしい
def _euler_entries(alpha, beta, gamma, deg):
    """回転行列を生成。Z周りにγ→Y周りにβ→Z周りにαの順で回す（回転行列を作用させる）"""
    a, b, g = alpha * deg, beta * deg, gamma * deg
    sa, ca = math.sin(a), math.cos(a)
    sb, cb = math.sin(b), math.cos(b)
    sg, cg = math.sin(g), math.cos(g)
    return (ca*cb*cg-sa*sg, -ca*cb*sg-sa*cg, ca*sb,
            sa*cb*cg+ca*sg, -sa*cb*sg+ca*cg, sa*sb,
            -sb*cg, sb*sg, cb)

@njit(cache=True)
def _canonical_key(alpha, beta, gamma, deg, scale, zero_tol):
    """PC角を入れると、識別行列を返す。16通りの等価配向から辞書順最小のキーを選ぶ。"""
    R = np.array(_euler_entries(alpha, beta, gamma, deg)).reshape(3, 3)
    best = np.empty(9, dtype=np.int64)
    candidate = np.empty(9, dtype=np.int64)
    initialized = False

    for left in AXIS_SIGNS:
        for right in AXIS_SIGNS:
            for i in range(3):
                for j in range(3):
                    x = R[i, j] * left[i] * right[j]
                    candidate[3*i+j] = int(np.rint((0.0 if abs(x) < zero_tol else x) * scale))

            less = not initialized
            if initialized:
                """候補と現状の最適値を比較"""
                for k in range(9):
                    if candidate[k] != best[k]:
                        less = candidate[k] < best[k] #どちらが小さいか判定
                        break
            if less:
                best[:] = candidate
                initialized = True
    return best

@njit(cache=True, parallel=True)

def stage1_canonical_keys(a, b, g, deg, scale, zero_tol):
    """PC角の候補全てについて識別行列をまとめて取得"""
    total = len(a) * len(b) * len(g)
    keys = np.empty((total, 9), dtype=np.int64) #識別行列を入れ込む箱
    for p in prange(total):
        ia = p // (len(b) * len(g))
        ib, ig = (p // len(g)) % len(b), p % len(g)
        keys[p] = _canonical_key(a[ia], b[ib], g[ig], deg, scale, zero_tol)
    return keys

# ===== CSA係数（元の展開式・符号規約を維持） =====
@njit(cache=True)
def calc_coeffs(
    sin_b, cos_b, sin2_b, cos2_b,
    sin2_g, cos2_g,
    sin_ge, cos_ge, sin2_ge, cos2_ge,
    sin_bcr, cos_bcr, sin2_bcr, cos2_bcr,
    eta, zeta, sin_tm, sin2_tm,
):
    """CSA の c1, s1, c2, s2 を評価する。
    b = beta_pc
    g = gamma_pc
    ge = alpha_pc + gamma_cr
    bcr = beta_cr
    tm = theta_m(MAS角)"""

    sin_b_sq = sin_b * sin_b
    cos_b_sq = cos_b * cos_b
    sin_bcr_sq = sin_bcr * sin_bcr
    cos_bcr_sq = cos_bcr * cos_bcr
    sin_tm_sq = sin_tm * sin_tm

    # 1st-cosine coefficient
    c1_val = (3.0 / 16.0) * SQRT_3_OVER_2 * zeta * (
        (-1.0 - 3.0 * cos2_b + 2.0 * sin_b_sq * cos2_ge) * sin2_bcr
        - 4.0 * cos2_bcr * cos_ge * sin2_b
        - (eta / 3.0) * (
            cos2_g * (
                (3.0 + cos2_b) * cos2_ge * sin2_bcr
                - 6.0 * sin2_bcr * sin_b_sq
                + 4.0 * cos2_bcr * cos_ge * sin2_b
            ) - 4.0 * sin2_g * (
                2.0 * sin_b * cos2_bcr * sin_ge
                + cos_b * sin2_bcr * sin2_ge
            )
        )
    ) * sin2_tm

    # 1st-sine coefficient
    s1_val = (1.0 / 4.0) * SQRT_3_OVER_2 * zeta * (
        3.0 * (cos_bcr * sin2_b * sin_ge - sin_bcr * sin_b_sq * sin2_ge)
        + eta * (
            2.0 * cos_b * cos2_ge * sin2_g * sin_bcr
            + cos_bcr * (2.0 * cos_ge * sin2_g * sin_b + cos2_g * sin2_b * sin_ge)
            + cos2_g * (1.0 + cos_b_sq) * sin_bcr * sin2_ge
        )
    ) * sin2_tm

    # 2nd-cosine coefficient
    c2_val = (1.0 / 16.0) * SQRT_3_OVER_2 * zeta * (
        3.0 * (
            (1.0 + 3.0 * cos2_b) * sin_bcr_sq
            + 8.0 * cos_bcr * cos_b * cos_ge * sin_bcr * sin_b
            + (3.0 + cos2_bcr) * cos2_ge * sin_b_sq
        ) - (eta / 2.0) * (
            cos2_g * (
                (3.0 + cos2_bcr) * (3.0 + cos2_b) * cos2_ge
                + 12.0 * sin_bcr_sq * sin_b_sq
                - 4.0 * cos_ge * sin2_bcr * sin2_b
            ) + 8.0 * sin2_g * (
                sin2_bcr * sin_b * sin_ge
                - (1.0 + cos_bcr_sq) * cos_b * sin2_ge
            )
        )
    ) * sin_tm_sq

    # 2nd-sine coefficient
    s2_val = (1.0 / 4.0) * SQRT_3_OVER_2 * zeta * (
        -3.0 * (sin_bcr * sin2_b * sin_ge + cos_bcr * sin_b_sq * sin2_ge)
        + eta * (
            -sin_bcr * (2.0 * cos_ge * sin2_g * sin_b + cos2_g * sin2_b * sin_ge)
            + cos_bcr * (2.0 * cos_b * cos2_ge * sin2_g
                         + (1.0 + cos_b_sq) * cos2_g * sin2_ge)
        )
    ) * sin_tm_sq

    return c1_val, s1_val, c2_val, s2_val

# ===== サイドバンド積分・4等価配向 =====
@njit(cache=True, inline="always")
def _add_angle_trig(x, y):
    """加法定理から三角関数を計算"""
    sx, cx, s2x, c2x = x
    sy, cy, s2y, c2y = y
    return sx*cy+cx*sy, cx*cy-sx*sy, s2x*c2y+c2x*s2y, c2x*c2y-s2x*s2y

@njit(cache=True)
def calc_base_integrals(coeffs, const_val, integration):
    """c1~s2の情報から各サイドバンドの強度を計算"""
    c1, s1, c2, s2 = coeffs
    sin_s, cos_s, sin_2s, cos_2s, weighted_r, weighted_i = integration #各積分点についての値
    n_sideband, n_s = weighted_r.shape
    out_r = np.zeros(n_sideband, dtype=np.float64)
    out_i = np.zeros(n_sideband, dtype=np.float64)
    for k in range(n_s): #各積分点ごとに加算
        phase = const_val * (c1*sin_s[k] - s1*cos_s[k] + 0.5*c2*sin_2s[k] - 0.5*s2*cos_2s[k])
        er, ei = math.cos(phase), math.sin(phase)
        for j in range(n_sideband): #各サイドバンドごとに加算
            ar, ai = weighted_r[j, k], weighted_i[j, k]
            out_r[j] += ar*er - ai*ei
            out_i[j] += ar*ei + ai*er
    return out_r, out_i

@njit(cache=True)
def prepare_orientation_models(pc_trig, gcr_trig, bcr_trig, csa, mas, integration):
    """結晶4サイトのCSA係数と積分強度(実・虚)を計算。"""
    eta, zeta = csa
    sin_tm, sin2_tm, const_val = mas
    n_sb = integration[4].shape[0] #Integrationの5番目の要素の大きさからサイドバンド次数を判定
    base_r = np.empty((4, n_sb), dtype=np.float64)
    base_i = np.empty((4, n_sb), dtype=np.float64)
    coeffs_all = np.empty((4, 4), dtype=np.float64)
    for q in range(4):
        sa, ca, s2a, c2a = (pc_trig[0]*PC_SIGNS[q, 0], pc_trig[1]*PC_SIGNS[q, 1],
                            pc_trig[2]*PC_SIGNS[q, 2], pc_trig[3]*PC_SIGNS[q, 3])
        sb, cb, s2b, c2b = (pc_trig[4]*PC_SIGNS[q, 4], pc_trig[5]*PC_SIGNS[q, 5],
                            pc_trig[6]*PC_SIGNS[q, 6], pc_trig[7]*PC_SIGNS[q, 7])
        ge = _add_angle_trig((sa, ca, s2a, c2a), gcr_trig)
        sg, cg = pc_trig[8], pc_trig[9]  # 2gamma のsin/cosは4配向で不変
        coeffs = calc_coeffs(sb, cb, s2b, c2b, sg, cg,
            ge[0], ge[1], ge[2], ge[3], bcr_trig[0], bcr_trig[1], bcr_trig[2], bcr_trig[3],
            eta, zeta, sin_tm, sin2_tm)
        for k in range(4): #c1,c2,s1,s2の4つを保存
            coeffs_all[q, k] = coeffs[k]
        r, i = calc_base_integrals(coeffs, const_val, integration)
        base_r[q], base_i[q] = r, i
    return base_r, base_i, coeffs_all

# ===== シミュレーションと複素コサイン類似度 =====
@njit(cache=True, inline="always")
def _phase_factors(coeffs, const_val, cg, sg, c2g, s2g):
    """三角関数の値から4サイト分の位相因子を計算"""
    factors = np.empty((4, 2), dtype=np.float64)
    for q in range(4):
        c1, s1, c2, s2 = coeffs[q]
        phase = const_val * (s1*cg + 0.5*s2*c2g - c1*sg - 0.5*c2*s2g)#calc_base_integralsの時とは符号が逆
        factors[q, 0] = math.cos(phase)
        factors[q, 1] = math.sin(phase)
    return factors

@njit(cache=True, inline="always")
def _simulation_value(base_r, base_i, factors, j, sfr, sfi):
    """4配向の複素振幅を加算し、sideband位相因子を掛ける。"""
    acc_r, acc_i = 0.0, 0.0
    for q in literal_unroll((0, 1, 2, 3)):
        er, ei = factors[q]
        br, bi = base_r[q, j], base_i[q, j]
        acc_r += er*br - ei*bi #実部積分
        acc_i += er*bi + ei*br #虚部積分
    return sfr*acc_r - sfi*acc_i, sfr*acc_i + sfi*acc_r #全サイト共通の位相因子かける

@njit(cache=True)
def _evaluate_corr(models, const_val, rotor_phase, exp_data):
    """複素強度行列からコサイン類似度を出す"""
    base_r, base_i, coeffs = models
    cos_g, sin_g, cos_2g, sin_2g, side_r, side_i = rotor_phase
    exp_r, exp_i, exp_norm = exp_data  # 実験行列の複素共役とノルム
    num_r, num_i, sim_norm_sq = 0.0, 0.0, 0.0
    for g in range(len(cos_g)): #ローター初期位相についてのループ
        factors = _phase_factors(coeffs, const_val, cos_g[g], sin_g[g], cos_2g[g], sin_2g[g])
        for j in range(base_r.shape[1]): #各サイドバンドについてのループ
            vr, vi = _simulation_value(base_r, base_i, factors, j, side_r[g, j], side_i[g, j])
            zr, zi = exp_r[g, j], exp_i[g, j]
            num_r += zr*vr - zi*vi #複素内積の実部
            num_i += zr*vi + zi*vr #複素内積の虚部
            sim_norm_sq += vr*vr + vi*vi #シミュレーション行列のノルム
    if sim_norm_sq == 0.0:
        return 0.0
    return math.sqrt(num_r*num_r + num_i*num_i) / (exp_norm*math.sqrt(sim_norm_sq)) #複素類似度

@njit(cache=True)
def _best_gamma_offset(models, const_val, gamma_batch, exp_data, tie_eps):
    """ローター初期位相の候補から最も良いものとその時の類似度を計算"""
    keys, cg, sg, c2g, s2g, sr, si = gamma_batch
    best_corr, best_offset = -1.0, keys[0]
    for off in range(len(keys)): #ローター初期位相の候補数だけ実行
        rotor_phase = (cg[off], sg[off], c2g[off], s2g[off], sr[off], si[off]) #各番号での三角関数の値を取得
        corr = _evaluate_corr(models, const_val, rotor_phase, exp_data)
        diff = corr - best_corr
        if diff > tie_eps or (abs(diff) <= tie_eps and keys[off] < best_offset): #最大類似度の更新条件
            best_corr, best_offset = corr, keys[off]
    return best_corr, best_offset

# ===== Stage 1 / PC探索 / CR探索 共通カーネル =====
@njit(cache=True, parallel=True)
def search_kernel(pc_trig, gcr_trig, bcr_trig, gamma_batch, exp_data, csa, mas, integration, tie_eps):
    """PC角およびCR角を並列評価し、各点でローター初期位相を最適化。その時のローター初期位相と類似度を返す"""
    ng, nb = len(gcr_trig), len(bcr_trig)
    total = len(pc_trig)*ng*nb #探索する全候補数
    best_corrs = np.empty(total, dtype=np.float64)
    best_offsets = np.empty(total, dtype=np.float64)
    for p in prange(total):
        ip, ig, ib = p // (ng*nb), (p // nb) % ng, p % nb
        gt, bt = gcr_trig[ig], bcr_trig[ib]
        models = prepare_orientation_models(pc_trig[ip], (gt[0], gt[1], gt[2], gt[3]),
            (bt[0], bt[1], bt[2], bt[3]), csa, mas, integration)
        best_corrs[p], best_offsets[p] = _best_gamma_offset(models, mas[2], gamma_batch, exp_data, tie_eps)
    return best_corrs, best_offsets

# ===== 最終候補の複素シミュレーション行列 =====
@njit(cache=True)
def build_simulation_matrix(pc_trig, gcr_trig, bcr_trig, gamma_batch, csa, mas, integration):
    """最終候補のみ複素シミュレーション行列を作成。"""
    models = prepare_orientation_models(pc_trig, gcr_trig, bcr_trig, csa, mas, integration)
    base_r, base_i, coeffs = models
    _, cg_all, sg_all, c2g_all, s2g_all, sr_all, si_all = gamma_batch
    cg, sg, c2g, s2g, sr, si = cg_all[0], sg_all[0], c2g_all[0], s2g_all[0], sr_all[0], si_all[0]
    out = np.empty((len(cg), base_r.shape[1]), dtype=np.complex128)
    for g in range(len(cg)):
        factors = _phase_factors(coeffs, mas[2], cg[g], sg[g], c2g[g], s2g[g])
        for j in range(base_r.shape[1]):
            vr, vi = _simulation_value(base_r, base_i, factors, j, sr[g, j], si[g, j])
            out[g, j] = vr + 1j*vi
    return out
