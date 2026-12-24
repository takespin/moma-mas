import math
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import numpy as np
from numba import set_num_threads, config as numba_config
from Numba import stage1_canonical_keys, search_kernel, build_simulation_matrix

# ===== 設定 =====
NUMBA_NUM_THREADS = min(8, os.cpu_count() or 4, numba_config.NUMBA_NUM_THREADS)
CSV_ROW_START, CSV_COL_START = 1, 2
DEFAULT_MAS_RATE = 1000.0
DEFAULT_CONST_SCALE = 100.635616

# 実験ID、初期(phi,theta)
EXPERIMENTS = [
    dict(id="su-1", phi_theta=(20.0, 30.0)),
    dict(id="su-2",   phi_theta=(30.0, 45.0)),
    dict(id="su-3",   phi_theta=(90.0, 90.0)),
]
RESULT_TXT = "result.txt"

# CSA: 0 <= eta <= 1、zeta [ppm]
ETA, ZETA = 0.79, -70.38
SIDEBAND_ORDER, GAMMA_PHASE_COUNT, INTEGRATION_POINTS = 3, 20, 360

# Stage 1: (開始角, 終了角, 刻み幅) [deg]。βのみ終点を含む。
PC_COARSE = {
    "alpha": (0.0, 360.0, 4.0),
    "beta": (0.0, 180.0, 2.0),
    "gamma": (0.0, 360.0, 4.0),
    "gamma_offset": (0.0, 360.0, 6.0),
}
# PC=(alpha,beta,gamma)、CR=(gamma_cr,beta_cr,gamma_offset)
# half: 探索半幅、step: 刻み幅、min: 縮小の下限、shrink: 縮小率
PC_SEARCH = dict(half=(4.0, 2.0, 4.0), step=(0.5, 0.5, 0.5),
                 min_half=(0.08, 0.04, 0.08), min_step=(0.01, 0.01, 0.01), shrink=0.5)
CR_SEARCH = dict(half=(5.0, 5.0, 5.0), step=(1.0, 1.0, 1.0),
                 min_half=(0.5, 0.5, 0.5), min_step=(0.1, 0.1, 0.1), shrink=0.5)
CENTRAL_FRACTION = 0.25             # 中央側の判定: |移動量| <= half * CENTRAL_FRACTION
CENTRAL_REQUIRED_COUNT = 2         # 連続中央判定の回数で縮小
FINAL_MOVE_STEPS = 1.0             # 最小解像度で許容する移動量 [step単位]
FINAL_STABLE_REQUIRED_COUNT = 2    # 最小解像度での連続安定回数
MIN_ADAPTIVE_CYCLES, MAX_ADAPTIVE_CYCLES = 2, 100
TIE_EPS, MATRIX_KEY_DECIMALS = 1.0e-15, 12

# ===== 固定定数・事前計算 =====
DEG = math.pi / 180.0
EPS = 1.0e-12
CSA = (ETA, ZETA)
THETA_M = math.acos(math.sqrt(1.0 / 3.0))
MAS_ANGLE = (math.sin(THETA_M), math.sin(2.0 * THETA_M))
SIDEBAND_INDICES = np.arange(-SIDEBAND_ORDER, SIDEBAND_ORDER + 1, dtype=np.int64)
G_PHASE_BASE = np.linspace(0.0, 2.0*np.pi, GAMMA_PHASE_COUNT, endpoint=False)
CSV_NROWS, CSV_NCOLS = len(SIDEBAND_INDICES), GAMMA_PHASE_COUNT

def prepare_integration():
    """各積分点での三角関数を計算"""
    s = np.linspace(0.0, 2.0*np.pi, INTEGRATION_POINTS)
    weights = np.full(s.shape, s[1]-s[0], dtype=np.float64)
    weights[[0, -1]] *= 0.5 #端っこだけ半分にする
    phase = -SIDEBAND_INDICES[:, None] * s[None, :]
    return (np.sin(s), np.cos(s), np.sin(2*s), np.cos(2*s),
            np.ascontiguousarray(np.cos(phase)*weights), np.ascontiguousarray(np.sin(phase)*weights))
INTEGRATION = prepare_integration()

# ===== 角度・グリッド =====
def normalize_angles(values):
    """第1・3成分(α、γ)は周期角、第2成分(β)は0~180の範囲外は切り詰め。"""
    x = np.array(values, dtype=np.float64, copy=True)
    x[..., 0] %= 360.0
    x[..., 1] = np.clip(x[..., 1], 0.0, 180.0)
    x[..., 2] %= 360.0
    return x

def angle_delta(new, old):
    """探索で角度がどれだけ移動したかを求める。周期角は最短の符号付き角度差、βは通常の差(切り詰めているため)。"""
    d = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    d[..., 0] = (d[..., 0]+180.0) % 360.0 - 180.0
    d[..., 2] = (d[..., 2]+180.0) % 360.0 - 180.0
    return d

def phi_theta_to_gamma_beta(phi_deg, theta_deg):
    """v=(sin(θ)sin(Φ), cos(θ), -sin(θ)cos(Φ)) をCR Euler角へ変換。"""
    phi, theta = math.radians(float(phi_deg)), math.radians(float(theta_deg))
    vx, vy, vz = math.sin(theta)*math.sin(phi), math.cos(theta), -math.sin(theta)*math.cos(phi)
    return math.degrees(math.atan2(vy, -vx)), math.degrees(math.acos(min(1., max(-1., vz))))

def gamma_beta_to_phi_theta(gamma_deg, beta_deg):
    """v=(-sin(β)cos(γ), sin(β)sin(γ), cos(β)) を入力表現へ戻す。"""
    g = math.radians(float(gamma_deg) % 360.0)
    b = math.radians(min(180., max(0., float(beta_deg))))
    vx, vy, vz = -math.sin(b)*math.cos(g), math.sin(b)*math.sin(g), math.cos(b)
    return math.degrees(math.atan2(vx, -vz)), math.degrees(math.acos(min(1., max(-1., vy))))

def coarse_grid(bounds, bounded=False):
    """開始角、終了角、刻み幅を受け取り角度候補を作成。β、bounded=Trueの場合は0と180が異なるためEPSを終了値に足す"""
    start, end, step = bounds
    return np.arange(start, end + (EPS if bounded else 0.0), step, dtype=np.float64)

def stage1_pc_triplets():
    """4×4種類の結晶軸・PAS軸対称性で等価な候補を除き、PC角候補および除去前の候補数を返す。引数はなく、冒頭部の「PC_COARSE」から作成。
       理解するにはNumbaの「stage1_canonical_keys」→「canonical_key」→「euler_entries」をたどる"""
    axes = tuple(coarse_grid(PC_COARSE[key], i == 1) for i, key in enumerate(("alpha", "beta", "gamma"))) 
    keys = stage1_canonical_keys(*axes, DEG, float(10**MATRIX_KEY_DECIMALS), 10.0**(-MATRIX_KEY_DECIMALS)) #全PC候補について識別行列を導出
    _, first = np.unique(keys, axis=0, return_index=True) #同じキーをまとめて、最初に出てきた番号をfirstとして取得
    del keys
    shape = tuple(map(len, axes)) #各角度の候補数
    indices = np.unravel_index(np.sort(first), shape) #firstの情報を番号に変換
    return np.column_stack([a[i] for a, i in zip(axes, indices)]), math.prod(shape) #axesとindicesから等価なものを除いた全PC角を取得

def angle_trig(deg_values):
    """1角度からcosやsinを作る"""
    r = np.asarray(deg_values, dtype=np.float64)*DEG
    return np.column_stack((np.sin(r), np.cos(r), np.sin(2*r), np.cos(2*r)))

def make_orientation(triplets):
    """3角度からcosやsinを作る"""
    angles = normalize_angles(triplets)
    a, b, g = (angle_trig(angles[:, i]) for i in range(3))
    return np.ascontiguousarray(np.column_stack((a, b, g[:, 2:])))

def gamma_offset_arrays(offsets_deg):
    """候補offset × rotor初期位相 × sidebandの位相因子を作る。"""
    keys = np.mod(np.asarray(offsets_deg, dtype=np.float64), 360.0)
    phase = G_PHASE_BASE[None, :] + keys[:, None]*DEG
    side_phase = phase[:, :, None]*SIDEBAND_INDICES[None, None, :]
    return (keys, np.cos(phase), np.sin(phase), np.cos(2*phase), np.sin(2*phase),
            np.cos(side_phase), np.sin(side_phase))

# ===== 実験データ =====
@dataclass
class Experiment:
    name: str
    phi_theta: tuple
    initial_cr: np.ndarray          # gamma_cr, beta_cr（offsetはStage 1で決定）
    mas_rate: float
    z_exp: np.ndarray
    exp_data: tuple                  # conj(Z_exp).real, conj(Z_exp).imag, norm
    mas: tuple                       # sin(theta_m), sin(2theta_m), const_value

def data_path(value):
    """このファイルが存在しているフォルダを指定"""
    return Path(__file__).resolve().parent / Path(value)

def load_exp_complex_matrix(amp_csv, phase_csv, row_start, col_start):
    """CSVから複素行列を作成"""
    expected = (CSV_NROWS, CSV_NCOLS)
    region = np.s_[row_start:row_start+CSV_NROWS, col_start:col_start+CSV_NCOLS]
    amp, phase = (np.genfromtxt(path, delimiter=",", dtype=float)[region] for path in (amp_csv, phase_csv))
    if amp.shape != expected or phase.shape != expected:
        raise ValueError(f"CSV matrix shape must be {expected}; amp={amp.shape}, phase={phase.shape}")
    return (amp*np.exp(1j*phase)).T.copy()  # 位相CSVはラジアン

def prepare_exp_terms(z_exp):
    """複素共役を返す"""
    z = np.conj(z_exp)
    return np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag), float(np.linalg.norm(z_exp))

def prepare_states():
    """初期設定の読み込み"""
    states = []
    for i, cfg in enumerate(EXPERIMENTS):
        # 実験ID・実験名の取得
        exp_id = cfg.get("id", str(i+1))
        name = cfg.get("name", f"experiment_{exp_id}")

        # CSVファイルのパスと読み込み開始位置
        amp = data_path(cfg.get("amp_csv", f"SB{SIDEBAND_ORDER}_intensity_{exp_id}.csv"))
        phase = data_path(cfg.get("phase_csv", f"SB{SIDEBAND_ORDER}_phase_{exp_id}.csv"))
        row = int(cfg.get("csv_row_start", CSV_ROW_START))
        col = int(cfg.get("csv_col_start", CSV_COL_START))

        # 実験データの読み込みと共役行列の生成
        z = load_exp_complex_matrix(amp, phase, row, col)
        data = prepare_exp_terms(z)
        if not np.isfinite(data[2]) or data[2] <= 0.0:
            raise ValueError(f"{name}: experimental matrix has invalid or zero norm.")

        # 初期角度の取得とCRオイラー角への変換
        phi_theta = tuple(map(float, cfg["phi_theta"]))
        initial_cr = np.array(phi_theta_to_gamma_beta(*phi_theta))

        # MAS回転数と計算用定数の取得
        mas_rate = float(cfg.get("mas_rate_hz", DEFAULT_MAS_RATE))
        scale = float(cfg.get("const_scale", DEFAULT_CONST_SCALE))
        if not math.isfinite(mas_rate) or mas_rate <= 0.0:
            raise ValueError(f"{name}: mas_rate_hz must be positive and finite.")
        mas = (*MAS_ANGLE, scale*math.sqrt(2.0/3.0)/mas_rate)

        # 実験データをExperimentに格納し、リストに追加
        states.append(Experiment(
            name=str(name),
            phi_theta=phi_theta,
            initial_cr=initial_cr,
            mas_rate=mas_rate,
            z_exp=z,       #元の複素強度
            exp_data=data, #共役およびノルム
            mas=mas
        ))
    return states

# ===== 共通候補評価・Stage 1 =====
@dataclass
class Candidate:
    pc: np.ndarray                  # (3,) : alpha_pc, beta_pc, gamma_pc
    cr: np.ndarray                  # (実験数,3) : gamma_cr, beta_cr, gamma_offset
    similarities: np.ndarray        # 実験ごとの最大類似度
    similarity: float               # 重み
    n_iterations: int = 0
    phase_corrections: Optional[np.ndarray] = None

def evaluate_grid(exp, pc_trig, axes):
    """各PC候補に対して、それぞれ最大の類似度とその時のCR角を返す。
       理解するにはNumbaのsearch_kernelをたどる"""
    g, b, offset = axes #要素を分解
    batch = gamma_offset_arrays(offset)
    corr, off = search_kernel(pc_trig, angle_trig(g), angle_trig(b),
                          batch, exp.exp_data, CSA, exp.mas, INTEGRATION, TIE_EPS)
    corr, off = corr.reshape(len(pc_trig), -1), off.reshape(len(pc_trig), -1) #PC,CRについて一列に並んでいたものをPC角の候補数行の行列に並び変え
    idx, rows = np.argmax(corr, axis=1), np.arange(len(pc_trig)) #各PC候補の最大値を求める
    cr = np.column_stack((g[idx//len(b)], b[idx%len(b)], off[rows, idx])) #番号をCR角に戻す
    return corr[rows, idx], cr

def evaluate_experiments(states, triplets, cr_axes):
    """全実験の平均類似度を求め、最も高くなるPC角、およびその時の類似度とCR角の情報を取得"""
    pc_trig = make_orientation(triplets) #PC角の候補から三角関数を計算
    results = [evaluate_grid(exp, pc_trig, axes) for exp, axes in zip(states, cr_axes)] #全PC候補について最適類似度、その時のローター初期位相およびCR角を保存
    similarities = np.stack([x[0] for x in results])
    combined = np.mean(similarities, axis=0) #全実験の平均類似度算出
    pc = triplets
    idx = int(np.lexsort((pc[:, 2], pc[:, 1], pc[:, 0], -combined))[0]) # 全実験の平均類似度が一番大きいものを取得。同点ならalpha→beta→gammaの昇順。
    cr = normalize_angles([x[1][idx] for x in results])
    return Candidate(pc[idx], cr, similarities[:, idx], float(combined[idx])) #順に最適PC角、最適CR角、各実験の類似度、平均類似度

def run_stage1(states):
    """CR角を固定し、PC角についての大規模探索を行う(stage1)"""
    print("\n[Stage 1] comprehensive search (only once!)")
    triplets, raw_count = stage1_pc_triplets()
    print(f"  PC orientations: raw={raw_count:,} -> unique={len(triplets):,}")
    offsets = coarse_grid(PC_COARSE["gamma_offset"])
    axes = [(e.initial_cr[:1], e.initial_cr[1:], offsets) for e in states]
    best = evaluate_experiments(states, triplets, axes)
    print(f"  best combined similarity = {best.similarity:.12f}")
    return best

# ===== Adaptive local search =====
@dataclass
class AdaptiveState:
    half: np.ndarray
    step: np.ndarray
    min_half: np.ndarray
    min_step: np.ndarray
    shrink: float
    central_streak: int = 0
    stable_streak: int = 0
    last_shrunk: bool = False

    @classmethod
    def from_config(cls, cfg):
        """最初に設定した探索条件を格納"""
        return cls(*(np.array(cfg[k], dtype=float) for k in ("half", "step", "min_half", "min_step")), float(cfg["shrink"]))

    def grids(self, values):
        """最小刻み幅に達した変数だけ中心をその整数倍にし、各軸の局所グリッドを作る。(キリ良くするため)"""
        centers = normalize_angles([round(v/m)*m if s <= m+EPS else float(v)
                                    for v, s, m in zip(values, self.step, self.min_step)])
        grids = []
        for i, (c, h, s) in enumerate(zip(centers, self.half, self.step)):
            raw = np.arange(c-h, c+h+EPS, s) if h > 0 else np.array([c])
            if i == 1:  # βの場合は0~180
                grid = raw[(raw >= -EPS) & (raw <= 180.0+EPS)]
            else:  # 周期角α、γの場合は0~360
                seen = {}
                for x in raw:
                    value = float(x) % 360.0
                    seen.setdefault(round(value, 12), value)
                grid = np.asarray(list(seen.values()))
            grids.append(grid)
        return tuple(grids)

    def update(self, deltas):
        """中央に連続して入れば縮小。最小解像度では連続安定回数で収束判定(True/Falseと中心値を返す)。"""
        moves = np.abs(deltas)
        central = bool(np.all(moves <= CENTRAL_FRACTION*self.half+EPS)) #変数の移動量が探索半幅の指定割合以内かを判定
        at_min = np.all(self.half <= self.min_half+EPS) and np.all(self.step <= self.min_step+EPS) #変数の移動量と探索半幅すべてが最小値に達しているかを判定
        self.last_shrunk = False
        if at_min: #半幅と移動量が全て最小値に達している場合(最小解像度)、収束判定
            stable = np.all(moves <= FINAL_MOVE_STEPS*self.step+EPS)
            self.stable_streak = self.stable_streak+1 if stable else 0 #安定していれば1を加算
            return central, self.stable_streak >= FINAL_STABLE_REQUIRED_COUNT #Falseの場合は次回のupdateに続く
        self.central_streak = self.central_streak+1 if central else 0
        if self.central_streak >= CENTRAL_REQUIRED_COUNT: #中央指定領域内に指定回数以上最適角度が現れた場合
            self.half = np.maximum(self.min_half, self.half*self.shrink)
            self.step = np.maximum(self.min_step, self.step*self.shrink)
            self.central_streak, self.last_shrunk = 0, True
        return central, False

def adaptive_pc_search(states, seed, search):
    """CRを固定して全実験共通のPCを探索、次回の探索条件を更新"""
    triplets = np.column_stack(
        [a.ravel() for a in np.meshgrid(*search.grids(seed.pc), indexing="ij")]) #PC角候補全通りからなる3列の箱を作る
    best = evaluate_experiments(states, triplets, [cr.reshape(3, 1) for cr in seed.cr]) #全PC候補から最適な候補を格納
    delta = angle_delta(best.pc, seed.pc) #PC角の移動量を計算
    central, done = search.update(delta)
    return best, delta, central, done

def adaptive_cr_search(states, seed, search):
    """PCを固定して各実験のCRとoffsetを独立に探索。縮小は全実験の最大移動量で判定。"""
    best = evaluate_experiments(states, seed.pc[None, :], [search.grids(cr) for cr in seed.cr]) #全CR候補から最適な候補を格納
    delta = angle_delta(best.cr, seed.cr)
    central, done = search.update(np.max(np.abs(delta), axis=0)) #全実験の中で最も大きいCR角の移動量を返す
    return best, delta, central, done

def fmt_tuple(values, digits=4):
    return "(" + ", ".join(f"{float(x):.{digits}f}" for x in values) + ")"

def adaptive_state_text(state, central):
    """探索状況を表示"""
    return (f"half={fmt_tuple(state.half)}, step={fmt_tuple(state.step)}, "
            f"central={central}, central_streak={state.central_streak}/{CENTRAL_REQUIRED_COUNT}, "
            f"shrunk={state.last_shrunk}, stable_streak={state.stable_streak}/{FINAL_STABLE_REQUIRED_COUNT}")

def calculate_phase_corrections(states, best):
    """各実験にかける0次の位相補正を計算"""
    pc_trig = make_orientation(best.pc[None, :])[0]
    corrections = []
    for exp, (g, b, offset) in zip(states, best.cr):
        z_sim = build_simulation_matrix(pc_trig,
            tuple(angle_trig([g])[0]), tuple(angle_trig([b])[0]),
            gamma_offset_arrays([offset]), CSA, exp.mas, INTEGRATION)
        corrections.append(np.angle(np.vdot(exp.z_exp, z_sim), deg=True))
    return np.asarray(corrections)

def search_best(states):
    """stage1~最終探索までを実行"""
    best = run_stage1(states) #stage1実行
    pc_state, cr_state = AdaptiveState.from_config(PC_SEARCH), AdaptiveState.from_config(CR_SEARCH)
    for cycle in range(1, MAX_ADAPTIVE_CYCLES+1): #PCとCRの繰り返し探索
        print(f"\n[Adaptive cycle {cycle}/{MAX_ADAPTIVE_CYCLES}]")
        best, delta, central, pc_done = adaptive_pc_search(states, best, pc_state)
        print(f"  PC : combined={best.similarity:.12f}, move={fmt_tuple(delta)} deg, {adaptive_state_text(pc_state, central)}")
        best, delta, central, cr_done = adaptive_cr_search(states, best, cr_state)
        print(f"  CR : combined={best.similarity:.12f}, max_move={fmt_tuple(np.max(np.abs(delta), axis=0))} deg, {adaptive_state_text(cr_state, central)}")
        if cycle >= MIN_ADAPTIVE_CYCLES and pc_done and cr_done: #収束したら中断
            print("  All adaptive angle blocks converged at the minimum resolution.")
            break
    best.n_iterations = cycle #実行したサイクル数
    best.phase_corrections = calculate_phase_corrections(states, best)
    return best

def result_text(result, states):
    """結果をまとめて表示"""
    lines = ["=== Final best result ===", f"Fitted PC Euler      = {fmt_tuple(result.pc, 6)} deg", "",
             f"Fixed CSA: eta={ETA:.6f}, zeta={ZETA:.6f} ppm",
             f"combined similarity = {result.similarity:.12f}", f"adaptive cycles = {result.n_iterations}"]
    for exp, cr, similarity, phase in zip(states, result.cr, result.similarities, result.phase_corrections):
        g, b, offset = cr
        phi_theta = gamma_beta_to_phi_theta(g, b)
        lines.append(f"  {exp.name}: similarity={similarity:.12f}, (phi,theta)={fmt_tuple(phi_theta, 6)} deg, "
                     f"CR Euler=(alpha,beta,gamma)={fmt_tuple((0.0, b, g), 6)} deg, "
                     f"gamma_offset={offset:.6f} deg, phase correction={phase:.6f} deg")
    return "\n".join(lines)

def main():
    if not 0.0 <= ETA <= 1.0:
        raise ValueError(f"ETA must satisfy 0 <= ETA <= 1; got {ETA}.")
    set_num_threads(NUMBA_NUM_THREADS)
    print(" Multi-experiment NMR orientation search (～￣▽￣)～")
    print("Euler convention: active ZYZ, R=Rz(alpha)@Ry(beta)@Rz(gamma), action order gamma->beta->alpha")
    states = prepare_states()
    for exp in states:
        print(f"  {exp.name}: initial (phi,theta)={fmt_tuple(exp.phi_theta, 3)} deg, MAS={exp.mas_rate:.1f} Hz")
    result = search_best(states)
    output = result_text(result, states)
    print("\n" + output)
    path = data_path(RESULT_TXT)
    path.write_text(output+"\n", encoding="utf-8")
    print(f"\nResult TXT saved: {path}")

if __name__ == "__main__":
    main()
