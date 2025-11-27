import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 計算ロジック関数群 (元のクラスメソッドを移植)
# ==========================================

def calculate_effective_load(freq, z_ant, l_pre, c_pre):
    """プレフィルタ (Tuner -> [C || (L+Ant)]) 越しのインピーダンス計算"""
    w = 2 * np.pi * freq
    z_l = 1j * w * l_pre
    z_series = z_ant + z_l
    y_series = 1.0 / z_series
    y_c = 1j * w * c_pre
    z_seen = 1.0 / (y_series + y_c)
    return z_seen

def solve_tuner_stress(freq, c_val, l_val, power, z_load_effective, t_type):
    """L型チューナのストレス計算"""
    w = 2 * np.pi * freq
    # 入力電圧 (50Ω系)
    v_in_rms = np.sqrt(power * 50.0)
    v1 = v_in_rms + 0j
    
    stress = {}
    v_out_complex = 0j
    
    if t_type == "CL":
        # 構成: Source || C -> Series L -> Load
        v_c = v1
        i_c = v_c * (1j * w * c_val)
        
        # 整合時、入力電流 Isource = Vin / 50
        i_source = v1 / 50.0
        i_l = i_source - i_c
        
        v_l_drop = i_l * (1j * w * l_val)
        v2 = v1 - v_l_drop
        v_out_complex = v2
        
        stress = {
            "v_c": np.abs(v_c) * np.sqrt(2),
            "i_c": np.abs(i_c),
            "v_l": np.abs(v_l_drop) * np.sqrt(2),
            "i_l": np.abs(i_l)
        }
        
    else: # "LC"
        # 構成: Source -> Series L -> Node -> Parallel C || Load
        i_l = v1 / 50.0 
        
        v_l_drop = i_l * (1j * w * l_val)
        v2 = v1 - v_l_drop 
        v_out_complex = v2
        
        i_c = v2 * (1j * w * c_val)
        
        stress = {
            "v_c": np.abs(v2) * np.sqrt(2),
            "i_c": np.abs(i_c),
            "v_l": np.abs(v_l_drop) * np.sqrt(2),
            "i_l": np.abs(i_l)
        }
        
    return stress, v_out_complex

def solve_filter_stress(freq, v_in_complex, l_pre, c_pre, z_ant):
    """プレフィルタストレス (並列C -> 直列L)"""
    w = 2 * np.pi * freq
    
    # Pre C (Shunt at input)
    v_c_pre = v_in_complex
    i_c_pre = v_c_pre * (1j * w * c_pre)
    
    # Pre L (Series to Ant)
    z_l = 1j * w * l_pre
    z_branch = z_ant + z_l
    
    # TunerOutから流れ出す電流
    i_l_pre = v_in_complex / z_branch
    v_l_pre_drop = i_l_pre * z_l
    
    stress = {
        "v_c": np.abs(v_c_pre) * np.sqrt(2),
        "i_c": np.abs(i_c_pre),
        "v_l": np.abs(v_l_pre_drop) * np.sqrt(2),
        "i_l": np.abs(i_l_pre)
    }
    return stress

def draw_smith_chart(ax):
    """スミスチャートのグリッド描画"""
    theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color='black', linewidth=1.5)
    for r in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cx, rad = r/(r+1), 1/(r+1)
        ax.plot(cx + rad*np.cos(theta), rad*np.sin(theta), 'grey', ls=':', lw=0.5)
    for x in [0.2, 0.5, 1.0, 2.0, 5.0]:
        cx, cy, rad = 1, 1/x, 1/x
        u = cx + rad*np.cos(theta)
        v = cy + rad*np.sin(theta)
        mask = (u**2 + v**2 <= 1.001)
        ax.plot(u[mask], v[mask], 'grey', ls=':', lw=0.5)
        cy_neg = -1/x
        v_neg = cy_neg + rad*np.sin(theta)
        mask_neg = (u**2 + v_neg**2 <= 1.001)
        ax.plot(u[mask_neg], v_neg[mask_neg], 'grey', ls=':', lw=0.5)
    ax.plot([-1, 1], [0, 0], 'grey', ls=':', lw=0.5)
    ax.set_aspect('equal')
    ax.axis('off')

# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="L型チューナ シミュレータ", layout="wide")

st.title("L型チューナ(CL/LC切替) + プレフィルタ シミュレータ")

# --- サイドバー：入力エリア ---
with st.sidebar:
    st.header("設定パネル")
    
    with st.expander("1. 入出力条件", expanded=True):
        f_mhz = st.number_input("周波数 (MHz)", value=40.68, step=0.01, format="%.2f")
        p_watt = st.number_input("入力電力 (W)", value=1000.0, step=10.0)
        load_r = st.number_input("アンテナ R (Ω)", value=3.0, step=0.1)
        load_x = st.number_input("アンテナ X (Ω)", value=-3.0, step=0.1)

    with st.expander("2. プレフィルタ設定", expanded=True):
        use_filter = st.checkbox("プレフィルタを挿入する", value=False)
        if use_filter:
            st.caption("構成: Tuner -> [C || (L+Ant)] (GND)")
            pf_c_val = st.number_input("C (並列) (pF)", value=430.0, step=1.0)
            pf_l_val = st.number_input("L (直列) (uH)", value=0.03, step=0.01, format="%.3f")
        else:
            # 計算用にダミー値を設定（使用しない）
            pf_c_val = 430.0
            pf_l_val = 0.03

    with st.expander("3. チューナ設定 (L型整合)", expanded=True):
        tuner_type = st.radio("回路構成", ["CL", "LC"], index=0, 
                              captions=["並列C → 直列L", "直列L → 並列C"], horizontal=True)
        
        c_max_val = st.number_input("C 最大値 (pF)", value=300.0, step=10.0)
        l_max_val = st.number_input("L 最大値 (uH)", value=20.0, step=1.0)
        n_points = st.number_input("計算点数 (n)", value=30000, step=1000)

    # 計算ボタン
    calc_pressed = st.button("計算・描画", type="primary", use_container_width=True)

# --- メインエリア：計算と表示 ---

if calc_pressed:
    try:
        # 単位変換
        freq = f_mhz * 1e6
        w = 2 * np.pi * freq
        z_ant = load_r + 1j * load_x
        
        c_max = c_max_val * 1e-12
        l_max = l_max_val * 1e-6
        pf_c = pf_c_val * 1e-12
        pf_l = pf_l_val * 1e-6
        
        if use_filter:
            z_target = calculate_effective_load(freq, z_ant, pf_l, pf_c)
        else:
            z_target = z_ant

        # --- モンテカルロシミュレーション ---
        c_arr = np.random.uniform(0, c_max, int(n_points))
        l_arr = np.random.uniform(0, l_max, int(n_points))

        if tuner_type == "CL":
            # Source(50) -> Parallel C -> Series L -> Out
            y1 = (1.0/50.0) + 1j * w * c_arr
            z_out = (1.0/y1) + 1j * w * l_arr
        else: # LC
            # Source(50) -> Series L -> Parallel C -> Out
            z1 = 50.0 + 1j * w * l_arr
            y_out = (1.0/z1) + 1j * w * c_arr
            z_out = 1.0 / y_out
        
        z_matchable = np.conj(z_out)

        # --- 最適解探索 ---
        diff = np.abs(z_matchable - z_target)
        idx_best = np.argmin(diff)
        
        c_best, l_best = c_arr[idx_best], l_arr[idx_best]
        
        # 再探索 (Fine Search)
        n_fine = 2000
        c_fine = np.random.uniform(max(0, c_best*0.9), min(c_max, c_best*1.1), n_fine)
        l_fine = np.random.uniform(max(0, l_best*0.9), min(l_max, l_best*1.1), n_fine)
        
        if tuner_type == "CL":
            y1_f = (1.0/50.0) + 1j*w*c_fine
            z_match_f = np.conj((1.0/y1_f) + 1j*w*l_fine)
        else:
            z1_f = 50.0 + 1j*w*l_fine
            z_match_f = np.conj(1.0 / ((1.0/z1_f) + 1j*w*c_fine))
            
        diff_f = np.abs(z_match_f - z_target)
        idx_fine = np.argmin(diff_f)
        
        final_err = diff_f[idx_fine]
        c_final = c_fine[idx_fine]
        l_final = l_fine[idx_fine]
        
        is_matched = final_err < 2.0

        # --- レイアウト：結果とグラフ ---
        col1, col2 = st.columns([1, 1.2])

        with col1:
            st.subheader("解析結果")
            
            if is_matched:
                st.success(f"整合状態: 整合成功 (誤差: {final_err:.2f})")
                
                # チューナ結果
                st.markdown("#### チューナ設定値")
                m1, m2 = st.columns(2)
                m1.metric("決定値 C", f"{c_final*1e12:.1f} pF")
                m2.metric("決定値 L", f"{l_final*1e6:.2f} uH")
                
                # チューナストレス
                t_stress, v_out = solve_tuner_stress(freq, c_final, l_final, p_watt, z_target, tuner_type)
                
                st.markdown("#### Tuner 素子ストレス (Pk/RMS)")
                res_t = {
                    "Tun C": (t_stress['v_c'], t_stress['i_c']),
                    "Tun L": (t_stress['v_l'], t_stress['i_l'])
                }
                for k, (v, i) in res_t.items():
                    sc1, sc2 = st.columns(2)
                    sc1.metric(f"{k} 電圧", f"{v:.1f} V")
                    sc2.metric(f"{k} 電流", f"{i:.2f} A")

                # プレフィルタストレス
                if use_filter:
                    p_stress = solve_filter_stress(freq, v_out, pf_l, pf_c, z_ant)
                    st.markdown("#### Pre-Filter 素子ストレス (Pk/RMS)")
                    res_p = {
                        "Pre C": (p_stress['v_c'], p_stress['i_c']),
                        "Pre L": (p_stress['v_l'], p_stress['i_l'])
                    }
                    for k, (v, i) in res_p.items():
                        sc1, sc2 = st.columns(2)
                        sc1.metric(f"{k} 電圧", f"{v:.1f} V")
                        sc2.metric(f"{k} 電流", f"{i:.2f} A")
            else:
                st.error("整合状態: 範囲外")
                st.write("設定されたL, Cの範囲では整合点が見つかりませんでした。")

        with col2:
            st.subheader("スミスチャート")
            fig, ax = plt.subplots(figsize=(6, 6))
            draw_smith_chart(ax)
            
            # 整合可能範囲
            gamma = (z_matchable - 50.0) / (z_matchable + 50.0)
            ax.scatter(gamma.real, gamma.imag, s=1, color='blue', alpha=0.08, label='Matchable Range')
            
            # アンテナ
            gamma_ant = (z_ant - 50.0) / (z_ant + 50.0)
            ax.plot(gamma_ant.real, gamma_ant.imag, marker='*', markersize=18, color='red', markeredgecolor='black', label='Antenna', linestyle='None')
            
            # プレフィルタ込みのターゲット
            if use_filter and is_matched:
                gamma_tgt = (z_target - 50.0) / (z_target + 50.0)
                ax.plot(gamma_tgt.real, gamma_tgt.imag, marker='D', markersize=10, color='purple', markeredgecolor='black', label='Seen by Tuner', linestyle='None')
                ax.annotate("", xy=(gamma_tgt.real, gamma_tgt.imag), xytext=(gamma_ant.real, gamma_ant.imag),
                                 arrowprops=dict(arrowstyle="->", color="purple", lw=1.5))

            ax.plot(0, 0, 'ko', markersize=3)
            ax.set_title(f"L-Tuner ({tuner_type}) + Filter")
            ax.legend(loc='upper right', fontsize='small')
            st.pyplot(fig)

    except Exception as e:
        st.error(f"エラーが発生しました: {e}")
else:
    st.info("サイドバーで条件を設定し、「計算・描画」ボタンを押してください。")