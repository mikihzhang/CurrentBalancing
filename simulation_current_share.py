"""
Two-Channel TPS61288 Boost + UCC39002 Current Sharing Simulation
Corrected model with proper ADJ polarity and feedback dynamics
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================
# System Parameters
# ============================================
VIN = 3.7
VOUT_NOM = 12.0
IOUT_TOTAL = 3.0

# Initial mismatch: A is +1.25%, B is -1.25%
VOUT_A_INIT = 12.15
VOUT_B_INIT = 11.85

# Output impedance per channel
ROUT_A = 0.030
ROUT_B = 0.030

# UCC39002 Parameters
R_SHUNT = 0.005
CSA_GAIN = 100
GM_EA = 14e-3
R_EAO = 475
C_EAO = 47e-6
TAU = R_EAO * C_EAO
ADJ_CENTER = 1.25
ADJ_MIN, ADJ_MAX = 0.3, 2.5
ADJ_TO_VOUT_GAIN = 0.08  # 1V ADJ -> 8% VOUT change

# ============================================
# Simulation
# ============================================
DT = 1e-6
T_TOTAL = 0.10
N_STEPS = int(T_TOTAL / DT)

t = np.zeros(N_STEPS)
vout_a = np.zeros(N_STEPS)
vout_b = np.zeros(N_STEPS)
iout_a = np.zeros(N_STEPS)
iout_b = np.zeros(N_STEPS)
cso_a = np.zeros(N_STEPS)
cso_b = np.zeros(N_STEPS)
ls_bus = np.zeros(N_STEPS)
adj_a = np.zeros(N_STEPS)
adj_b = np.zeros(N_STEPS)
eao_a = np.zeros(N_STEPS)
eao_b = np.zeros(N_STEPS)
vload_arr = np.zeros(N_STEPS)

# State variables (these accumulate over time)
eao_a_state = ADJ_CENTER
eao_b_state = ADJ_CENTER
vout_a_adj = 0.0  # Adjustment from UCC39002 (volts)
vout_b_adj = 0.0

vout_a[0] = VOUT_A_INIT + vout_a_adj
vout_b[0] = VOUT_B_INIT + vout_b_adj
adj_a[0] = ADJ_CENTER
adj_b[0] = ADJ_CENTER
eao_a[0] = ADJ_CENTER
eao_b[0] = ADJ_CENTER

def load_current(t):
    if t < 0.04:
        return 0.3
    else:
        return IOUT_TOTAL

for k in range(N_STEPS):
    t[k] = k * DT
    iload = load_current(t[k])

    # Current VOUT including accumulated adjustments
    va = VOUT_A_INIT + vout_a_adj
    vb = VOUT_B_INIT + vout_b_adj
    vout_a[k] = va
    vout_b[k] = vb

    # Solve load voltage (Norton equivalent)
    gn = 1/ROUT_A + 1/ROUT_B
    in_ = va/ROUT_A + vb/ROUT_B
    vload = VOUT_NOM
    for _ in range(30):
        rl = max(vload / iload, 1e-6)
        vn = in_ / (gn + 1.0/rl)
        if abs(vn - vload) < 1e-9:
            break
        vload = vn
    vload_arr[k] = vload

    # Branch currents
    ia = max((va - vload) / ROUT_A, 0.0)
    ib = max((vb - vload) / ROUT_B, 0.0)
    iout_a[k] = ia
    iout_b[k] = ib

    # Current sense
    cso_a[k] = ia * R_SHUNT * CSA_GAIN
    cso_b[k] = ib * R_SHUNT * CSA_GAIN

    # LS bus: highest CSO = master
    ls_bus[k] = max(cso_a[k], cso_b[k])

    # Error amp integrator
    # err > 0: my current TOO LOW, need to INCREASE VOUT
    # err < 0: my current TOO HIGH, need to DECREASE VOUT
    err_a = ls_bus[k] - cso_a[k]
    err_b = ls_bus[k] - cso_b[k]

    deao_a = err_a * GM_EA * R_EAO * DT / TAU
    deao_b = err_b * GM_EA * R_EAO * DT / TAU
    eao_a_state += deao_a
    eao_b_state += deao_b

    eao_a[k] = eao_a_state
    eao_b[k] = eao_b_state

    # ADJ: EAO above center -> need more VOUT -> ADJ above center
    adj_raw_a = ADJ_CENTER + (eao_a_state - ADJ_CENTER)
    adj_raw_b = ADJ_CENTER + (eao_b_state - ADJ_CENTER)
    adj_a[k] = np.clip(adj_raw_a, ADJ_MIN, ADJ_MAX)
    adj_b[k] = np.clip(adj_raw_b, ADJ_MIN, ADJ_MAX)

    # ADJ -> VOUT adjustment
    vout_a_adj = (adj_a[k] - ADJ_CENTER) * ADJ_TO_VOUT_GAIN * VOUT_NOM
    vout_b_adj = (adj_b[k] - ADJ_CENTER) * ADJ_TO_VOUT_GAIN * VOUT_NOM

# ============================================
# Results
# ============================================
t_ms = t * 1000
itotal = iout_a + iout_b
error_pct = np.abs(iout_a - iout_b) / (itotal + 1e-9) * 100

idx_light = int(0.038 / DT)
idx_heavy = -1  # last sample

print("=" * 60)
print("TPS61288 + UCC39002 Current Sharing Simulation")
print("=" * 60)
print(f"\n[Initial State]")
print(f"  VOUT_A(init) = {VOUT_A_INIT:.3f}V, VOUT_B(init) = {VOUT_B_INIT:.3f}V")
print(f"  Mismatch = {abs(VOUT_A_INIT-VOUT_B_INIT)*100/VOUT_NOM:.2f}%")
print(f"\n[Light Load (300mA) at t=38ms]")
print(f"  VOUT_A = {vout_a[idx_light]:.4f}V, I_A = {iout_a[idx_light]*1000:.1f}mA")
print(f"  VOUT_B = {vout_b[idx_light]:.4f}V, I_B = {iout_b[idx_light]*1000:.1f}mA")
print(f"  VLOAD  = {vload_arr[idx_light]:.4f}V, Error = {error_pct[idx_light]:.3f}%")
print(f"  CSO_A = {cso_a[idx_light]*1000:.2f}mV, CSO_B = {cso_b[idx_light]*1000:.2f}mV")
print(f"  ADJ_A = {adj_a[idx_light]:.4f}V, ADJ_B = {adj_b[idx_light]:.4f}V")
print(f"\n[Full Load (3A) Final State]")
print(f"  VOUT_A = {vout_a[idx_heavy]:.4f}V, I_A = {iout_a[idx_heavy]:.3f}A")
print(f"  VOUT_B = {vout_b[idx_heavy]:.4f}V, I_B = {iout_b[idx_heavy]:.3f}A")
print(f"  VLOAD  = {vload_arr[idx_heavy]:.4f}V, Error = {error_pct[idx_heavy]:.3f}%")
print(f"  CSO_A = {cso_a[idx_heavy]*1000:.2f}mV, CSO_B = {cso_b[idx_heavy]*1000:.2f}mV")
print(f"  ADJ_A = {adj_a[idx_heavy]:.4f}V, ADJ_B = {adj_b[idx_heavy]:.4f}V")

# ============================================
# Plots
# ============================================
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('Two-Channel TPS61288 + UCC39002 Current Sharing (3.7V->12V)', fontsize=14, fontweight='bold')

ax = axes[0, 0]
ax.plot(t_ms, iout_a, 'b', lw=1.2, label='Iout_A')
ax.plot(t_ms, iout_b, 'r', lw=1.2, label='Iout_B')
ax.plot(t_ms, itotal, 'k--', lw=0.8, label='Iout_Total')
ax.set_ylabel('Current (A)'); ax.set_xlabel('Time (ms)')
ax.set_title('Channel Output Currents')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(t_ms, error_pct, 'darkorange', lw=1.5)
ax.set_ylabel('Share Error (%)'); ax.set_xlabel('Time (ms)')
ax.set_title(f'Current Share Error (Final: {error_pct[idx_heavy]:.3f}%)')
ax.grid(True, alpha=0.3)
ax.axhline(1.0, color='g', ls='--', alpha=0.5, label='1% target')
ax.legend()

ax = axes[1, 0]
ax.plot(t_ms, vout_a, 'b', lw=1.0, label='Vout_A')
ax.plot(t_ms, vout_b, 'r', lw=1.0, label='Vout_B')
ax.plot(t_ms, vload_arr, 'k', lw=1.5, label='V_Load')
ax.axhline(12.0, color='gray', ls=':', alpha=0.5, label='12V target')
ax.set_ylabel('Voltage (V)'); ax.set_xlabel('Time (ms)')
ax.set_title('Output Voltage Regulation')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(t_ms, cso_a*1e3, 'b', lw=0.8, alpha=0.7, label='CSO_A')
ax.plot(t_ms, cso_b*1e3, 'r', lw=0.8, alpha=0.7, label='CSO_B')
ax.plot(t_ms, ls_bus*1e3, 'k', lw=1.5, label='LS Bus')
ax.set_ylabel('Voltage (mV)'); ax.set_xlabel('Time (ms)')
ax.set_title('Current Sense & LS Bus')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[2, 0]
ax.plot(t_ms, adj_a, 'b', lw=1.0, label='ADJ_A')
ax.plot(t_ms, adj_b, 'r', lw=1.0, label='ADJ_B')
ax.axhline(ADJ_CENTER, color='gray', ls=':', alpha=0.7)
ax.set_ylabel('ADJ (V)'); ax.set_xlabel('Time (ms)')
ax.set_title('ADJ Adjustment Signals')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[2, 1]
ax.plot(t_ms, eao_a, 'b', lw=1.0, label='EAO_A')
ax.plot(t_ms, eao_b, 'r', lw=1.0, label='EAO_B')
ax.axhline(ADJ_CENTER, color='gray', ls=':', alpha=0.7)
ax.set_ylabel('EAO (V)'); ax.set_xlabel('Time (ms)')
ax.set_title('Error Amplifier Outputs')
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('D:/CursorArea/CurrentBalancing/simulation_result.png', dpi=150)
print(f"\nPlot saved: D:/CursorArea/CurrentBalancing/simulation_result.png")
print("=" * 60)
