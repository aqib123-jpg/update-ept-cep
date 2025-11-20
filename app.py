import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PowerSys: Line Parameter Analyst",
    page_icon="⚡",
    layout="wide"
)

with st.sidebar:
    st.header("ℹ️ Project Info")
    st.info(
        "**EPT CEP Submission**\n\n"
        "**Authors:**\n"
        "- EE 22 150\n"
        "- EE 22 149\n"
        "- EE 22 167\n"
        "- EE 22 166"
    )
    st.markdown("---")

# --- CONSTANTS ---
PERMITTIVITY_0 = 8.854e-12  # F/m

# Database of conductors (Resistance Ohm/m, GMR m)
CONDUCTOR_DB = {
    "Drake":    {"r": 0.0000232, "gmr": 0.01137},
    "Pheasant": {"r": 0.0000290, "gmr": 0.0142},
    "Rook":     {"r": 0.0000203, "gmr": 0.00997},
    "Dove":     {"r": 0.0000195, "gmr": 0.00957}
}

# --- CLASS BASED LOGIC (OOP) ---
class TransmissionLine:
    def __init__(self, conductor_name, length_km, voltage_kv, freq):
        self.cond_data = CONDUCTOR_DB[conductor_name]
        self.length = length_km * 1000  # Convert to meters
        self.v_line = voltage_kv * 1000 # Convert to Volts
        self.freq = freq
        self.omega = 2 * np.pi * freq
        
    def get_distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def calculate_bundle_GMR(self, n, d, is_capacitive=False):
        """
        Calculates Geometric Mean Radius for Inductance (Ds) or Capacitance (Dsc)
        for a SINGLE bundle.
        """
        r_strand = self.cond_data['gmr']
        
        # Friend's logic: Uses r' (0.7788*r) for L, uses r for C
        base_r = r_strand * 0.7788 if not is_capacitive else r_strand
        
        if n <= 1:
            return base_r
        
        if n == 2:
            val = math.sqrt(base_r * d)
        elif n == 3:
            val = (base_r * (d**2))**(1/3)
        elif n == 4:
            val = 1.09 * (base_r * (d**3))**(1/4)
        else:
            val = (base_r * (d**(n-1)))**(1/n)
            
        return val

    def calculate_double_circuit_params(self, coords, Ds_bundle, Dsc_bundle):
        """
        Calculates Equivalent GMD and GMR for Double Circuit.
        coords: {'a':(x,y), 'b':(x,y), 'c':(x,y), 'a_p':(x,y), ...}
        """
        # Unpack coordinates
        a, b, c = coords['a'], coords['b'], coords['c']
        ap, bp, cp = coords['a_p'], coords['b_p'], coords['c_p']

        # 1. Calculate Mutual GMDs (Geometric Mean of 4 distances)
        # D_AB_eq = (Dab * Dab' * Da'b * Da'b')^1/4
        def get_mutual_gmd_4(p1, p1_prime, p2, p2_prime):
            d1 = self.get_distance(p1, p2)
            d2 = self.get_distance(p1, p2_prime)
            d3 = self.get_distance(p1_prime, p2)
            d4 = self.get_distance(p1_prime, p2_prime)
            return (d1 * d2 * d3 * d4) ** 0.25

        D_AB_eq = get_mutual_gmd_4(a, ap, b, bp)
        D_BC_eq = get_mutual_gmd_4(b, bp, c, cp)
        D_CA_eq = get_mutual_gmd_4(c, cp, a, ap)

        GMD_total = (D_AB_eq * D_BC_eq * D_CA_eq) ** (1/3)

        # 2. Calculate Self GMRs (Equivalent GMR per phase)
        # Ds_A_eq = sqrt(Ds_bundle * Distance_AA')
        Ds_A_eq = math.sqrt(Ds_bundle * self.get_distance(a, ap))
        Ds_B_eq = math.sqrt(Ds_bundle * self.get_distance(b, bp))
        Ds_C_eq = math.sqrt(Ds_bundle * self.get_distance(c, cp))
        
        GMR_L_total = (Ds_A_eq * Ds_B_eq * Ds_C_eq) ** (1/3)

        # 3. Calculate Capacitive Self GMRs
        Dsc_A_eq = math.sqrt(Dsc_bundle * self.get_distance(a, ap))
        Dsc_B_eq = math.sqrt(Dsc_bundle * self.get_distance(b, bp))
        Dsc_C_eq = math.sqrt(Dsc_bundle * self.get_distance(c, cp))

        GMR_C_total = (Dsc_A_eq * Dsc_B_eq * Dsc_C_eq) ** (1/3)

        return GMD_total, GMR_L_total, GMR_C_total

    def get_equivalent_spacing_single(self, phase_type, spacing_cfg):
        # Standard Single Circuit Logic
        if phase_type == "Single Phase":
            return spacing_cfg['d_ab']
        
        if spacing_cfg['type'] == "Symmetrical":
            return spacing_cfg['d_ab']
        else:
            d1 = spacing_cfg['d_ab']
            d2 = spacing_cfg['d_bc']
            if spacing_cfg['geom'] == "Triangular":
                d3 = spacing_cfg['d_ca']
                return (d1 * d2 * d3)**(1/3)
            else: 
                return d1 * (2**(1/3))

    def solve_circuit(self, L_per_m, C_per_m, P_load, pf, is_double_circuit=False):
        # 1. Impedance & Admittance
        # Resistance is halved if double circuit (parallel paths)
        r_factor = 0.5 if is_double_circuit else 1.0
        R_total = (self.cond_data['r'] * r_factor) * self.length
        
        XL_total = self.omega * L_per_m * self.length
        
        Z = R_total + 1j * XL_total
        Y = 1j * self.omega * C_per_m * self.length
        
        # 2. Receiving End Phasors
        V_r_phase = self.v_line / np.sqrt(3)
        
        I_mag = P_load / (np.sqrt(3) * self.v_line * pf)
        angle = -np.arccos(pf) # Lagging
        I_r_phase = I_mag * np.exp(1j * angle)
        
        # 3. ABCD Parameters (Nominal Pi Model)
        A = 1 + (Y * Z / 2)
        B = Z + (Y * (Z**2) / 4)
        
        # 4. Sending End
        V_s_phase = A * V_r_phase + B * I_r_phase
        I_s_phase = (V_r_phase * Y * (1 + (Y*Z)/4)) + (A * I_r_phase)
        
        # 5. Performance
        V_s_ll_mag = np.abs(V_s_phase) * np.sqrt(3)
        I_s_mag = np.abs(I_s_phase)
        
        phi_s = np.angle(V_s_phase) - np.angle(I_s_phase)
        P_send = np.sqrt(3) * V_s_ll_mag * I_s_mag * np.cos(phi_s)
        
        eff = (P_load / P_send) * 100 if P_send > 0 else 0
        reg = ((np.abs(V_s_phase) - np.abs(V_r_phase)) / np.abs(V_r_phase)) * 100
        
        return {
            "L": L_per_m, "C": C_per_m,
            "Vs": V_s_ll_mag, "Is": I_s_mag,
            "Eff": eff, "VR": reg,
            "XL": self.omega * L_per_m,
            "XC": 1/(self.omega * C_per_m) if C_per_m > 0 else 0
        }

# --- VISUALIZATION ---
def plot_geometry(n_sub, d_sub, circuit_type, coords, phase_labels):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_facecolor('#f8f9fa')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='#adb5bd')
    
    # Draw Conductors based on coordinates
    for key, (cx, cy) in coords.items():
        label = phase_labels.get(key, key)
        
        # Label
        ax.text(cx, cy + d_sub*1.5 + 0.5, label, ha='center', weight='bold')

        # Draw Bundle
        if n_sub == 1:
            color = 'firebrick' if 'p' not in key else 'royalblue'
            ax.scatter(cx, cy, s=100, c=color, zorder=3)
        else:
            # Grid logic for bundle
            cols = int(np.ceil(np.sqrt(n_sub)))
            rows = int(np.ceil(n_sub / cols))
            start_x = cx - ((cols-1) * d_sub)/2
            start_y = cy - ((rows-1) * d_sub)/2
            
            count = 0
            for r in range(rows):
                for c in range(cols):
                    if count < n_sub:
                        px = start_x + c*d_sub
                        py = start_y + r*d_sub
                        color = 'navy' if 'p' in key else 'darkgreen'
                        ax.scatter(px, py, s=40, c=color, zorder=3)
                        count += 1
            
            # Bounding box
            rect = patches.Rectangle(
                (start_x - d_sub/2, start_y - d_sub/2),
                cols*d_sub, rows*d_sub,
                linewidth=0.8, edgecolor='gray', facecolor='none', linestyle=':'
            )
            ax.add_patch(rect)

    ax.set_aspect('equal')
    ax.set_xlabel("Horizontal Distance (m)")
    ax.set_ylabel("Height (m)")
    ax.set_title(f"Conductor Arrangement: {circuit_type}")
    return fig

# --- MAIN UI LAYOUT ---

st.markdown("## ⚡ PowerSys: Transmission Line Analyst")
st.markdown("---")

# 1. INPUTS
with st.container():
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.subheader("🛠️ Physical Props")
        cond_type = st.selectbox("Conductor Model", list(CONDUCTOR_DB.keys()))
        line_len = st.number_input("Length (km)", 1.0, 1000.0, 100.0)
        
    with c2:
        st.subheader("🔌 Electrical Load")
        v_sys = st.number_input("System Voltage (kV)", 11.0, 765.0, 110.0)
        p_load = st.number_input("Load Power (MW)", 1.0, 2000.0, 100.0) * 1e6
        pf = st.number_input("Power Factor", 0.1, 1.0, 0.95)
        freq = st.radio("Freq (Hz)", [50, 60], horizontal=True)
        
    with c3:
        st.subheader("🧶 Bundling")
        is_bundled = st.toggle("Enable Bundling", value=True)
        if is_bundled:
            n_strands = st.slider("Sub-conductors", 2, 4, 4)
            d_bundle = st.number_input("Bundle Spacing (m)", 0.1, 1.0, 0.4)
        else:
            n_strands = 1
            d_bundle = 0.0

# 2. GEOMETRY CONFIG
with st.expander("📐 Tower Geometry Configuration", expanded=True):
    
    # Circuit Selection
    circuit_mode = st.radio("Circuit Configuration", ["Single Circuit", "Double Circuit"], horizontal=True)
    
    coords = {} # To store x,y of phases
    phase_labels = {}
    final_Ds = 0
    final_Dsc = 0
    final_Deq = 0
    
    # MODEL INIT
    model = TransmissionLine(cond_type, line_len, v_sys, freq)
    
    # Base Bundle GMRs
    Ds_bundle = model.calculate_bundle_GMR(n_strands, d_bundle, is_capacitive=False)
    Dsc_bundle = model.calculate_bundle_GMR(n_strands, d_bundle, is_capacitive=True)

    col_g1, col_g2 = st.columns([1, 2])

    if circuit_mode == "Single Circuit":
        with col_g1:
            sys_type = st.radio("Phase Type", ["Three Phase", "Single Phase"])
        
        geom_params = {'d_ab': 0.0, 'd_bc': 0.0, 'd_ca': 0.0, 'type': 'Sym', 'geom': 'Rect'}
        
        with col_g2:
            if sys_type == "Single Phase":
                d_val = st.number_input("Distance (m)", value=4.0)
                geom_params['d_ab'] = d_val
                coords = {'a': (0,0), 'b': (d_val,0)}
                phase_labels = {'a': 'A', 'b': 'B'}
            else:
                # 3-Phase Single Circuit
                sym_mode = st.selectbox("Symmetry", ["Symmetrical", "Unsymmetrical"])
                geom_params['type'] = sym_mode
                
                if sym_mode == "Symmetrical":
                    d_val = st.number_input("Equal Spacing D (m)", value=4.0)
                    geom_params['d_ab'] = d_val
                    coords = {'a':(0,0), 'b':(d_val,0), 'c':(2*d_val,0)}
                    phase_labels = {'a':'A', 'b':'B', 'c':'C'}
                else:
                    geo_shape = st.radio("Shape", ["Rectangular", "Triangular"], horizontal=True)
                    geom_params['geom'] = geo_shape
                    
                    if geo_shape == "Triangular":
                        gc1, gc2, gc3 = st.columns(3)
                        d1 = gc1.number_input("D_ab", value=4.0)
                        d2 = gc2.number_input("D_bc", value=4.0)
                        d3 = gc3.number_input("D_ca", value=4.0)
                        geom_params.update({'d_ab': d1, 'd_bc': d2, 'd_ca': d3})
                        # Approx coords for visual
                        coords = {'a':(0,0), 'b':(d1,0), 'c':(d1/2, math.sqrt(abs(d3**2 - (d1/2)**2)))}
                    else:
                        d_val = st.number_input("Phase Spacing (m)", value=4.0)
                        geom_params['d_ab'] = d_val
                        coords = {'a':(0,0), 'b':(d_val,0), 'c':(2*d_val,0)}
                    phase_labels = {'a':'A', 'b':'B', 'c':'C'}

        # Calc Single Circuit Params
        final_Deq = model.get_equivalent_spacing_single(sys_type, geom_params)
        final_Ds = Ds_bundle
        final_Dsc = Dsc_bundle

    else: # Double Circuit
        with col_g1:
            phasing_type = st.selectbox("Phasing Arrangement", ["Low Reactance (abc-c'b'a')", "Symmetrical (abc-a'b'c')"])
            st.info("Vertical tower configuration assumed.")
            
        with col_g2:
            dc1, dc2 = st.columns(2)
            h_dist = dc1.number_input("Vertical Spacing (Ph-Ph) [m]", 1.0, 20.0, 3.0)
            w_dist = dc2.number_input("Horizontal Spacing (Ckt-Ckt) [m]", 2.0, 50.0, 8.0)
            
            # Generate Coords (Hexagonal/Vertical)
            # Circuit 1 (Left, x=0)
            c1_a = (0, 2*h_dist)
            c1_b = (0, 1*h_dist)
            c1_c = (0, 0)
            
            # Circuit 2 (Right, x=w)
            if phasing_type.startswith("Low"):
                # Reversed (c' top, b' mid, a' bot)
                c2_c = (w_dist, 2*h_dist)
                c2_b = (w_dist, 1*h_dist)
                c2_a = (w_dist, 0)
                phase_labels = {
                    'a':'A', 'b':'B', 'c':'C',
                    'a_p':"A'", 'b_p':"B'", 'c_p':"C'"
                }
            else:
                # Parallel (a' top, b' mid, c' bot)
                c2_a = (w_dist, 2*h_dist)
                c2_b = (w_dist, 1*h_dist)
                c2_c = (w_dist, 0)
                phase_labels = {
                    'a':'A', 'b':'B', 'c':'C',
                    'a_p':"A'", 'b_p':"B'", 'c_p':"C'"
                }
            
            coords = {
                'a': c1_a, 'b': c1_b, 'c': c1_c,
                'a_p': c2_a if 'c2_a' in locals() else c2_a, # Safety fallback
                'b_p': c2_b,
                'c_p': c2_c if 'c2_c' in locals() else c2_c
            }

        # Calc Double Circuit Params
        final_Deq, final_Ds, final_Dsc = model.calculate_double_circuit_params(coords, Ds_bundle, Dsc_bundle)

# 3. EXECUTION
if st.button("Run Simulation", type="primary", use_container_width=True):
    
    # 
    # Note: This helps visualize the Vertical and Horizontal spacing inputs
    
    # Calc L and C (Physics Core)
    L_val = 2e-7 * math.log(final_Deq / final_Ds)
    C_val = (math.pi * PERMITTIVITY_0) / math.log(final_Deq / final_Dsc)
    
    # Solve Circuit
    # Note: We pass is_double_circuit flag to handle resistance halving
    results = model.solve_circuit(L_val, C_val, p_load, pf, is_double_circuit=(circuit_mode=="Double Circuit"))
    
    # --- OUTPUTS ---
    st.success("Calculation Complete")
    
    tab_res, tab_vis, tab_raw = st.tabs(["📊 Performance", "👁️ Visuals", "📝 Parameters"])
    
    with tab_res:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Efficiency", f"{results['Eff']:.2f}%")
        m2.metric("Voltage Regulation", f"{results['VR']:.2f}%", delta_color="inverse")
        m3.metric("Sending Voltage (L-L)", f"{results['Vs']/1000:.2f} kV")
        m4.metric("Sending Current", f"{results['Is']:.2f} A")
        
    with tab_vis:
        st.pyplot(plot_geometry(n_strands, d_bundle, circuit_mode, coords, phase_labels))
        
    with tab_raw:
        st.dataframe(pd.DataFrame({
            "Parameter": ["Inductance (L)", "Capacitance (C)", "Reactance (XL)", "Susceptance (B)", "Eq. GMR (Ds)", "Eq. GMD (Deq)"],
            "Value": [
                f"{results['L']:.6e} H/m", 
                f"{results['C']:.6e} F/m",
                f"{results['XL']:.4f} Ω/m",
                f"{1/results['XC'] if results['XC']!=0 else 0:.6f} S/m",
                f"{final_Ds:.4f} m",
                f"{final_Deq:.4f} m"
            ]
        }), use_container_width=True)