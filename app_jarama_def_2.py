# app_jarama.py
# Herramienta interactiva de apoyo a la toma de decisiones
# para ubicacion de embalses y turbinas en el rio Jarama

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import json
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

st.set_page_config(
    page_title="Optimizacion Hidroelectrica — Rio Jarama",
    page_icon="💧",
    layout="wide"
)

st.markdown("""
<style>
    .metric-card {
        background: #f0f7ff;
        border-left: 4px solid #1D9E75;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 4px 0;
    }
    .comparativa-header {
        background: linear-gradient(90deg, #1D9E75, #185FA5);
        color: white;
        padding: 10px 16px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-weight: 600;
    }
    .pesos-header {
        background: linear-gradient(90deg, #EF9F27, #D85A30);
        color: white;
        padding: 10px 16px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-weight: 600;
    }
    .guardados-header {
        background: linear-gradient(90deg, #7F77DD, #378ADD);
        color: white;
        padding: 10px 16px;
        border-radius: 8px;
        margin-bottom: 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONFIGURACION Y CONSTANTES — sincronizadas con bloque 13
# ============================================================
RHO              = 1000
G                = 9.81
ETA              = 0.85
Q_BASE_APP       = 3.0
ALPHA            = 0.6
Q_MIN_RATIO      = 0.3
COSTE_KW         = 3000
COSTE_TUBERIA_KM = 300000
MIN_HEAD_M       = 20.0    # igual que bloque 13
MIN_HEAD_M_MIN   = 15.0    # minimo absoluto por pareja en cascada
MIN_DISTANCE_M   = 2000.0
MAX_DISTANCE_M   = 15000.0
POPULATION       = 100
GENERATIONS      = 200

ESCENARIOS_PESOS = {
    "Equilibrado": (0.25, 0.25, 0.25, 0.25),
    "Energetico":  (0.55, 0.15, 0.15, 0.15),
    "Economico":   (0.15, 0.55, 0.15, 0.15),
    "Bajo riesgo": (0.15, 0.15, 0.15, 0.55),
}

# Semillas diferentes por escenario — igual que bloque 13
SEMILLAS_ESC = {
    "Equilibrado":  42,
    "Energetico":   43,
    "Economico":    44,
    "Bajo riesgo":  45,
}

# Semilla para el modo de pesos personalizados (Estudio Automatico)
SEMILLA_PERSONALIZADA = 99

COLORES_ESC = {
    "Equilibrado": "blue",
    "Energetico":  "red",
    "Economico":   "green",
    "Bajo riesgo": "purple",
}

COLORES_PLT = {
    "Equilibrado": "#1f77b4",
    "Energetico":  "#d62728",
    "Economico":   "#2ca02c",
    "Bajo riesgo": "#9467bd",
}

# ============================================================
# CARGA DE DATOS
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv("perfil_rio.csv")
    with open("JaramaDisuelto.geojson", "r", encoding="utf-8") as f:
        geojson = json.load(f)
    return df, geojson

df, geojson = load_data()
dist_max_total = df["distance_m"].max()

# ============================================================
# FUNCIONES BASE
# ============================================================
def estimate_flow(dist_point, q_base=Q_BASE_APP):
    raw = q_base * (dist_point / max(dist_max_total, 1)) ** ALPHA
    return Q_MIN_RATIO * q_base + (1 - Q_MIN_RATIO) * raw

def compute_cost(p_kw, conduit_km):
    return (COSTE_KW * p_kw + COSTE_TUBERIA_KM * conduit_km) / 1e6

def compute_metrics(head, dist_r, conduit_km, q_base=Q_BASE_APP):
    q    = estimate_flow(dist_r, q_base)
    p_kw = ETA * RHO * G * q * max(head, 0) / 1000
    c_ME = compute_cost(p_kw, conduit_km)
    r    = p_kw / max(c_ME, 0.001)
    return p_kw, c_ME, r

def clasificar_riesgo(p):
    if p < 2:
        return "🟢 Sin riesgo", "green"
    elif p < 5:
        return "🟡 Riesgo moderado", "orange"
    else:
        return "🔴 Riesgo alto", "red"

# ============================================================
# PENDIENTES Y RANGOS
# ============================================================
@st.cache_data
def calcular_pendientes():
    elev = df["elevation_smooth_m"].to_numpy()
    dist = df["distance_m"].to_numpy()
    pend = np.zeros(len(df))
    for i in range(1, len(df)):
        dh = abs(elev[i] - elev[i-1])
        dd = max(dist[i] - dist[i-1], 1)
        pend[i] = (dh / dd) * 100
    pend[0] = pend[1]
    return pend

pendientes_arr = calcular_pendientes()
PEND_MIN = pendientes_arr.min()
PEND_MAX = pendientes_arr.max()

@st.cache_data
def calcular_rangos():
    # Barrido denso igual que bloque 13
    elev_arr = df["elevation_smooth_m"].to_numpy()
    dist_arr = df["distance_m"].to_numpy()
    p_s, c_s, r_s = [], [], []
    for i in range(0, len(df) - 5, 3):
        for j in range(i + 5, min(i + 300, len(df)), 5):
            head = elev_arr[i] - elev_arr[j]
            if head <= 0:
                continue
            ckm = (dist_arr[j] - dist_arr[i]) / 1000
            p, c, r = compute_metrics(head, dist_arr[i], ckm)
            if p > 0 and c > 0:
                p_s.append(p); c_s.append(c); r_s.append(r)
    return min(p_s), max(p_s), min(c_s), max(c_s), min(r_s), max(r_s)

P_MIN, P_MAX, C_MIN, C_MAX, R_MIN, R_MAX = calcular_rangos()

def norm_val(val, vmin, vmax):
    if np.isclose(vmax, vmin):
        return 1.0
    return float(np.clip((val - vmin) / (vmax - vmin), 0, 1))

def get_pendiente_norm(idx):
    idx = min(int(idx), len(pendientes_arr) - 1)
    return norm_val(pendientes_arr[idx], PEND_MIN, PEND_MAX)

# ============================================================
# ALGORITMO GENETICO
# ============================================================
def random_individual(n_points):
    r = random.randint(0, n_points - 2)
    t = random.randint(r + 1, n_points - 1)
    return [r, t]

def repair_individual(ind, n_points):
    r, t = ind[0], ind[1]
    r = max(0, min(r, n_points - 2))
    t = max(r + 1, min(t, n_points - 1))
    return [r, t]

def tournament_selection(population, fitnesses, k=3):
    idx = random.sample(range(len(population)), k)
    best = max(idx, key=lambda i: fitnesses[i])
    return population[best][:]

def crossover(p1, p2, rate=0.8):
    if random.random() < rate:
        return [p1[0], p2[1]], [p2[0], p1[1]]
    return p1[:], p2[:]

def mutate(ind, rate, n_points):
    if random.random() < rate:
        ind[0] = random.randint(0, n_points - 2)
    if random.random() < rate:
        ind[1] = random.randint(ind[0] + 1, n_points - 1)
    return ind

def evaluate(individual, df_sub, w1, w2, w3, w4, idx_offset=0):
    elev    = df_sub["elevation_smooth_m"].to_numpy()
    dist    = df_sub["distance_m"].to_numpy()
    r, t    = individual[0], individual[1]
    head    = elev[r] - elev[t]
    cond_km = (dist[t] - dist[r]) / 1000
    cond_m  = dist[t] - dist[r]
    penalty = 0

    if head <= 0:
        return -10000
    if head < MIN_HEAD_M:
        penalty += 5000 * (MIN_HEAD_M - head) / MIN_HEAD_M
    if cond_m < MIN_DISTANCE_M:
        penalty += 2000
    if cond_m > MAX_DISTANCE_M:
        penalty += 2000 * (cond_m / MAX_DISTANCE_M)

    p_kw, c_ME, rent = compute_metrics(head, dist[r], cond_km)
    if p_kw <= 0:
        return -1000

    p_norm      = norm_val(p_kw,  P_MIN, P_MAX)
    c_norm      = norm_val(c_ME,  C_MIN, C_MAX)
    r_norm      = norm_val(rent,  R_MIN, R_MAX)
    riesgo_norm = get_pendiente_norm(r + idx_offset)

    return w1 * p_norm + w2 * r_norm - w3 * c_norm - w4 * riesgo_norm - penalty

def run_ga(df_sub, w1, w2, w3, w4, idx_offset=0):
    n   = len(df_sub)
    pop = [random_individual(n) for _ in range(POPULATION)]
    best_ind, best_fit = None, -np.inf
    for _ in range(GENERATIONS):
        pop  = [repair_individual(i, n) for i in pop]
        fits = [evaluate(i, df_sub, w1, w2, w3, w4, idx_offset) for i in pop]
        bi   = int(np.argmax(fits))
        if fits[bi] > best_fit:
            best_fit = fits[bi]
            best_ind = pop[bi][:]
        new_pop = [best_ind[:]]
        while len(new_pop) < POPULATION:
            p1 = tournament_selection(pop, fits)
            p2 = tournament_selection(pop, fits)
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, 0.1, n)
            c2 = mutate(c2, 0.1, n)
            new_pop.append(c1)
            if len(new_pop) < POPULATION:
                new_pop.append(c2)
        pop = new_pop
    return best_ind

def run_estudio_con_pesos(w1, w2, w3, w4, semilla):
    """
    Ejecuta el GA en cascada para un conjunto de pesos arbitrario.
    Usada tanto por los escenarios preconfigurados como por el
    modo de pesos personalizados (Estudio Automatico).
    """
    elev_arr = df["elevation_smooth_m"].to_numpy()
    desnivel = elev_arr.max() - elev_arr.min()
    max_pairs = min(
        int(dist_max_total / MIN_DISTANCE_M),
        int(desnivel / MIN_HEAD_M)
    )

    random.seed(semilla)
    np.random.seed(semilla)
    pairs     = []
    start_idx = 0

    for n in range(1, max_pairs + 1):
        min_head = max(MIN_HEAD_M * (0.9 ** (n - 1)), MIN_HEAD_M_MIN)
        df_sub   = df.iloc[start_idx:].reset_index(drop=True)
        desn_sub = df_sub["elevation_smooth_m"].max() - df_sub["elevation_smooth_m"].min()
        dist_sub = df_sub["distance_m"].max() - df_sub["distance_m"].min()

        if len(df_sub) < 10 or desn_sub < min_head or dist_sub < MIN_DISTANCE_M:
            break

        best_ind = run_ga(df_sub, w1, w2, w3, w4, idx_offset=start_idx)
        if best_ind is None:
            break

        r_idx        = best_ind[0]
        t_idx        = best_ind[1]
        elev_sub     = df_sub["elevation_smooth_m"].to_numpy()
        dist_sub_arr = df_sub["distance_m"].to_numpy()

        head    = elev_sub[r_idx] - elev_sub[t_idx]
        cond_km = (dist_sub_arr[t_idx] - dist_sub_arr[r_idx]) / 1000
        dist_r  = dist_sub_arr[r_idx]
        dist_t  = dist_sub_arr[t_idx]

        if head <= 0:
            break

        p_kw, c_ME, rent = compute_metrics(head, dist_r, cond_km)

        idx_r_global = (df["distance_m"] - dist_r).abs().idxmin()
        idx_t_global = (df["distance_m"] - dist_t).abs().idxmin()
        pend_pct     = pendientes_arr[idx_r_global]
        riesgo_norm  = get_pendiente_norm(idx_r_global)

        p_norm = norm_val(p_kw, P_MIN, P_MAX)
        c_norm = norm_val(c_ME, C_MIN, C_MAX)
        r_norm = norm_val(rent, R_MIN, R_MAX)
        F      = w1 * p_norm + w2 * r_norm - w3 * c_norm - w4 * riesgo_norm

        pairs.append({
            "pair_id"              : n,
            "reservoir_distance_m" : dist_r,
            "reservoir_elevation_m": elev_sub[r_idx],
            "reservoir_lat"        : df.loc[idx_r_global, "y"],
            "reservoir_lon"        : df.loc[idx_r_global, "x"],
            "turbine_distance_m"   : dist_t,
            "turbine_elevation_m"  : elev_sub[t_idx],
            "turbine_lat"          : df.loc[idx_t_global, "y"],
            "turbine_lon"          : df.loc[idx_t_global, "x"],
            "head_m"               : head,
            "conduit_km"           : cond_km,
            "power_kW"             : p_kw,
            "coste_ME"             : c_ME,
            "rentabilidad"         : rent,
            "pendiente_pct"        : pend_pct,
            "riesgo_norm"          : riesgo_norm,
            "p_norm"               : p_norm,
            "c_norm"               : c_norm,
            "r_norm"               : r_norm,
            "F"                    : F,
        })

        start_idx = df[df["distance_m"] >= dist_t].index[0]

    return pd.DataFrame(pairs)

@st.cache_data
def run_estudio_preconfigurado():
    """Ejecuta los 4 escenarios preconfigurados (casos de estudio)."""
    resultados = {}
    for nombre_esc, (w1, w2, w3, w4) in ESCENARIOS_PESOS.items():
        semilla = SEMILLAS_ESC[nombre_esc]
        resultados[nombre_esc] = run_estudio_con_pesos(w1, w2, w3, w4, semilla)
    return resultados

# ============================================================
# FUNCIONES DE MAPA
# ============================================================
def make_mapa_base():
    coords = geojson["features"][0]["geometry"]["coordinates"]
    all_c  = []
    for line in coords:
        all_c.extend(line)
    clat = np.mean([c[1] for c in all_c])
    clon = np.mean([c[0] for c in all_c])
    mapa = folium.Map(location=[clat, clon], zoom_start=11, tiles="OpenStreetMap")

    for i in range(len(df) - 1):
        p   = pendientes_arr[i]
        col = "green" if p < 2 else ("orange" if p < 5 else "red")
        folium.PolyLine(
            locations=[[df.loc[i, "y"],   df.loc[i, "x"]],
                       [df.loc[i+1, "y"], df.loc[i+1, "x"]]],
            color=col, weight=4, opacity=0.7,
            tooltip=f"Pendiente: {p:.1f}%"
        ).add_to(mapa)
    return mapa

def add_pares_mapa(mapa, pares_df, color, nombre_esc):
    for _, p in pares_df.iterrows():
        folium.Marker(
            location=[p["reservoir_lat"], p["reservoir_lon"]],
            popup=folium.Popup(
                f"<b>{nombre_esc} — Embalse {int(p['pair_id'])}</b><br>"
                f"H = {p['head_m']:.0f} m<br>"
                f"P = {p['power_kW']:.0f} kW<br>"
                f"C = {p['coste_ME']:.1f} ME<br>"
                f"R = {p['rentabilidad']:.0f} kW/ME<br>"
                f"Pendiente = {p['pendiente_pct']:.1f}%<br>"
                f"Riesgo = {p['riesgo_norm']:.3f}<br>"
                f"F = {p['F']:.3f}",
                max_width=220
            ),
            tooltip=f"Embalse {int(p['pair_id'])} — {nombre_esc}",
            icon=folium.Icon(color=color, icon="tint", prefix="fa")
        ).add_to(mapa)
        folium.Marker(
            location=[p["turbine_lat"], p["turbine_lon"]],
            popup=folium.Popup(
                f"<b>{nombre_esc} — Turbina {int(p['pair_id'])}</b><br>"
                f"H = {p['head_m']:.0f} m<br>"
                f"P = {p['power_kW']:.0f} kW<br>"
                f"C = {p['coste_ME']:.1f} ME<br>"
                f"R = {p['rentabilidad']:.0f} kW/ME<br>"
                f"Pendiente = {p['pendiente_pct']:.1f}%<br>"
                f"Riesgo = {p['riesgo_norm']:.3f}<br>"
                f"F = {p['F']:.3f}",
                max_width=220
            ),
            tooltip=f"Turbina {int(p['pair_id'])} — {nombre_esc}",
            icon=folium.Icon(color=color, icon="bolt", prefix="fa")
        ).add_to(mapa)
        folium.PolyLine(
            locations=[[p["reservoir_lat"], p["reservoir_lon"]],
                       [p["turbine_lat"],   p["turbine_lon"]]],
            color=color, weight=2, dash_array="6",
            tooltip=f"Conduccion — H={p['head_m']:.0f}m | Pend={p['pendiente_pct']:.1f}%"
        ).add_to(mapa)

def calcular_par_manual(dist_embalse_km, dist_turbina_km, q_base):
    dist_r = dist_embalse_km * 1000
    dist_t = dist_turbina_km * 1000
    idx_r  = (df["distance_m"] - dist_r).abs().idxmin()
    idx_t  = (df["distance_m"] - dist_t).abs().idxmin()
    elev_r = df.loc[idx_r, "elevation_smooth_m"]
    elev_t = df.loc[idx_t, "elevation_smooth_m"]
    head   = elev_r - elev_t
    cond_km = (dist_t - dist_r) / 1000
    p_kw, c_ME, rent = compute_metrics(head, dist_r, cond_km, q_base)
    pend = pendientes_arr[idx_r]
    riesgo_txt, riesgo_col = clasificar_riesgo(pend)
    return {
        "head_m"       : head,
        "conduit_km"   : cond_km,
        "q_m3s"        : estimate_flow(dist_r, q_base),
        "power_kW"     : p_kw,
        "coste_ME"     : c_ME,
        "rentabilidad" : rent,
        "pendiente_pct": pend,
        "riesgo_txt"   : riesgo_txt,
        "riesgo_col"   : riesgo_col,
        "elev_r"       : elev_r,
        "elev_t"       : elev_t,
        "lat_r"        : df.loc[idx_r, "y"],
        "lon_r"        : df.loc[idx_r, "x"],
        "lat_t"        : df.loc[idx_t, "y"],
        "lon_t"        : df.loc[idx_t, "x"],
        "dist_r_km"    : dist_r / 1000,
        "dist_t_km"    : dist_t / 1000,
    }

def df_to_pares_pos(df_pairs):
    """Convierte un dataframe de resultados (GA) en una lista de posiciones
    embalse/turbina, lista para guardar en el historial y repintar en el mapa."""
    pares = []
    for _, p in df_pairs.iterrows():
        pares.append({
            "pair_id"       : int(p["pair_id"]),
            "reservoir_lat" : p["reservoir_lat"],
            "reservoir_lon" : p["reservoir_lon"],
            "turbine_lat"   : p["turbine_lat"],
            "turbine_lon"   : p["turbine_lon"],
            "head_m"        : p["head_m"],
            "power_kW"      : p["power_kW"],
        })
    return pares

def pares_manual_to_pos(resultados_manual):
    """Igual que df_to_pares_pos pero para los resultados del estudio manual."""
    pares = []
    for i, r in enumerate(resultados_manual):
        pares.append({
            "pair_id"       : i + 1,
            "reservoir_lat" : r["lat_r"],
            "reservoir_lon" : r["lon_r"],
            "turbine_lat"   : r["lat_t"],
            "turbine_lon"   : r["lon_t"],
            "head_m"        : r["head_m"],
            "power_kW"      : r["power_kW"],
        })
    return pares

# ============================================================
# TABLA COMPARATIVA — SESSION STATE
# ============================================================
if "historial" not in st.session_state:
    st.session_state.historial = []

if "siguiente_id" not in st.session_state:
    st.session_state.siguiente_id = 1

def añadir_a_historial(nombre, tipo, n_parejas, pot_kw, coste_ME, rent, pend_media, pares_pos=None):
    entrada = {
        "id"                  : st.session_state.siguiente_id,
        "Estudio"             : nombre,
        "Tipo"                : tipo,
        "Parejas"             : n_parejas,
        "Potencia (kW)"       : round(pot_kw, 0),
        "Coste (ME)"          : round(coste_ME, 2),
        "Rent. (kW/ME)"       : round(rent, 0),
        "Pendiente media (%)" : round(pend_media, 1),
        "Hora"                : datetime.now().strftime("%H:%M:%S"),
        "pares"               : pares_pos or [],  # posiciones embalse/turbina, para el mapa
    }
    # Dedup por tipo + potencia + coste (SIN incluir el nombre, que el usuario puede editar)
    for h in st.session_state.historial:
        if (h["Tipo"]          == entrada["Tipo"] and
            h["Potencia (kW)"] == entrada["Potencia (kW)"] and
            h["Coste (ME)"]    == entrada["Coste (ME)"]):
            return
    st.session_state.historial.append(entrada)
    st.session_state.siguiente_id += 1

def borrar_de_historial(entry_id):
    st.session_state.historial = [
        h for h in st.session_state.historial if h["id"] != entry_id
    ]

# ============================================================
# INTERFAZ PRINCIPAL
# ============================================================
st.title("💧 Herramienta de apoyo a la toma de decisiones")
st.subheader("Optimizacion de embalses y turbinas — Rio Jarama")

st.sidebar.title("🔧 Modo de estudio")
modo = st.sidebar.radio(
    "Selecciona el tipo de estudio:",
    [
        "📁 Escenarios Preconfigurados (Casos de Estudio)",
        "⚖️ Estudio Automatico (pesos personalizados)",
        "🔧 Estudio Manual",
    ]
)

# ============================================================
# ESCENARIOS PRECONFIGURADOS (antes "Estudio Automatico")
# ============================================================
if modo == "📁 Escenarios Preconfigurados (Casos de Estudio)":
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Selecciona un caso de estudio")

    escenario_sel = st.sidebar.radio(
        "Caso de estudio:",
        list(ESCENARIOS_PESOS.keys())
    )

    w1, w2, w3, w4 = ESCENARIOS_PESOS[escenario_sel]
    st.sidebar.markdown(f"""
    **Pesos del caso de estudio:**
    - w1 (Potencia) = {w1}
    - w2 (Rentabilidad) = {w2}
    - w3 (Coste) = {w3}
    - w4 (Riesgo) = {w4}
    """)

    st.markdown(f"### 📁 Caso de estudio: {escenario_sel}")
    st.markdown(f"**F = {w1}·P_norm + {w2}·R_norm − {w3}·C_norm − {w4}·Riesgo_norm**")

    with st.spinner("Ejecutando algoritmo genetico..."):
        resultados_auto = run_estudio_preconfigurado()

    df_esc = resultados_auto[escenario_sel]
    color  = COLORES_ESC[escenario_sel]

    if len(df_esc) > 0:
        añadir_a_historial(
            nombre    = f"Caso preconfigurado — {escenario_sel}",
            tipo      = "Preconfigurado",
            n_parejas = len(df_esc),
            pot_kw    = df_esc["power_kW"].sum(),
            coste_ME  = df_esc["coste_ME"].sum(),
            rent      = df_esc["rentabilidad"].mean(),
            pend_media= df_esc["pendiente_pct"].mean(),
            pares_pos = df_to_pares_pos(df_esc),
        )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Parejas encontradas", f"{len(df_esc)}")
    col2.metric("Potencia total",      f"{df_esc['power_kW'].sum():.0f} kW")
    col3.metric("Coste total",         f"{df_esc['coste_ME'].sum():.2f} ME")
    col4.metric("Rentabilidad media",  f"{df_esc['rentabilidad'].mean():.0f} kW/ME")

    st.markdown("---")
    st.markdown("#### 🗺️ Mapa del rio Jarama")
    mapa = make_mapa_base()
    add_pares_mapa(mapa, df_esc, color, escenario_sel)
    st_folium(mapa, width=None, height=500, use_container_width=True)

    st.markdown("#### 📋 Detalle por pareja")
    for _, p in df_esc.iterrows():
        riesgo_txt, _ = clasificar_riesgo(p["pendiente_pct"])
        with st.expander(
            f"Pareja {int(p['pair_id'])} — H={p['head_m']:.0f}m | P={p['power_kW']:.0f}kW",
            expanded=True
        ):
            ca, cb = st.columns(2)
            with ca:
                st.metric("Desnivel",     f"{p['head_m']:.0f} m")
                st.metric("Potencia",     f"{p['power_kW']:.0f} kW")
                st.metric("Coste",        f"{p['coste_ME']:.2f} ME")
            with cb:
                st.metric("Conduccion",   f"{p['conduit_km']:.1f} km")
                st.metric("Rentabilidad", f"{p['rentabilidad']:.0f} kW/ME")
                st.metric("F",            f"{p['F']:.3f}")
            st.markdown(f"**Riesgo:** {riesgo_txt} ({p['pendiente_pct']:.1f}%)")


# ============================================================
# ESTUDIO AUTOMATICO (NUEVO — pesos personalizados por el usuario)
# ============================================================
elif modo == "⚖️ Estudio Automatico (pesos personalizados)":
    st.markdown('<div class="pesos-header">⚖️ Estudio Automatico — define tus propias prioridades</div>',
                unsafe_allow_html=True)
    st.markdown(
        "Mueve los sliders para indicar cuanta importancia das a cada criterio. "
        "No hace falta que sumen 1 — la herramienta los normaliza automaticamente "
        "y te muestra el peso final de cada uno."
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚖️ Tus prioridades")
    st.sidebar.caption("Cuanto mas alto el slider, mas importancia tiene ese criterio.")

    raw_w1 = st.sidebar.slider("⚡ Potencia generada",        0.0, 1.0, 0.25, 0.05)
    raw_w2 = st.sidebar.slider("💰 Rentabilidad (kW/ME)",     0.0, 1.0, 0.25, 0.05)
    raw_w3 = st.sidebar.slider("💸 Minimizar coste",          0.0, 1.0, 0.25, 0.05)
    raw_w4 = st.sidebar.slider("⛰️ Minimizar riesgo pendiente", 0.0, 1.0, 0.25, 0.05)

    suma_raw = raw_w1 + raw_w2 + raw_w3 + raw_w4
    if suma_raw <= 0:
        st.sidebar.error("Sube al menos un slider por encima de 0.")
        st.stop()

    w1 = raw_w1 / suma_raw
    w2 = raw_w2 / suma_raw
    w3 = raw_w3 / suma_raw
    w4 = raw_w4 / suma_raw

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pesos normalizados (suman 1):**")
    st.sidebar.markdown(
        f"- w1 (Potencia) = `{w1:.2f}`\n"
        f"- w2 (Rentabilidad) = `{w2:.2f}`\n"
        f"- w3 (Coste) = `{w3:.2f}`\n"
        f"- w4 (Riesgo) = `{w4:.2f}`"
    )

    st.markdown(f"**F = {w1:.2f}·P_norm + {w2:.2f}·R_norm − {w3:.2f}·C_norm − {w4:.2f}·Riesgo_norm**")

    # Grafico de barras simple mostrando los pesos normalizados
    fig_w, ax_w = plt.subplots(figsize=(8, 1.8))
    etiquetas_w = ["Potencia", "Rentabilidad", "Coste", "Riesgo"]
    valores_w   = [w1, w2, w3, w4]
    colores_w   = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    izq = 0
    for et, val, col in zip(etiquetas_w, valores_w, colores_w):
        ax_w.barh(0, val, left=izq, color=col, height=0.6, label=et)
        if val > 0.04:
            ax_w.text(izq + val / 2, 0, f"{val:.0%}", ha="center", va="center",
                      fontsize=9, color="white", fontweight="bold")
        izq += val
    ax_w.set_xlim(0, 1)
    ax_w.set_yticks([])
    ax_w.set_xticks([])
    for spine in ax_w.spines.values():
        spine.set_visible(False)
    ax_w.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, fontsize=8, frameon=False)
    st.pyplot(fig_w)
    plt.close()

    if st.button("🚀 Ejecutar busqueda con estos pesos"):
        with st.spinner("Ejecutando algoritmo genetico con tus prioridades..."):
            df_personalizado = run_estudio_con_pesos(w1, w2, w3, w4, SEMILLA_PERSONALIZADA)
        st.session_state["df_personalizado"] = df_personalizado
        st.session_state["pesos_personalizados"] = (w1, w2, w3, w4)

    if "df_personalizado" in st.session_state:
        df_pers = st.session_state["df_personalizado"]
        w1p, w2p, w3p, w4p = st.session_state["pesos_personalizados"]

        if len(df_pers) == 0:
            st.warning("No se ha encontrado ninguna pareja viable con estos pesos. Prueba a ajustar los sliders.")
        else:
            añadir_a_historial(
                nombre    = f"Personalizado (P={w1p:.2f} R={w2p:.2f} C={w3p:.2f} Rg={w4p:.2f})",
                tipo      = "Automatico (personalizado)",
                n_parejas = len(df_pers),
                pot_kw    = df_pers["power_kW"].sum(),
                coste_ME  = df_pers["coste_ME"].sum(),
                rent      = df_pers["rentabilidad"].mean(),
                pend_media= df_pers["pendiente_pct"].mean(),
                pares_pos = df_to_pares_pos(df_pers),
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Parejas encontradas", f"{len(df_pers)}")
            col2.metric("Potencia total",      f"{df_pers['power_kW'].sum():.0f} kW")
            col3.metric("Coste total",         f"{df_pers['coste_ME'].sum():.2f} ME")
            col4.metric("Rentabilidad media",  f"{df_pers['rentabilidad'].mean():.0f} kW/ME")

            st.markdown("---")
            st.markdown("#### 🗺️ Mapa del rio Jarama")
            mapa = make_mapa_base()
            add_pares_mapa(mapa, df_pers, "orange", "Personalizado")
            st_folium(mapa, width=None, height=500, use_container_width=True)

            st.markdown("#### 📋 Detalle por pareja")
            for _, p in df_pers.iterrows():
                riesgo_txt, _ = clasificar_riesgo(p["pendiente_pct"])
                with st.expander(
                    f"Pareja {int(p['pair_id'])} — H={p['head_m']:.0f}m | P={p['power_kW']:.0f}kW",
                    expanded=True
                ):
                    ca, cb = st.columns(2)
                    with ca:
                        st.metric("Desnivel",     f"{p['head_m']:.0f} m")
                        st.metric("Potencia",     f"{p['power_kW']:.0f} kW")
                        st.metric("Coste",        f"{p['coste_ME']:.2f} ME")
                    with cb:
                        st.metric("Conduccion",   f"{p['conduit_km']:.1f} km")
                        st.metric("Rentabilidad", f"{p['rentabilidad']:.0f} kW/ME")
                        st.metric("F",            f"{p['F']:.3f}")
                    st.markdown(f"**Riesgo:** {riesgo_txt} ({p['pendiente_pct']:.1f}%)")
    else:
        st.info("Ajusta los sliders en la barra lateral y pulsa **Ejecutar busqueda** para ver los resultados.")


# ============================================================
# ESTUDIO MANUAL
# ============================================================
elif modo == "🔧 Estudio Manual":
    st.sidebar.markdown("---")

    conoce_distancia = st.sidebar.radio(
        "¿Conoces la distancia desde cabecera?",
        ["✅ Sí, conozco los km", "🗺️ No, prefiero seleccionar en el mapa"]
    )

    escenario_caudal = st.sidebar.selectbox(
        "Escenario de caudal:",
        ["Seco (1 m3/s)", "Medio (3 m3/s)", "Humedo (8 m3/s)"]
    )
    q_map  = {"Seco (1 m3/s)": 1.0, "Medio (3 m3/s)": 3.0, "Humedo (8 m3/s)": 8.0}
    Q_BASE = q_map[escenario_caudal]

    dist_min_km = df["distance_m"].min() / 1000
    dist_max_km = df["distance_m"].max() / 1000

    # ----------------------------------------------------------
    # OPCION A: SLIDERS
    # ----------------------------------------------------------
    if conoce_distancia == "✅ Sí, conozco los km":
        st.markdown("### 🔧 Estudio Manual — Posicion por kilómetro")

        n_parejas = st.sidebar.slider("Numero de parejas:", min_value=1, max_value=4, value=2)
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📍 Ubicacion de parejas")

        parejas_config = []
        last_t = dist_min_km

        for i in range(n_parejas):
            st.sidebar.markdown(f"**Pareja {i+1}**")
            emb_km = st.sidebar.slider(
                f"Embalse {i+1} (km)",
                min_value=round(last_t + 0.5, 1),
                max_value=round(dist_max_km - 2.0, 1),
                value=round(min(last_t + 5.0, dist_max_km - 10.0), 1),
                step=0.5, key=f"emb_{i}"
            )
            tur_km = st.sidebar.slider(
                f"Turbina {i+1} (km)",
                min_value=round(emb_km + 2.0, 1),
                max_value=round(dist_max_km - 0.5, 1),
                value=round(min(emb_km + 8.0, dist_max_km - 0.5), 1),
                step=0.5, key=f"tur_{i}"
            )
            parejas_config.append((emb_km, tur_km))
            last_t = tur_km
            st.sidebar.markdown("---")

        resultados_manual = [calcular_par_manual(e, t, Q_BASE) for e, t in parejas_config]

        st.markdown("#### 🗺️ Mapa del rio Jarama")
        mapa = make_mapa_base()
        colores = ["blue", "red", "green", "purple"]
        for i, r in enumerate(resultados_manual):
            col = colores[i % len(colores)]
            folium.Marker(
                location=[r["lat_r"], r["lon_r"]],
                popup=folium.Popup(
                    f"<b>Embalse {i+1}</b><br>Elev: {r['elev_r']:.0f}m<br>"
                    f"Dist: {parejas_config[i][0]:.1f}km", max_width=180),
                tooltip=f"Embalse {i+1}",
                icon=folium.Icon(color=col, icon="tint", prefix="fa")
            ).add_to(mapa)
            folium.Marker(
                location=[r["lat_t"], r["lon_t"]],
                popup=folium.Popup(
                    f"<b>Turbina {i+1}</b><br>Elev: {r['elev_t']:.0f}m<br>"
                    f"Dist: {parejas_config[i][1]:.1f}km", max_width=180),
                tooltip=f"Turbina {i+1}",
                icon=folium.Icon(color=col, icon="bolt", prefix="fa")
            ).add_to(mapa)
            folium.PolyLine(
                locations=[[r["lat_r"], r["lon_r"]], [r["lat_t"], r["lon_t"]]],
                color=col, weight=2, dash_array="6"
            ).add_to(mapa)
        st_folium(mapa, width=None, height=500, use_container_width=True)

        st.markdown("#### 📊 Resultados")
        pot_total  = sum(r["power_kW"]  for r in resultados_manual)
        cost_total = sum(r["coste_ME"]  for r in resultados_manual)
        rent_media = np.mean([r["rentabilidad"] for r in resultados_manual])
        pend_media = np.mean([r["pendiente_pct"] for r in resultados_manual])

        c1, c2, c3 = st.columns(3)
        c1.metric("Potencia total", f"{pot_total:.0f} kW")
        c2.metric("Coste total",    f"{cost_total:.2f} ME")
        c3.metric("Rentabilidad",   f"{rent_media:.0f} kW/ME")

        st.markdown("---")
        for i, r in enumerate(resultados_manual):
            with st.expander(
                f"Pareja {i+1} — {parejas_config[i][0]:.1f}km → {parejas_config[i][1]:.1f}km",
                expanded=True
            ):
                if r["head_m"] <= 0:
                    st.error("La turbina debe estar aguas abajo del embalse")
                else:
                    ca, cb = st.columns(2)
                    with ca:
                        st.metric("Desnivel",     f"{r['head_m']:.0f} m")
                        st.metric("Potencia",     f"{r['power_kW']:.0f} kW")
                        st.metric("Coste",        f"{r['coste_ME']:.2f} ME")
                    with cb:
                        st.metric("Caudal",       f"{r['q_m3s']:.2f} m³/s")
                        st.metric("Rentabilidad", f"{r['rentabilidad']:.0f} kW/ME")
                        st.metric("Conduccion",   f"{r['conduit_km']:.1f} km")
                    st.markdown(f"**Riesgo:** {r['riesgo_txt']} ({r['pendiente_pct']:.1f}%)")

        nombre_estudio = st.text_input(
            "Nombre para guardar en la tabla comparativa:",
            value=f"Manual km ({', '.join([f'{e:.0f}-{t:.0f}' for e,t in parejas_config])})"
        )
        if st.button("💾 Guardar en tabla comparativa"):
            añadir_a_historial(
                nombre    = nombre_estudio,
                tipo      = "Manual (km)",
                n_parejas = n_parejas,
                pot_kw    = pot_total,
                coste_ME  = cost_total,
                rent      = rent_media,
                pend_media= pend_media,
                pares_pos = pares_manual_to_pos(resultados_manual),
            )
            st.success("✅ Guardado en la tabla comparativa")

        st.markdown("---")
        st.markdown("#### 📈 Perfil del rio")
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(df["distance_m"] / 1000, df["elevation_smooth_m"],
                color="steelblue", linewidth=1.5)
        colores_plt_list = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
        for i, r in enumerate(resultados_manual):
            col = colores_plt_list[i % len(colores_plt_list)]
            ax.scatter(parejas_config[i][0], r["elev_r"],
                       marker="s", s=80, color=col, zorder=5, label=f"Embalse {i+1}")
            ax.scatter(parejas_config[i][1], r["elev_t"],
                       marker="^", s=80, color=col, zorder=5, label=f"Turbina {i+1}")
            ax.plot([parejas_config[i][0], parejas_config[i][1]],
                    [r["elev_r"], r["elev_t"]],
                    linestyle="--", color=col, linewidth=1.2)
        ax.set_xlabel("Distancia (km)")
        ax.set_ylabel("Elevacion (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        st.pyplot(fig)
        plt.close()

    # ----------------------------------------------------------
    # OPCION B: MAPA INTERACTIVO
    # ----------------------------------------------------------
    else:
        st.markdown("### 🗺️ Estudio Manual — Seleccion en mapa")
        st.info("Haz clic en el mapa sobre el cauce del rio. Los puntos se asignan alternando embalse y turbina.")

        n_parejas = st.sidebar.slider("Numero de parejas:", min_value=1, max_value=4, value=1)

        if "puntos_clic" not in st.session_state:
            st.session_state.puntos_clic = []

        mapa = make_mapa_base()
        colores_clic = ["blue", "red", "green", "purple"]
        puntos = st.session_state.puntos_clic

        for i, pt in enumerate(puntos):
            es_embalse = (i % 2 == 0)
            par_id     = i // 2
            col        = colores_clic[par_id % len(colores_clic)]
            folium.Marker(
                location=[pt["lat"], pt["lng"]],
                tooltip=f"{'Embalse' if es_embalse else 'Turbina'} {par_id + 1}",
                icon=folium.Icon(
                    color=col,
                    icon="tint" if es_embalse else "bolt",
                    prefix="fa"
                )
            ).add_to(mapa)

        mapa_data = st_folium(mapa, width=None, height=550, use_container_width=True)

        if mapa_data and mapa_data.get("last_clicked"):
            clic = mapa_data["last_clicked"]
            n_total_esperado = n_parejas * 2
            if len(st.session_state.puntos_clic) < n_total_esperado:
                already = any(
                    abs(p["lat"] - clic["lat"]) < 0.0001 and
                    abs(p["lng"] - clic["lng"]) < 0.0001
                    for p in st.session_state.puntos_clic
                )
                if not already:
                    st.session_state.puntos_clic.append(clic)
                    st.rerun()

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🗑️ Borrar ultimo punto"):
                if st.session_state.puntos_clic:
                    st.session_state.puntos_clic.pop()
                    st.rerun()
        with col_btn2:
            if st.button("🔄 Reiniciar todos los puntos"):
                st.session_state.puntos_clic = []
                st.rerun()

        n_puntos    = len(st.session_state.puntos_clic)
        n_esperados = n_parejas * 2
        estado_txt  = "✅ Completo" if n_puntos >= n_esperados else "⏳ Faltan puntos"
        st.markdown(f"**Puntos colocados:** {n_puntos} / {n_esperados} ({estado_txt})")

        prox = "Embalse" if n_puntos % 2 == 0 else "Turbina"
        par  = (n_puntos // 2) + 1
        if n_puntos < n_esperados:
            st.info(f"👆 Siguiente clic: **{prox} {par}**")

        if n_puntos >= 2:
            st.markdown("---")
            st.markdown("#### 📊 Resultados")

            pares_completos     = n_puntos // 2
            resultados_clic     = []
            parejas_config_clic = []

            for i in range(pares_completos):
                pt_emb = st.session_state.puntos_clic[i * 2]
                pt_tur = st.session_state.puntos_clic[i * 2 + 1]

                idx_emb = ((df["y"] - pt_emb["lat"]) ** 2 +
                           (df["x"] - pt_emb["lng"]) ** 2).idxmin()
                idx_tur = ((df["y"] - pt_tur["lat"]) ** 2 +
                           (df["x"] - pt_tur["lng"]) ** 2).idxmin()

                dist_emb_km = df.loc[idx_emb, "distance_m"] / 1000
                dist_tur_km = df.loc[idx_tur, "distance_m"] / 1000
                parejas_config_clic.append((dist_emb_km, dist_tur_km))

                r = calcular_par_manual(dist_emb_km, dist_tur_km, Q_BASE)
                resultados_clic.append(r)

                with st.expander(
                    f"Pareja {i+1} — Embalse km {dist_emb_km:.1f} → Turbina km {dist_tur_km:.1f}",
                    expanded=True
                ):
                    if r["head_m"] <= 0:
                        st.error("La turbina debe estar aguas abajo del embalse")
                    else:
                        ca, cb = st.columns(2)
                        with ca:
                            st.metric("Desnivel",     f"{r['head_m']:.0f} m")
                            st.metric("Potencia",     f"{r['power_kW']:.0f} kW")
                            st.metric("Coste",        f"{r['coste_ME']:.2f} ME")
                        with cb:
                            st.metric("Caudal",       f"{r['q_m3s']:.2f} m³/s")
                            st.metric("Rentabilidad", f"{r['rentabilidad']:.0f} kW/ME")
                            st.metric("Conduccion",   f"{r['conduit_km']:.1f} km")
                        st.markdown(f"**Riesgo:** {r['riesgo_txt']} ({r['pendiente_pct']:.1f}%)")

            if resultados_clic:
                pot_total  = sum(r["power_kW"]  for r in resultados_clic)
                cost_total = sum(r["coste_ME"]  for r in resultados_clic)
                rent_media = np.mean([r["rentabilidad"] for r in resultados_clic])
                pend_media = np.mean([r["pendiente_pct"] for r in resultados_clic])

                st.markdown("---")
                c1, c2, c3 = st.columns(3)
                c1.metric("Potencia total", f"{pot_total:.0f} kW")
                c2.metric("Coste total",    f"{cost_total:.2f} ME")
                c3.metric("Rentabilidad",   f"{rent_media:.0f} kW/ME")

                nombre_estudio = st.text_input(
                    "Nombre para guardar en la tabla comparativa:",
                    value=f"Manual mapa ({pares_completos} parejas)"
                )
                if st.button("💾 Guardar en tabla comparativa"):
                    añadir_a_historial(
                        nombre    = nombre_estudio,
                        tipo      = "Manual (mapa)",
                        n_parejas = pares_completos,
                        pot_kw    = pot_total,
                        coste_ME  = cost_total,
                        rent      = rent_media,
                        pend_media= pend_media,
                        pares_pos = pares_manual_to_pos(resultados_clic),
                    )
                    st.success("✅ Guardado en la tabla comparativa")


# ============================================================
# TABLA COMPARATIVA GLOBAL
# ============================================================
st.markdown("---")
st.markdown('<div class="comparativa-header">📊 Tabla comparativa de soluciones</div>',
            unsafe_allow_html=True)

if len(st.session_state.historial) == 0:
    st.info("Aún no hay soluciones guardadas. "
            "Las soluciones de los casos preconfigurados y del estudio automatico "
            "se guardan automaticamente. Para las soluciones manuales pulsa el boton 💾 Guardar.")
else:
    hist_df = pd.DataFrame(st.session_state.historial)

    st.caption("✏️ Puedes editar el nombre de cada estudio haciendo doble clic en la columna **Estudio**.")

    hist_df_editado = st.data_editor(
        hist_df,
        use_container_width=True,
        height=min(400, 50 + len(hist_df) * 40),
        hide_index=True,
        disabled=[c for c in hist_df.columns if c not in ("Estudio", "id")],
        column_config={
            "id"    : None,  # columna oculta, solo para mapear el rename
            "pares" : None,  # columna oculta, solo para repintar el mapa
        },
        key="editor_historial",
    )

    # Sincronizamos los nombres editados de vuelta al historial en session_state
    cambios = False
    for _, fila in hist_df_editado.iterrows():
        for h in st.session_state.historial:
            if h["id"] == fila["id"] and h["Estudio"] != fila["Estudio"]:
                h["Estudio"] = fila["Estudio"]
                cambios = True
    if cambios:
        st.rerun()

    hist_df = hist_df_editado.drop(columns=["id", "pares"])

    if len(hist_df) > 1:
        COLOR_POR_TIPO = {
            "Preconfigurado"          : "#1f77b4",
            "Automatico (personalizado)": "#EF9F27",
            "Manual (km)"             : "#d62728",
            "Manual (mapa)"           : "#d62728",
        }
        nombres_h = hist_df["Estudio"].tolist()
        tipos_h   = hist_df["Tipo"].tolist()
        cols_h    = [COLOR_POR_TIPO.get(t, "#888888") for t in tipos_h]

        fig, axes = plt.subplots(1, 3, figsize=(12, 5))
        fig.subplots_adjust(bottom=0.32)   # espacio extra abajo para la leyenda

        for ax, col_data, titulo, ylabel in zip(
            axes,
            ["Potencia (kW)", "Coste (ME)", "Rent. (kW/ME)"],
            ["Potencia total (kW)", "Coste total (ME)", "Rentabilidad (kW/ME)"],
            ["kW", "ME", "kW/ME"]
        ):
            bars = ax.bar(range(len(nombres_h)), hist_df[col_data].tolist(),
                          color=cols_h, alpha=0.85)
            for bar, val in zip(bars, hist_df[col_data]):
                ax.annotate(f"{val:.1f}",
                            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, fontweight="bold")
            ax.set_xticks(range(len(nombres_h)))
            ax.set_xticklabels(nombres_h, rotation=30, ha="right", fontsize=8)
            ax.set_title(titulo, fontsize=10, fontweight="bold")
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(True, alpha=0.3, axis="y")

        patch_pre  = mpatches.Patch(color="#1f77b4", label="Preconfigurado")
        patch_pers = mpatches.Patch(color="#EF9F27", label="Automatico (personalizado)")
        patch_man  = mpatches.Patch(color="#d62728", label="Manual")
        fig.legend(
            handles=[patch_pre, patch_pers, patch_man],
            fontsize=8, ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            frameon=True,
        )

        st.pyplot(fig)
        plt.close()

    col_limpiar, _ = st.columns([1, 4])
    with col_limpiar:
        if st.button("🗑️ Limpiar tabla comparativa"):
            st.session_state.historial = []
            st.rerun()


# ============================================================
# MIS ESCENARIOS GUARDADOS — gestion individual
# ============================================================
st.markdown("---")
st.markdown('<div class="guardados-header">🗂️ Mis escenarios guardados</div>',
            unsafe_allow_html=True)

if len(st.session_state.historial) == 0:
    st.info("Todavia no has guardado ningun escenario. Los que guardes apareceran aqui, "
            "con la opcion de revisarlos o eliminarlos individualmente.")
else:
    st.caption(
        "Aqui puedes revisar cada escenario guardado (preconfigurado, automatico o manual) "
        "y eliminarlo si ya no lo necesitas."
    )
    for entrada in list(st.session_state.historial):
        with st.expander(f"📌 {entrada['Estudio']}  ·  guardado a las {entrada['Hora']}"):
            ca, cb, cc, cd = st.columns(4)
            ca.metric("Tipo",      entrada["Tipo"])
            cb.metric("Parejas",   entrada["Parejas"])
            cc.metric("Potencia",  f"{entrada['Potencia (kW)']:.0f} kW")
            cd.metric("Coste",     f"{entrada['Coste (ME)']:.2f} ME")

            ce, cf = st.columns(2)
            ce.metric("Rentabilidad",     f"{entrada['Rent. (kW/ME)']:.0f} kW/ME")
            cf.metric("Pendiente media",  f"{entrada['Pendiente media (%)']:.1f} %")

            pares_guardados = entrada.get("pares") or []
            if pares_guardados:
                st.markdown("**🗺️ Ubicacion de las parejas:**")
                mapa_guardado = make_mapa_base()
                for p in pares_guardados:
                    folium.Marker(
                        location=[p["reservoir_lat"], p["reservoir_lon"]],
                        tooltip=f"Embalse {p['pair_id']} — {entrada['Estudio']}",
                        popup=folium.Popup(
                            f"<b>Embalse {p['pair_id']}</b><br>"
                            f"H = {p['head_m']:.0f} m<br>P = {p['power_kW']:.0f} kW",
                            max_width=200
                        ),
                        icon=folium.Icon(color="blue", icon="tint", prefix="fa")
                    ).add_to(mapa_guardado)
                    folium.Marker(
                        location=[p["turbine_lat"], p["turbine_lon"]],
                        tooltip=f"Turbina {p['pair_id']} — {entrada['Estudio']}",
                        popup=folium.Popup(
                            f"<b>Turbina {p['pair_id']}</b><br>"
                            f"H = {p['head_m']:.0f} m<br>P = {p['power_kW']:.0f} kW",
                            max_width=200
                        ),
                        icon=folium.Icon(color="red", icon="bolt", prefix="fa")
                    ).add_to(mapa_guardado)
                    folium.PolyLine(
                        locations=[[p["reservoir_lat"], p["reservoir_lon"]],
                                   [p["turbine_lat"],   p["turbine_lon"]]],
                        color="orange", weight=2, dash_array="6"
                    ).add_to(mapa_guardado)
                st_folium(mapa_guardado, width=None, height=400,
                          use_container_width=True, key=f"mapa_guardado_{entrada['id']}")
            else:
                st.caption("Este escenario no tiene posiciones guardadas (versiones anteriores de la herramienta).")

            if st.button("🗑️ Eliminar este escenario", key=f"del_{entrada['id']}"):
                borrar_de_historial(entrada["id"])
                st.rerun()

st.markdown("---")
st.caption("TFM — Prototipo de optimizacion hidroelectrica | Rio Jarama | UNIR")