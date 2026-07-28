import streamlit as st
import ctypes
import os
import time
import json
import random
import numpy as np

# Importar Plotly para el renderizado gráfico de alta calidad
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ---------------------------------------------------------
# 1. Configuración de la página Streamlit
# ---------------------------------------------------------
st.set_page_config(
    page_title="WireBrain NIDS - Stress Test Simulator Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        color: #38BDF8;
        text-align: center;
        font-weight: 700;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #94A3B8;
        text-align: center;
        margin-bottom: 20px;
    }
    .status-card-safe {
        background-color: rgba(0, 230, 118, 0.12);
        border: 2px solid #00E676;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #00E676;
        font-size: 1.7rem;
        font-weight: bold;
    }
    .status-card-alert {
        background-color: rgba(255, 23, 68, 0.12);
        border: 2px solid #FF1744;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #FF1744;
        font-size: 1.7rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        color: #F8FAFC;
    }
    .terminal-box {
        background-color: #0F172A;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 15px;
        font-family: 'Courier New', Courier, monospace;
        color: #38BDF8;
        font-size: 0.9rem;
        max-height: 350px;
        overflow-y: auto;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. Cargar Biblioteca Dinámica C++ (DLL), Modelo y Parser
# ---------------------------------------------------------
@st.cache_resource
def load_cpp_engine():
    # Identificador ficticio de versión para forzar invalidación de caché
    _force_version = "v1.2.5"
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    dll_path = os.path.join(parent_dir, "wirebrain.dll")
    bin_path = os.path.join(parent_dir, "model_weights.bin")
    json_path = os.path.join(parent_dir, "model_weights.json")
    train_path = os.path.join(parent_dir, "kdd_train.csv")

    if not os.path.exists(dll_path):
        return None, None, None, None, f"DLL no encontrada en: {dll_path}"

    try:
        lib = ctypes.CDLL(dll_path)
    except Exception as e:
        return None, None, None, None, f"Error al cargar DLL: {e}"

    # Firmas del motor de inferencia
    lib.init_inference_engine.argtypes = [ctypes.c_char_p]
    lib.init_inference_engine.restype = ctypes.c_void_p

    lib.destroy_network.argtypes = [ctypes.c_void_p]
    lib.destroy_network.restype = None

    # Firmas del preprocesador C++
    lib.create_parser_and_fit.argtypes = [ctypes.c_char_p]
    lib.create_parser_and_fit.restype = ctypes.c_void_p

    lib.destroy_parser.argtypes = [ctypes.c_void_p]
    lib.destroy_parser.restype = None

    lib.predict_raw_packet.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    lib.predict_raw_packet.restype = ctypes.c_double

    # Cargar pesos en el motor
    net_ptr = None
    if os.path.exists(bin_path):
        net_ptr = lib.init_inference_engine(bin_path.encode('utf-8'))

    # Cargar y ajustar el preprocesador C++ dinámicamente usando kdd_train.csv
    parser_ptr = None
    if os.path.exists(train_path):
        parser_ptr = lib.create_parser_and_fit(train_path.encode('utf-8'))

    weights_json_data = None
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                weights_json_data = json.load(f)
        except Exception:
            weights_json_data = None

    return lib, net_ptr, parser_ptr, weights_json_data, None

lib, net_ptr, parser_ptr, weights_json, err_msg = load_cpp_engine()

# Título Principal
st.markdown("<h1 class='main-header'>🧠 WireBrain NIDS - Stress Test Simulator Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Simulador de Pruebas de Estrés y Visualización Interactiva del Motor C++ compilado en Web</p>", unsafe_allow_html=True)

if err_msg:
    st.error(err_msg)
    st.info("Por favor ejecuta `.\\build.bat` en la terminal para compilar `wirebrain.dll`.")
    st.stop()

if not net_ptr:
    st.error("Error: El motor de inferencia C++ no pudo cargar los pesos del modelo ('model_weights.bin').")
    st.info("Por favor ejecuta `.\\main.exe` en la terminal para entrenar el modelo y generar los pesos correctos.")
    st.stop()

if not parser_ptr:
    st.error("Error: El preprocesador C++ no pudo inicializarse con 'kdd_train.csv'.")
    st.info("Asegúrate de que 'kdd_train.csv' exista en la raíz del proyecto para ajustar las escalas.")
    st.stop()

# ---------------------------------------------------------
# 3. Cargar Dataset de Ingesta (kdd_test.csv) en Bolsas en Caché
# ---------------------------------------------------------
@st.cache_data
def load_and_split_test_set():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    test_path = os.path.join(parent_dir, "kdd_test.csv")
    
    if not os.path.exists(test_path):
        return [], [], []

    # Clasificamos como conocidos aquellos ataques que estaban presentes en kdd_train.csv
    # y que la red neuronal ha podido aprender a clasificar
    KNOWN_ATTACKS = {"neptune", "portsweep", "ipsweep", "satan", "smurf", "teardrop", "nmap", "back", "warezclient", "pod"}

    normal_lines = []
    known_attack_lines = []
    zero_day_lines = []

    with open(test_path, 'r') as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            tokens = stripped.split(',')
            if len(tokens) >= 42:
                label = tokens[41]
                if label == "normal":
                    normal_lines.append(stripped)
                else:
                    if label in KNOWN_ATTACKS:
                        known_attack_lines.append(stripped)
                    else:
                        zero_day_lines.append(stripped)

    return normal_lines, known_attack_lines, zero_day_lines

normal_pool, known_attack_pool, zero_day_pool = load_and_split_test_set()

if not normal_pool or (not known_attack_pool and not zero_day_pool):
    st.error("Error al cargar kdd_test.csv. Asegúrate de haber descargado el dataset completo.")
    st.stop()

# ---------------------------------------------------------
# 4. Calibración del Sistema en el Panel Lateral
# ---------------------------------------------------------
st.sidebar.title("⚙️ Calibración del Sistema")
decision_threshold = st.sidebar.slider(
    "🎯 Umbral de Alerta de Intrusión (Threshold):",
    min_value=0.50,
    max_value=0.95,
    value=0.75,
    step=0.01,
    help="Valores de probabilidad >= Umbral se clasifican como ATAQUE. Un umbral más alto reduce falsos positivos."
)
st.sidebar.info(f"Umbral Activo: **{decision_threshold*100:.1f}%**")
st.sidebar.markdown(f"**Bolsa Normal:** {len(normal_pool)} paquetes")
st.sidebar.markdown(f"**Bolsa Ataques Conocidos:** {len(known_attack_pool)} paquetes")
st.sidebar.markdown(f"**Bolsa Ataques Zero-Day:** {len(zero_day_pool)} paquetes")

# Pestañas Principales
tab1, tab2 = st.tabs([
    "🎨 1. Diagrama de las 90 Neuronas",
    "⚡ 2. Simulador de Pruebas de Estrés NIDS"
])

# =========================================================
# TAB 1: VISUALIZADOR DE LAS 90 NEURONAS INDIVIDUALES
# =========================================================
with tab1:
    st.subheader("🎨 Diagrama Completo de las 90 Neuronas Individuales (41 -> 32 -> 16 -> 1)")
    st.markdown("Cada nodo representa una **neurona real en memoria**. La red contiene exactamente **90 neuronas y 1,889 conexiones sinápticas (pesos)** en C++.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Capa 0 (Entrada)", "41 Neuronas", "Nodos 1 a 41")
    c2.metric("Capa 1 (Oculta)", "32 Neuronas", "Nodos 42 a 73 (ReLU)")
    c3.metric("Capa 2 (Oculta)", "16 Neuronas", "Nodos 74 a 89 (ReLU)")
    c4.metric("Capa 3 (Salida)", "1 Neurona", "Nodo 90 (Sigmoide)")

    st.markdown("---")

    if HAS_PLOTLY:
        # Construir coordenadas individuales para cada una de las 90 neuronas
        layers = [41, 32, 16, 1]
        x_coords = []
        y_coords = []
        node_colors = []
        node_hover_labels = []
        node_sizes = []

        color_palette = ['#0284C7', '#6366F1', '#8B5CF6', '#10B981']
        layer_names = ['Entrada (41)', 'Oculta 1 (32)', 'Oculta 2 (16)', 'Salida (1)']

        global_node_id = 1
        for layer_idx, num_nodes in enumerate(layers):
            y_offsets = np.linspace(-1.0, 1.0, num_nodes)
            for i in range(num_nodes):
                x_coords.append(layer_idx)
                y_coords.append(y_offsets[i])
                node_colors.append(color_palette[layer_idx])
                node_sizes.append(14 if layer_idx < 3 else 26)
                
                # Construir tooltip interactivo con pesos y sesgos
                hover_info = f"<b>Neurona #{global_node_id}</b><br>Capa: {layer_names[layer_idx]}"
                
                if weights_json and "layers" in weights_json:
                    if layer_idx == 0:
                        hover_info += "<br><i>Sin sesgo (Entrada directa)</i>"
                    else:
                        try:
                            layer_data = weights_json["layers"][layer_idx - 1]
                            bias_val = layer_data["biases"][i][0]
                            weights_to_node = layer_data["weights"][i]
                            
                            hover_info += f"<br><b>Sesgo (Bias):</b> {bias_val:.6f}"
                            hover_info += f"<br><b>Pesos Entrantes:</b> {len(weights_to_node)}"
                            
                            if len(weights_to_node) <= 16:
                                pesos_str = ", ".join([f"{w:.4f}" for w in weights_to_node])
                                hover_info += f"<br><b>Valores:</b> [{pesos_str}]"
                            else:
                                avg_w = np.mean(weights_to_node)
                                max_w = np.max(np.abs(weights_to_node))
                                hover_info += f"<br><b>Promedio W:</b> {avg_w:.6f}"
                                hover_info += f"<br><b>Max Abs W:</b> {max_w:.6f}"
                        except Exception as e:
                            hover_info += f"<br><i>Error leyendo pesos: {e}</i>"
                else:
                    hover_info += "<br><i>Pesos no cargados (entrena el modelo)</i>"
                
                node_hover_labels.append(hover_info)
                global_node_id += 1

        # Crear figura Plotly interactiva
        fig_nn = go.Figure()

        # Dibujar líneas de muestra de conexiones entre capas (arcos sinápticos)
        edge_x = []
        edge_y = []
        for l in range(len(layers) - 1):
            n1 = layers[l]
            n2 = layers[l + 1]
            y_offs1 = np.linspace(-1.0, 1.0, n1)
            y_offs2 = np.linspace(-1.0, 1.0, n2)

            step1 = max(1, n1 // 8)
            step2 = max(1, n2 // 6)
            for i in range(0, n1, step1):
                for j in range(0, n2, step2):
                    edge_x.extend([l, l + 1, None])
                    edge_y.extend([y_offs1[i], y_offs2[j], None])

        fig_nn.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(color='rgba(148, 163, 184, 0.15)', width=1),
            hoverinfo='none',
            name='Sinapsis (Pesos W)'
        ))

        # Dibujar los 90 nodos neuronas
        fig_nn.add_trace(go.Scatter(
            x=x_coords, y=y_coords,
            mode='markers',
            marker=dict(
                color=node_colors,
                size=node_sizes,
                line=dict(color='#FFFFFF', width=1.5)
            ),
            hovertext=node_hover_labels,
            hoverinfo='text',
            name='Neuronas (90 Total)'
        ))

        fig_nn.update_layout(
            title="Red Neuronal Artificial Completa C++ (90 Nodos Neuronas Dibujados)",
            xaxis=dict(
                tickmode='array',
                tickvals=[0, 1, 2, 3],
                ticktext=['Capa 0: Entrada (41)', 'Capa 1: Oculta (32)', 'Capa 2: Oculta (16)', 'Capa 3: Salida (1)'],
                showgrid=False, zeroline=False,
                range=[-0.2, 3.2]
            ),
            yaxis=dict(
                scaleanchor="x",
                scaleratio=1.8,
                showgrid=False, zeroline=False, showticklabels=False,
                range=[-1.1, 1.1]
            ),
            height=600,
            margin=dict(l=20, r=20, t=50, b=20),
            template="plotly_dark"
        )

        st.plotly_chart(fig_nn, use_container_width=True)
    else:
        st.info("Instala plotly con `pip install plotly` para ver el diagrama interactivo de los 90 nodos.")

# =========================================================
# TAB 2: SIMULADOR DE PRUEBAS DE ESTRÉS NIDS
# =========================================================
with tab2:
    st.subheader("⚡ Simulador de Inyección y Pruebas de Estrés NIDS")
    st.markdown("Genera ráfagas controladas de tráfico de red a partir del conjunto de test y comprueba la precisión y velocidad de clasificación de la DLL.")

    # 1. Parámetros de la Ráfaga (Burst)
    c_ctrl1, c_ctrl2 = st.columns(2)
    
    burst_size = c_ctrl1.selectbox(
        "📦 Tamaño de la Ráfaga (Total Paquetes):",
        options=[1, 10, 25, 50, 100],
        index=3,
        help="Cantidad total de paquetes de red a inyectar en esta prueba de estrés."
    )

    attack_count = c_ctrl1.slider(
        "🔥 Cantidad Total de Ataques Maliciosos:",
        min_value=0,
        max_value=burst_size,
        value=min(10, burst_size // 5),
        step=1,
        help="Especifica exactamente cuántos de los paquetes de la ráfaga serán intrusiones/ataques reales."
    )

    # Slider dependiente para los ataques conocidos (solo si hay ataques en la ráfaga)
    if attack_count > 0:
        known_attack_count = c_ctrl2.slider(
            "🛡️ Cantidad de Ataques Conocidos (Ya Entrenados):",
            min_value=0,
            max_value=attack_count,
            value=min(attack_count, attack_count // 2 + attack_count % 2),
            step=1,
            help="Cuántos de los ataques de la ráfaga serán de tipos conocidos (como Neptune, Portsweep)."
        )
    else:
        known_attack_count = 0
        c_ctrl2.write("🛡️ *Sin ataques maliciosos configurados*")

    # Calcular dinámicamente los ataques zero-day y paquetes normales
    zero_day_count = attack_count - known_attack_count
    normal_count = burst_size - attack_count

    c_ctrl2.info(f"📋 **Desglose de Ráfaga**: {normal_count} Normales | {known_attack_count} Conocidos | {zero_day_count} Zero-Days")

    btn_inject = st.button("🚀 Transmitir Ráfaga al Motor C++", type="primary", use_container_width=True)

    # 2. Espacios reservados para las métricas
    st.markdown("---")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    p_total = m_col1.empty()
    p_attack_inj = m_col2.empty()
    p_attack_det = m_col3.empty()
    p_latency_avg = m_col4.empty()

    p_total.markdown(f"<div class='metric-card'><b>Paquetes Inyectados</b><br><span style='font-size:1.6rem; color:#38BDF8;'>0 / {burst_size}</span></div>", unsafe_allow_html=True)
    p_attack_inj.markdown(f"<div class='metric-card'><b>Ataques Reales</b><br><span style='font-size:1.6rem; color:#E0E0E0;'>0</span></div>", unsafe_allow_html=True)
    p_attack_det.markdown(f"<div class='metric-card'><b>Ataques Detectados</b><br><span style='font-size:1.6rem; color:#00E676;'>0</span></div>", unsafe_allow_html=True)
    p_latency_avg.markdown(f"<div class='metric-card'><b>Latencia Media</b><br><span style='font-size:1.6rem; color:#8B5CF6;'>0.00 μs</span></div>", unsafe_allow_html=True)

    st.markdown("### 🖥️ Consola de Visualización en Tiempo Real")
    log_terminal = st.empty()
    log_terminal.markdown("<div class='terminal-box'>Esperando inyeccion de rafaga...</div>", unsafe_allow_html=True)

    if btn_inject:
        # Validaciones de seguridad en cantidad de datos disponibles
        if len(known_attack_pool) < known_attack_count:
            st.error(f"No hay suficientes muestras de ataques conocidos ({len(known_attack_pool)}) en kdd_test.csv.")
            st.stop()
        if len(zero_day_pool) < zero_day_count:
            st.error(f"No hay suficientes muestras de ataques zero-day ({len(zero_day_pool)}) en kdd_test.csv.")
            st.stop()
        if len(normal_pool) < normal_count:
            st.error(f"No hay suficientes muestras normales ({len(normal_pool)}) en kdd_test.csv.")
            st.stop()

        # Extraer las muestras
        normal_samples = random.sample(normal_pool, normal_count)
        known_samples = random.sample(known_attack_pool, known_attack_count)
        zero_day_samples = random.sample(zero_day_pool, zero_day_count)

        # Emparejar cada línea con su etiqueta real (0 = Normal, 1 = Ataque) y su categoría
        burst_pool = []
        for line in normal_samples:
            burst_pool.append((line, 0, "normal"))
        for line in known_samples:
            burst_pool.append((line, 1, "conocido"))
        for line in zero_day_samples:
            burst_pool.append((line, 1, "zero-day"))

        # Mezclar aleatoriamente el stream
        random.shuffle(burst_pool)

        # Variables de seguimiento
        detected_known = 0
        detected_zero_day = 0
        total_latency_us = 0.0
        log_lines = []

        # Barra de progreso
        prog_bar = st.progress(0)

        for idx, (csv_line, true_label, category) in enumerate(burst_pool):
            # Simular retardo de stream en tiempo real (50ms por paquete)
            time.sleep(0.05)

            # Extraer etiqueta de tipo de ataque del CSV original
            tokens = csv_line.split(',')
            attack_type = tokens[41]

            # Inferencia de baja latencia usando la DLL C++
            t_start = time.perf_counter()
            prob_threat = lib.predict_raw_packet(net_ptr, parser_ptr, csv_line.encode('utf-8'))
            t_end = time.perf_counter()

            # Medir latencia en microsegundos (μs)
            latency_us = (t_end - t_start) * 1_000_000
            total_latency_us += latency_us

            # Evaluar con el Umbral de Calibración
            classification = 1 if prob_threat >= decision_threshold else 0

            # Registrar detección
            if classification == 1:
                if true_label == 1:
                    if category == "conocido":
                        status_lbl = "<span style='color:#00E676; font-weight:bold;'>[ALERT-TP (Conocido)]</span>"
                        detected_known += 1
                    else:
                        status_lbl = "<span style='color:#AEEA00; font-weight:bold;'>[ALERT-TP (Zero-Day)]</span>"
                        detected_zero_day += 1
                else:
                    status_lbl = "<span style='color:#FF9100; font-weight:bold;'>[ALERT-FP]</span>"
            else:
                if true_label == 1:
                    if category == "conocido":
                        status_lbl = "<span style='color:#FF1744; font-weight:bold;'>[MISS-FN (Conocido)]</span>"
                    else:
                        status_lbl = "<span style='color:#D50000; font-weight:bold;'>[MISS-FN (Zero-Day)]</span>"
                else:
                    status_lbl = "<span style='color:#38BDF8;'>[ALLOW-TN]</span>"

            # Formatear la línea de log para la consola
            log_line = f"[{time.strftime('%H:%M:%S')}] Pkt #{idx+1:03d} | {status_lbl} " \
                       f"Protocolo: {tokens[1].upper()} | Amenaza: {prob_threat*100:5.1f}% | " \
                       f"Latencia: {latency_us:5.2f} μs | Tipo: {attack_type.upper()}"
            log_lines.append(log_line)

            # Actualizar barra de progreso y consola en tiempo real (últimos 8 paquetes)
            prog_bar.progress((idx + 1) / burst_size)
            recent_logs = log_lines[-8:]
            log_terminal.markdown(f"<div class='terminal-box'>{'<br>'.join(recent_logs)}</div>", unsafe_allow_html=True)

            # Actualizar tarjetas de métricas en tiempo real
            avg_lat = total_latency_us / (idx + 1)
            p_total.markdown(f"<div class='metric-card'><b>Paquetes Inyectados</b><br><span style='font-size:1.6rem; color:#38BDF8;'>{idx+1} / {burst_size}</span></div>", unsafe_allow_html=True)
            p_attack_inj.markdown(f"<div class='metric-card'><b>Ataques Reales</b><br><span style='font-size:1.6rem; color:#E0E0E0;'>{attack_count}</span></div>", unsafe_allow_html=True)
            p_attack_det.markdown(f"<div class='metric-card'><b>Ataques Detectados</b><br><span style='font-size:1.6rem; color:#00E676;'>{detected_known + detected_zero_day}</span></div>", unsafe_allow_html=True)
            p_latency_avg.markdown(f"<div class='metric-card'><b>Latencia Media</b><br><span style='font-size:1.6rem; color:#8B5CF6;'>{avg_lat:.2f} μs</span></div>", unsafe_allow_html=True)

        # Mostrar log de consola final completo
        log_terminal.markdown(f"<div class='terminal-box'>{'<br>'.join(log_lines)}</div>", unsafe_allow_html=True)

        # Mostrar reporte final de estrés en Streamlit
        st.markdown("---")
        st.markdown("### 📊 Reporte de la Prueba de Estrés NIDS")
        
        col_res1, col_res2, col_res3 = st.columns(3)
        
        # 1. Tasa de Detección de Ataques Conocidos
        if known_attack_count > 0:
            det_rate_known = (detected_known / known_attack_count) * 100.0
            known_str = f"{detected_known} / {known_attack_count} ({det_rate_known:.1f}%)"
        else:
            known_str = "0 / 0 (N/A)"
            
        col_res1.markdown(f"<div class='metric-card' style='border: 1px solid #00E676;'><b style='color:#00E676;'>Ataques Conocidos Interceptados</b><br><span style='font-size:1.8rem; color:#00E676; font-weight:bold;'>{known_str}</span></div>", unsafe_allow_html=True)
        
        # 2. Tasa de Detección de Ataques Zero-Day
        if zero_day_count > 0:
            det_rate_zd = (detected_zero_day / zero_day_count) * 100.0
            zd_str = f"{detected_zero_day} / {zero_day_count} ({det_rate_zd:.1f}%)"
        else:
            zd_str = "0 / 0 (N/A)"
            
        col_res2.markdown(f"<div class='metric-card' style='border: 1px solid #FF9100;'><b style='color:#FF9100;'>Ataques Zero-Day Interceptados</b><br><span style='font-size:1.8rem; color:#FF9100; font-weight:bold;'>{zd_str}</span></div>", unsafe_allow_html=True)
        
        # 3. Tasa de Detección Global
        total_attacks = known_attack_count + zero_day_count
        total_detected = detected_known + detected_zero_day
        if total_attacks > 0:
            det_rate_global = (total_detected / total_attacks) * 100.0
            global_str = f"{det_rate_global:.2f} %"
        else:
            global_str = "N/A"
            
        col_res3.markdown(f"<div class='metric-card' style='border: 1px solid #38BDF8;'><b style='color:#38BDF8;'>Tasa de Detección NIDS Global</b><br><span style='font-size:1.8rem; color:#38BDF8; font-weight:bold;'>{global_str}</span></div>", unsafe_allow_html=True)
        
        st.success(f"Prueba de estrés completada. Latencia de procesamiento nativa media: {total_latency_us/burst_size:.2f} microsegundos por paquete.")

        # Diagnóstico interpretativo senior
        if zero_day_count > 0 and detected_zero_day < zero_day_count:
            st.warning(f"💡 **Diagnóstico de Robustez**: Se observó una fuga de {zero_day_count - detected_zero_day} ataques de tipo Zero-Day. Esto ilustra el límite de los clasificadores basados en firmas de entrenamiento tradicionales ante patrones desconocidos.")
