import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date, timedelta
import random
import joblib
import os

# --- 1. SEÇÃO DA IA INTEGRADA ---

PREDEFINED_INPUTS = {
    "season": 4,
    "sub_metering_1_watts": 1.12,
    "sub_metering_2_watts": 1.30,
    "sub_metering_3_watts": 3.46
}

@st.cache_resource
def load_model():
    model_path = 'power_consumption_model.joblib'
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Erro ao carregar o modelo: {e}")
            return None
    else:
        st.warning(f"Arquivo do modelo '{model_path}' não encontrado. O consumo será simulado.")
        return None

def generate_hourly_predictions(model, base_params, target_date):
    day_of_week = target_date.weekday()
    params = base_params.copy()
    params['Day_of_Week'] = day_of_week
    hours = list(range(24))
    df_pred = pd.DataFrame({'Hour_only': hours})
    for key, value in params.items():
        df_pred[key] = value
    feature_order = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3', 'Season', 'Hour_only', 'Day_of_Week']
    df_pred = df_pred.reindex(columns=feature_order)
    predicted_values = model.predict(df_pred)
    return predicted_values

@st.cache_data
def load_dashboard_data():
    ml_model = load_model()
    today = date.today()
    hours_of_day = pd.to_datetime(pd.Series(range(24)), unit='h').dt.strftime('%H:%M')

    if ml_model:
        base_params = {
            'Sub_metering_1': PREDEFINED_INPUTS['sub_metering_1_watts'],
            'Sub_metering_2': PREDEFINED_INPUTS['sub_metering_2_watts'],
            'Sub_metering_3': PREDEFINED_INPUTS['sub_metering_3_watts'],
            'Season': PREDEFINED_INPUTS['season'],
        }
        predicted_consumption = generate_hourly_predictions(ml_model, base_params, today)
    else:
        predicted_consumption = np.maximum(0.5, [random.uniform(0.5, 2.0) + (np.sin(h * np.pi / 24) * 2) for h in range(24)])

    simulated_production = [max(0, np.sin((h - 6) * np.pi / 12) * 3 + random.uniform(-0.3, 0.3)) if 6 <= h <= 18 else 0 for h in range(24)]

    df = pd.DataFrame({'time': hours_of_day, 'consumption': predicted_consumption, 'production': simulated_production})
    return df

# --- 2. CONFIGURAÇÃO DA PÁGINA E CSS ---
st.set_page_config(page_title="Análises", layout="wide", initial_sidebar_state="collapsed")
st.image("https://helte.com.br/wp-content/uploads/2024/05/Logo-Goodwe-Vermelha-e1716986463780.png", width=140)
st.markdown("""
<style>
    /* Seu CSS original completo aqui... */
    .stApp { background-color: white !important; }
    .main .block-container { padding-top: 1rem !important; max-width: 100% !important; }
    .section-title { color: #333333 !important; font-size: 1.1rem !important; font-weight: bold !important; margin: 15px 0 10px 0 !important; border-bottom: 1.8px solid #4f4c4c !important; padding-bottom: 5px !important; }
    .metric-card { background: #f8f9fa !important; border: 1px solid #e9ecef !important; border-left: 4px solid black !important; border-radius: 8px !important; padding: 12px !important; text-align: center !important; flex: 1 !important; margin-bottom: 10px; }
    .metric-value { color: black !important; font-size: 1.4rem !important; font-weight: bold !important; margin: 0 !important; }
    .metric-label { color: #666666 !important; font-size: 0.8rem !important; margin-top: 4px !important; }
</style>
""", unsafe_allow_html=True)

# --- 3. CONTEÚDO DO DASHBOARD ---

# Carregamento dos dados
daily_df = load_dashboard_data()

# (Seção de KPIs - sem alterações)

# Layout principal
col1, col2 = st.columns([2, 1])
with col1:
    st.markdown('<div class="section-title">Curva de Energia (Hoje)</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_df['time'], y=daily_df['consumption'], name='Consumo (IA)', mode='lines', line=dict(width=2.5, color='#4A4A4A'), fill='tozeroy', fillcolor='rgba(74, 74, 74, 0.2)'))
    fig.add_trace(go.Scatter(x=daily_df['time'], y=daily_df['production'], name='Produção (Simulada)', mode='lines', line=dict(width=2.5, color='#E52E2A'), fill='tozeroy', fillcolor='rgba(229, 46, 42, 0.2)'))
    fig.update_layout(height=280, margin=dict(l=40, r=40, t=40, b=40), template='plotly_white', legend=dict(orientation="h", y=1.02, x=0.5), yaxis_title="kW")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown('<div class="section-title">Resumo Hoje</div>', unsafe_allow_html=True)
    total_production_today = daily_df['production'].sum()
    total_consumption_today = daily_df['consumption'].sum()
    savings_today = total_production_today * 0.65
    st.markdown(f"""
    <div class="metric-card"><div class="metric-value">{total_production_today:.1f} kWh</div><div class="metric-label">Produção Total (Simulada)</div></div>
    <div class="metric-card"><div class="metric-value">{total_consumption_today:.1f} kWh</div><div class="metric-label">Consumo Total (IA)</div></div>
    <div class="metric-card"><div class="metric-value">R$ {savings_today:.2f}</div><div class="metric-label">Economia Estimada</div></div>
    """, unsafe_allow_html=True)

# ####################################################################
# ### INÍCIO DA SEÇÃO RESTAURADA ###
# ####################################################################

st.markdown('<div class="section-title">Performance Histórica</div>', unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Mensal", "Financeiro", "Impacto Ambiental"])

with tab1:
    months = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun', 'Jul', 'Ago', 'Set']
    production = [850, 920, 1050, 980, 890, 760, 820, 950, 1100]
    consumption = [650, 680, 720, 700, 650, 600, 580, 620, 680]
    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Bar(x=months, y=production, name='Produção', marker_color='#E52E2A'))
    fig_monthly.add_trace(go.Bar(x=months, y=consumption, name='Consumo', marker_color='#cccccc'))
    fig_monthly.update_layout(height=250, margin=dict(l=40, r=40, t=20, b=40), template='plotly_white', barmode='group', yaxis_title="kWh")
    st.plotly_chart(fig_monthly, use_container_width=True)

with tab2:
    # Dados que você queria de volta
    col_fin1, col_fin2, col_fin3 = st.columns(3)
    with col_fin1:
        st.markdown(f"""<div class="metric-card"><div class="metric-value">R$ 6.240</div><div class="metric-label">Economia Total</div></div>""", unsafe_allow_html=True)
    with col_fin2:
        st.markdown(f"""<div class="metric-card"><div class="metric-value">36 meses</div><div class="metric-label">⏱ROI Estimado</div></div>""", unsafe_allow_html=True)
    with col_fin3:
        st.markdown(f"""<div class="metric-card"><div class="metric-value">8.320 kWh</div><div class="metric-label">Total Gerado</div></div>""", unsafe_allow_html=True)

with tab3:
    total_generated_kwh = 8320
    total_co2_avoided_kg = total_generated_kwh * 0.0817
    equivalent_trees = total_co2_avoided_kg / 22
    col_imp1, col_imp2 = st.columns(2)
    with col_imp1:
        st.markdown(f"""<div class="metric-card"><div class="metric-value">{total_co2_avoided_kg / 1000:.2f} ton</div><div class="metric-label">🌍 Total de CO₂ Evitado</div></div>""", unsafe_allow_html=True)
    with col_imp2:
        st.markdown(f"""<div class="metric-card"><div class="metric-value">{equivalent_trees:.0f}</div><div class="metric-label">🌳 Árvores Equivalentes</div></div>""", unsafe_allow_html=True)

# ####################################################################
# ### FIM DA SEÇÃO RESTAURADA ###
# ####################################################################

# --- Footer ---
# (O footer permanece o mesmo)