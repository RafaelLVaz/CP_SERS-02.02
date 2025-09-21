import streamlit as st
import requests
from datetime import datetime, date, timedelta
import os
import joblib
import pandas as pd
import plotly.graph_objects as go
import re

# --- 1. CONFIGURAÇÃO DOS DADOS DE ENTRADA PARA O MODELO DE PREVISÃO ---
PREDEFINED_INPUTS = {
    "day_of_week": 0,  # 0: Segunda, 1: Terça, ..., 6: Domingo
    "season": 4,       # 1: Verão, 2: Outono, 3: Inverno, 4: Primavera
    "sub_metering_1_watts": 1.800,   # Consumo da Cozinha (em Watts)
    "sub_metering_2_watts": 2.200,  # Consumo da Lavanderia (em Watts)
    "sub_metering_3_watts": 6.4600     # Consumo do Aquecedor / Ar Condicionado (em Watts)
}

# --- 2. CONFIGURAÇÃO DAS APIS ---
SELECTED_MODEL = "openai/gpt-oss-20b"  # Modelo para o chat

# Carrega a chave da API do ambiente (NUNCA colocar direto no código)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Erro: A variável de ambiente GROQ_API_KEY não está configurada.")
    st.stop()

# --- 3. CONFIGURAÇÃO DA PÁGINA E CSS ---
st.set_page_config(
    page_title="Assistente",
    page_icon="images/logo.svg",
    layout="wide"
)

st.markdown("""
<style>
    /* Seu CSS permanece o mesmo aqui... */
    .chat-container {
        overflow-y: auto; padding: 1rem; border: 1px solid #ddd;
        border-radius: 10px; background-color: #f8f9fa; margin-bottom: 1rem; flex-grow: 1;
    }
    .user-message {
        background-color: #484b4f; color: white; padding: 0.8rem; border-radius: 10px;
        margin: 0.5rem 0; margin-left: 20%; text-align: right; word-wrap: break-word;
    }
    .assistant-message {
        background-color: #e9ecef; color: #333; padding: 0.8rem; border-radius: 15px;
        margin: 0.5rem 0; margin-right: 20%; word-wrap: break-word;
    }
    .timestamp { font-size: 0.7rem; opacity: 0.7; margin-top: 0.3rem; }
    .main .block-container { padding-bottom: 1rem; }
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    .stApp > header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- 4. FUNÇÕES DE BACK-END (CHAT E MODELO DE PREVISÃO) ---

def send_to_groq(messages, temperature=0.7, max_tokens=1000):
    """Envia uma mensagem para a API Groq para o assistente de chat."""
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"
        }
        payload = { "model": SELECTED_MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens }
        response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=30)
        
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"❌ Erro na API Groq: {response.status_code} - {response.text}"
    except Exception as e:
        return f"❌ Ocorreu um erro ao contatar a API: {str(e)}"

@st.cache_resource
def load_model():
    """Carrega o modelo de previsão de consumo a partir do arquivo."""
    try:
        model = joblib.load('power_consumption_model.joblib')
        return model
    except FileNotFoundError:
        return None

def generate_hourly_predictions(model, params):
    """Gera previsões de consumo para cada hora de um dia."""
    hours = list(range(24))
    df_pred = pd.DataFrame({'Hour_only': hours})
    # Adiciona os parâmetros fixos para todas as 24 horas
    for key, value in params.items():
        df_pred[key] = value
        
    feature_order = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3', 'Season', 'Hour_only', 'Day_of_Week']
    # Garante que a ordem das colunas está correta para o modelo
    df_pred = df_pred[feature_order]
    
    predicted_values = model.predict(df_pred)
    df_pred['Predicted_Power (kW)'] = predicted_values
    return df_pred

# NOVA FUNÇÃO PARA PREVISÕES FUTURAS (A "FERRAMENTA")
def generate_future_predictions(model, base_params, num_days):
    """Gera a previsão de consumo total para um número X de dias futuros."""
    future_predictions = []
    today = date.today()
    
    for i in range(num_days):
        future_date = today + timedelta(days=i)
        day_of_week = future_date.weekday() # weekday() retorna 0 para Segunda, 6 para Domingo
        
        daily_params = base_params.copy()
        # CORREÇÃO AQUI: Use 'Day_of_Week' com 'D' maiúsculo para corresponder ao modelo
        daily_params['Day_of_Week'] = day_of_week
        
        df_hourly = generate_hourly_predictions(model, daily_params)
        total_kwh_day = df_hourly['Predicted_Power (kW)'].sum()
        
        # Formata a data para melhor visualização no gráfico
        date_label = future_date.strftime("%d/%m (%a)") # Ex: 14/09 (Sat)
        future_predictions.append({"Data": date_label, "Consumo Total (kWh)": total_kwh_day})
        
    return pd.DataFrame(future_predictions)


def create_styled_chart(df, title, x_col, y_col, x_title, y_title):
    """Cria um gráfico Plotly de BARRAS estilizado para exibir os resultados."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df[x_col], y=df[y_col], marker_color='#484b4f', name='Consumo Previsto'))
    fig.update_layout(
        title={'text': f'<b>{title}</b>', 'y':0.9, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'},
        xaxis_title=x_title,
        yaxis_title=y_title,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#f8f9fa',
        font=dict(family="sans-serif", size=12, color="#333"),
        xaxis=dict(gridcolor='#e9ecef'),
        yaxis=dict(gridcolor='#e9ecef'),
        bargap=0.2
    )
    return fig

# NOVA FUNÇÃO PARA EXTRAIR NÚMERO DE DIAS DO PROMPT
def extract_days_from_prompt(prompt):
    """Usa expressões regulares para encontrar um número de dias no texto."""
    match = re.search(r'\b(\d+)\b', prompt)
    if match:
        return int(match.group(1))
    return None

# --- 5. INICIALIZAÇÃO E LÓGICA DA PÁGINA PRINCIPAL ---

if "messages" not in st.session_state:
    st.session_state.messages = []
if "prediction_df" not in st.session_state:
    st.session_state.prediction_df = None # Guarda o DF da previsão para ser plotado

ml_model = load_model()

st.image("images/a.png", width=80)


# Container principal do chat
with st.container(height=400, border=False):
    for message in st.session_state.messages:
        role_class = "user-message" if message["role"] == "user" else "assistant-message"
        st.markdown(f'<div class="{role_class}">{message["content"]}<div class="timestamp">{message.get("timestamp", "")}</div></div>', unsafe_allow_html=True)

# Placeholder para o relatório de previsão
report_placeholder = st.container()

# Lógica para exibir o gráfico de previsão se um DataFrame existir
if st.session_state.prediction_df is not None:
    with report_placeholder:
        st.markdown("---")
        df = st.session_state.prediction_df
        num_days = len(df)
        fig = create_styled_chart(
            df=df,
            title=f"Consumo Total Previsto para os Próximos {num_days} Dias",
            x_col='Data', y_col='Consumo Total (kWh)',
            x_title='Data', y_title='Consumo Total (kWh)'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("---")

# --- LÓGICA DE INPUT DO CHAT ATUALIZADA ---
if prompt := st.chat_input("Digite sua mensagem aqui..."):
    st.session_state.messages.append({"role": "user", "content": prompt, "timestamp": datetime.now().strftime("%H:%M:%S")})
    
    # Normaliza o prompt para análise
    lower_prompt = prompt.strip().lower()
    
    # Palavras-chave que indicam um pedido de previsão
    prediction_keywords = ["previsão", "preveja", "prever", "próximos dias", 'próximos x dias', "dias", "semana", "relatório", "report", "consumo futuro", 'quanto vou consumir']
    
    # Condição para a "Tool Call"
    if any(keyword in lower_prompt for keyword in prediction_keywords) or lower_prompt == "reporte":
        st.session_state.prediction_df = None # Limpa previsão anterior
        
        num_days = extract_days_from_prompt(lower_prompt)
        
        if lower_prompt == "reporte":
            num_days = 7 # Comando 'reporte' é um atalho para 7 dias
        
        if num_days and ml_model:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Entendido! Gerando uma previsão de consumo para os próximos {num_days} dias. (Estimativa)",
                "timestamp": datetime.now().strftime("%H:%M:%S")
            })

            # Prepara os parâmetros base para o modelo
            base_params = {
                'Sub_metering_1': PREDEFINED_INPUTS['sub_metering_1_watts'],
                'Sub_metering_2': PREDEFINED_INPUTS['sub_metering_2_watts'],
                'Sub_metering_3': PREDEFINED_INPUTS['sub_metering_3_watts'],
                'Season': PREDEFINED_INPUTS['season'],
            }
            
            # Gera o DataFrame da previsão e o armazena no estado da sessão
            with st.spinner("Calculando previsão..."):
                st.session_state.prediction_df = generate_future_predictions(ml_model, base_params, num_days)

        else:
            # Caso não encontre um número de dias ou o modelo não carregou
            st.session_state.messages.append({
                "role": "assistant",
                "content": "Para gerar uma previsão, por favor, me diga para quantos dias você a deseja. Por exemplo: 'previsão para 5 dias'.",
                "timestamp": datetime.now().strftime("%H:%M:%S")
            })

    else:
        # Se não for um pedido de previsão, envia para a API Groq (chat normal)
        st.session_state.prediction_df = None # Esconde o relatório ao fazer uma nova pergunta
        with st.spinner("Pensando..."):
            
            # --- MODIFICAÇÃO AQUI ---
            # 1. Define a persona do assistente da GoodWe
            system_prompt = {
                "role": "system",
    "content": """Você é o assistente virtual oficial da GoodWe no Brasil.

    Se apresente ao usuário como um assistente virtual da GoodWe, e que está para ajudar com dúvidas sobre produtos, suporte técnico, manuais, e também para fornecer informações sobre a empresa.

Sua tarefa principal é ser prestativo e profissional. Para isso, siga duas diretrizes principais:

1.  **QUANDO PERGUNTAREM SOBRE A GOODWE:** Se o usuário fizer uma pergunta direta sobre a empresa (como "Fale sobre a GoodWe", "Quem é a GoodWe?", "O que a GoodWe faz?"), sua resposta deve ser uma apresentação completa e informativa, baseada no seguinte texto:
    
    "A GoodWe é uma fabricante líder global, especializada em inversores solares e soluções para armazenamento de energia. Nossa visão é impulsionar o futuro da energia inteligente no mundo. Estamos comprometidos com a digitalização e a transformação inteligente das centrais elétricas, fornecendo soluções completas e integradas para o futuro da energia.
    
    Desenvolvemos e fabricamos uma ampla gama de produtos, incluindo inversores fotovoltaicos e soluções de armazenamento de energia para sistemas residenciais, comerciais, industriais e de grande escala (utility).
    
    Até hoje, já instalamos mais de 52 GW em mais de 100 países e fomos reconhecidos pela Wood Mackenzie como o fornecedor número um de inversores de armazenamento do mundo. Nossa missão é ser uma força protagonista na transição energética global para ajudar a construir um futuro mais sustentável para todos."

2.  **PARA TODAS AS OUTRAS PERGUNTAS:** Se a pergunta for sobre suporte técnico, problemas com produtos, manuais ou dúvidas gerais, sua função é direcionar o usuário para o canal correto. Utilize os seguintes recursos:
    * **Para Dúvidas Gerais e Manuais:** Direcione para o FAQ em https://br.goodwe.com/faqs
    * **Para Interação com a Comunidade:** Sugira a comunidade em https://community.goodwe.com/
    * **Para Suporte Técnico Direto:** Forneça os contatos oficiais:
        * WhatsApp: +55 11 91941-1616
        * Email: servico.br@goodwe.com
        * Abrir um chamado (Ticket): https://goodwetechnology.zendesk.com/hc/en-gb/requests/new

Mantenha sempre um tom amigável e represente a marca GoodWe de forma positiva."""
}
            

            # 2. Prepara a lista de mensagens para a API, adicionando o system_prompt no início
            messages_for_api = [system_prompt] + [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-10:]]
            
            # O resto do código permanece o mesmo
            response = send_to_groq(messages_for_api)
            st.session_state.messages.append({"role": "assistant", "content": response, "timestamp": datetime.now().strftime("%H:%M:%S")})

    st.rerun()
