# GoodWe’s Assistant

## Descrição do Projeto  
O **GoodWe’s Assistant** é uma aplicação interativa desenvolvida em **Python + Streamlit** que integra:  
- Um **modelo de Machine Learning (Random Forest Regressor)** para prever padrões de consumo de energia;  
- Um **LLM (GPT-oss:20b)** para interação em linguagem natural;  
- Uma interface **Dashboard** com visualização de dados de consumo e geração de energia;  
- Ferramentas de integração para relatórios de previsão de consumo futuro.  

O projeto foi desenvolvido como parte da disciplina **Modelagem Linear para Aprendizado de Máquina**, no **Desafio GoodWe - Solar Intelligence Challenge**.  

---

## Funcionalidades  
- Chat com Assistente Virtual: interação natural com o usuário sobre energia solar, produtos e previsões.  
- Previsões de Consumo: cálculo do consumo total (kWh) para os próximos X dias.  
- Dashboard Interativo: visualização gráfica de geração, consumo e economia.  
- Tool Calling Inteligente: detecção de intenções no chat para acionar o modelo de previsão automaticamente.  

---

## Estrutura do Repositório  
O repositório deve conter os seguintes elementos:  

```bash
/goodwe-assistant
│── app.py                       # Código principal (Streamlit + integração ML/LLM)
│── power_consumption_model.joblib  # Modelo treinado de previsão
│── requirements.txt              # Dependências do projeto
│── /images                       # Logos, ícones e imagens para o dashboard
│── /diagrams                     # Diagramas de arquitetura e fluxo de dados
│── /circuitos                    # Circuitos e esquemas elétricos do sistema FV
│── /scripts                      # Scripts auxiliares de pré-processamento e testes
│── README.md                     # Documentação do projeto
```

## Arquitetura do Sistema

O sistema é composto por cinco componentes principais:

GPT-oss:20b (Núcleo do Sistema) – processamento de linguagem natural e geração de insights.

Base de Conhecimento – diretrizes e contexto para o LLM.

Dados do Sistema Fotovoltaico – informações dinâmicas de produção e consumo.

Modelo IA (Random Forest Regressor) – análise preditiva do consumo.

Dashboard (Streamlit + Plotly) – visualização interativa das previsões e relatórios.

## Configuração e Execução
1. Clonar o Repositório
git clone https://github.com/seu-usuario/goodwe-assistant.git
cd goodwe-assistant

2. Criar Ambiente Virtual
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

3. Instalar Dependências
pip install -r requirements.txt

4. Configurar Variáveis de Ambiente

No terminal ou arquivo .env, defina:

export GROQ_API_KEY="SUA_KEY_AQUI" 
(link do site que gera a key: https://console.groq.com)

5. Rodar a Aplicação
streamlit run app.py

## Tecnologias Utilizadas

- Python 3.10+

- Streamlit – interface interativa

- Plotly – gráficos interativos

- Scikit-learn + Joblib – modelo de previsão

- GPT-oss:20b – modelo LLM open-source

- Requests – integração com API

Diagramas e Circuitos

# Equipe:

Rafael Vaz de Lima

Felipe Hui Hattori

André Martins
