# train_model.py

# 1. Importação das bibliotecas necessárias
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# 2. Definição de funções auxiliares
def get_season(month):
    """Retorna a estação do ano com base no mês."""
    # Estações para o Hemisfério Sul (Brasil)
    if month in [12, 1, 2]:
        return 1  # Verão
    elif month in [3, 4, 5]:
        return 2  # Outono
    elif month in [6, 7, 8]:
        return 3  # Inverno
    else:
        return 4  # Primavera

def main():
    """Função principal para treinar o modelo e salvá-lo."""
    # 3. Carregamento e pré-processamento dos dados
    print("Carregando o dataset 'household_power_consumption.csv'...")
    try:
        # Tenta carregar com separador ';' que é o comum para este dataset
        df = pd.read_csv("household_power_consumption.csv", sep=',')
    except Exception:
        try:
             # Tenta com ',' como fallback
            df = pd.read_csv("household_power_consumption.csv", sep=',')
        except FileNotFoundError:
            print("Erro: O arquivo 'household_power_consumption.csv' não foi encontrado.")
            print("Por favor, certifique-se de que o arquivo está no mesmo diretório que o script.")
            return
    
    print("Pré-processando os dados (isso pode levar alguns minutos)...")
    cols_to_numeric = [
        'Global_active_power', 'Global_reactive_power', 'Voltage',
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
    ]
    df[cols_to_numeric] = df[cols_to_numeric].apply(pd.to_numeric, errors='coerce')
    df.dropna(inplace=True)

    # 4. Engenharia de features
    print("Criando novas features...")
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df['Month'] = df['Datetime'].dt.month
    df['Season'] = df['Month'].apply(get_season)
    df['Day_of_Week'] = df['Datetime'].dt.dayofweek # Segunda=0, Domingo=6
    df['Hour_only'] = df['Datetime'].dt.hour
    
    # 5. Preparação para o modelo
    print("Separando os dados de treino e teste...")
    features = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3', 'Season', 'Hour_only', 'Day_of_Week']
    X = df[features]
    y = df['Global_active_power']
    
    # Usar uma amostra menor para acelerar o treinamento, se necessário
    # X_sample = X.sample(n=100000, random_state=42)
    # y_sample = y.loc[X_sample.index]
    # X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.3, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 6. Treinamento do modelo
    print("Treinando o modelo RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
    model.fit(X_train, y_train)
 
    # 7. Avaliação do modelo
    print("Avaliando o modelo...")
    y_pred = model.predict(X_test)
    print("\n--- Resultados da Avaliação do Modelo ---")
    print(f"R² (Coeficiente de Determinação): {r2_score(y_test, y_pred):.4f}")
    print(f"MSE (Erro Quadrático Médio): {mean_squared_error(y_test, y_pred):.4f}")

    # 8. Salvar o modelo treinado em um arquivo
    model_filename = 'power_consumption_model.joblib'
    print(f"\nSalvando o modelo em '{model_filename}'...")
    joblib.dump(model, model_filename)
    print("✅ Modelo salvo com sucesso!")

if __name__ == "__main__":
    main()