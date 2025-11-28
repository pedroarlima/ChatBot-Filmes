# treinar_personalidade_real.py
import pandas as pd
import numpy as np
import tensorflow as tf
#from tensorflow.keras import layers, models
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
import pickle
import os

# --- 1. CONFIGURAÇÕES ---
ARQUIVO_RATINGS = "ratings_persona.csv"
ARQUIVO_PERSONALIDADE = "personality-data.csv"
# Vamos focar nos X filmes mais avaliados para criar um vetor de entrada fixo
TOP_N_FILMES = 20 

def carregar_e_processar_dados():
    print("--- 1. Carregando dados ... ---")
    
    # Carrega as avaliações
    df_ratings = pd.read_csv(ARQUIVO_RATINGS) # Colunas: userId, movieId, rating, tstamp
    
    # Carrega a personalidade (Remove duplicatas de usuário se houver)
    df_pers = pd.read_csv(ARQUIVO_PERSONALIDADE) # Colunas: userid, openness, agreeableness, etc...
    df_pers = df_pers.drop_duplicates(subset=['userid'])
    
    # --- FILTRAGEM DOS FILMES MAIS POPULARES ---
    # Para a IA funcionar, todos os usuários de treino precisam ter o mesmo "tamanho" de entrada.
    # Vamos pegar os filmes que aparecem mais vezes.
    top_movies = df_ratings['movieId'].value_counts().head(TOP_N_FILMES).index.tolist()
    
    print(f"Filtrando pelos {TOP_N_FILMES} filmes mais populares do dataset.")
    
    # Filtra o dataframe de ratings para manter apenas esses filmes
    df_ratings_top = df_ratings[df_ratings['movieId'].isin(top_movies)]
    
    # --- PIVOT TABLE (Matriz de Usuário x Filme) ---
    # Transforma linhas em colunas. Se o usuário não viu, preenchemos com 0 (neutro/não visto).
    user_movie_matrix = df_ratings_top.pivot_table(index='userid', columns='movieId', values='rating').fillna(0)
    
    # Agora cruzamos com a tabela de personalidade
    # O index da matrix é o userId. Vamos fazer o merge.
    dados_completos = pd.merge(user_movie_matrix, df_pers, left_index=True, right_on='userid')
    
    print(f"Dados prontos: {len(dados_completos)} usuários encontrados com ratings e personalidade.")
    
    return dados_completos, top_movies

def criar_modelo_neural(input_shape):
    print("\n--- 2. Construindo a Rede Neural ---")
    model = models.Sequential()
    
    # Entrada: Vetor com as notas dos 20 filmes
    model.add(layers.Input(shape=(input_shape,)))
    
    # Camadas Ocultas: Aprendem a relação entre GOSTO DE FILME e PERSONALIDADE
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dropout(0.2)) # Evita decorar
    model.add(layers.Dense(32, activation='relu'))
    
    # Saída: 5 Neurônios (um para cada traço OCEAN)
    # Usamos 'sigmoid' para manter entre 0 e 1
    model.add(layers.Dense(5, activation='sigmoid'))
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def treinar():
    # 1. Prepara os dados
    df, lista_filmes_id = carregar_e_processar_dados()
    
    # Separa Entrada (X) e Saída (Y)
    # X são as colunas dos filmes (os IDs dos top filmes)
    X = df[lista_filmes_id].values
    
    # Y são as colunas de personalidade. 
    # O README diz que é escala 1 a 7. Vamos normalizar para 0 a 1 dividindo por 7.
    colunas_alvo = [' openness', ' agreeableness', ' emotional_stability', ' conscientiousness', ' extraversion']
    # Nota: Verifique se os nomes das colunas no seu CSV têm espaços no início (é comum em CSVs). 
    # Tentei prever isso com os espaços, mas se der erro, ajustamos.
    
    # Limpeza dos nomes das colunas (remove espaços extras caso existam)
    df.columns = df.columns.str.strip()
    colunas_alvo_limpas = [c.strip() for c in colunas_alvo]
    
    Y = df[colunas_alvo_limpas].values / 7.0 # Normalização
    
    # 2. Cria e Treina Modelo
    modelo = criar_modelo_neural(len(lista_filmes_id))
    print("\nlista_filmes_id :", (len(lista_filmes_id)))
    print("\n--- 3. Treinando com os dados ... ---")
    modelo.fit(X, Y, epochs=50, batch_size=16, validation_split=0.2, verbose=1)
    
    # 3. Salvar
    modelo.save("modelo_personalidade_real.keras")
    
    # Salvamos também a lista dos IDs dos filmes para saber o que perguntar no chat
    with open("config_filmes_perfil.pkl", "wb") as f:
        pickle.dump(lista_filmes_id, f)
        
    print("\nTREINO CONCLUÍDO! Modelo baseado nos dados gerado com sucesso!")

if __name__ == "__main__":
    treinar()