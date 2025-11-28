# treinar_personalidade.py
import numpy as np
import pandas as pd
import tensorflow as tf
#from tensorflow.keras import layers, models
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os

# --- Configurações ---
ARQUIVO_MODELO = "modelo_personalidade.keras"
ARQUIVO_VETORIZADOR = "vectorizer.pkl"

def gerar_dados_simulados():
    """
    Gera dados para TREINAR a rede a associar TEXTO aos 5 TRAÇOS do dataset Personality 2018.
    (Como o dataset original foca em notas de filmes, simulamos a parte textual 
    para o chatbot funcionar didaticamente).
    """
    print("--- Gerando dados de treino baseados nos traços do dataset Personality 2018... ---")
    
    dados = [
        # Texto (Frase do usuário)  ->  [Openness, Agreeableness, Emot. Stability, Conscientiousness, Extraversion]
        # Escala normalizada de 0 a 1 (onde 1 equivale ao 7 do README e 0 ao 1)
        
        # Pessoas Abertas (Openness) e Artísticas
        ("Adoro arte abstrata e museus", [0.9, 0.5, 0.5, 0.5, 0.5]),
        ("Quero aprender coisas novas e viajar", [0.9, 0.6, 0.7, 0.4, 0.6]),
        ("Prefiro rotina e coisas conhecidas", [0.1, 0.5, 0.6, 0.8, 0.4]), # Baixa Openness
        
        # Pessoas Amáveis (Agreeableness)
        ("Gosto de ajudar os outros e sou simpático", [0.5, 0.9, 0.6, 0.5, 0.6]),
        ("As pessoas me irritam, prefiro ficar só", [0.4, 0.1, 0.4, 0.5, 0.2]), # Baixa Agreeableness
        
        # Estabilidade Emocional (Emotional Stability)
        # Nota do README: 1=Stress, 7=Sem Stress.
        ("Estou muito ansioso e estressado", [0.5, 0.5, 0.1, 0.5, 0.4]), # Baixa estabilidade
        ("Sou muito calmo e nada me abala", [0.5, 0.6, 0.9, 0.6, 0.5]), # Alta estabilidade
        
        # Conscienciosidade (Conscientiousness - Organização)
        ("Tenho tudo planejado na minha agenda", [0.4, 0.5, 0.7, 0.9, 0.4]),
        ("Sou bagunçado e deixo tudo para depois", [0.6, 0.4, 0.5, 0.1, 0.6]), # Baixa
        
        # Extroversão (Extraversion)
        ("Adoro festas e conhecer gente nova", [0.7, 0.7, 0.8, 0.3, 0.9]),
        ("Sou tímido e prefiro ler um livro em casa", [0.6, 0.6, 0.6, 0.5, 0.1]) # Baixa
    ]
    
    # Multiplicamos os dados para ter volume para a Rede Neural aprender
    textos = [item[0] for item in dados] * 50
    labels = [item[1] for item in dados] * 50
    
    return textos, np.array(labels)

def treinar():
    # 1. Obter dados
    textos, y_train = gerar_dados_simulados()
    
    # 2. Vetorização (Transformar palavras em números)
    # Usamos TF-IDF: conta a frequência e importância das palavras
    print("--- Vetorizando textos... ---")
    vectorizer = TfidfVectorizer(max_features=1000)
    X_train = vectorizer.fit_transform(textos).toarray()
    
    # 3. Criar a Rede Neural
    print("--- Construindo a Rede Neural... ---")
    model = models.Sequential()
    
    # Camada de Entrada: Recebe o vetor de palavras
    model.add(layers.Input(shape=(X_train.shape[1],)))
    
    # Camadas Ocultas (O "Cérebro"): 
    # 'relu' é a função de ativação padrão para aprender padrões complexos
    model.add(layers.Dense(32, activation='relu'))
    model.add(layers.Dropout(0.2)) # Ajuda a evitar "decoreba" (overfitting)
    
    # Camada de Saída: 5 Neurônios (Um para cada traço do README)
    # 'sigmoid' força a saída a ser entre 0 e 1 (0% a 100%)
    model.add(layers.Dense(5, activation='sigmoid'))
    
    # Compilar
    model.compile(optimizer='adam', loss='mse', metrics=['accuracy'])
    
    # 4. Treinar
    print("--- Iniciando Treinamento (Epochs)... ---")
    model.fit(X_train, y_train, epochs=20, verbose=1)
    
    # 5. Salvar
    print("--- Salvando Modelo... ---")
    model.save(ARQUIVO_MODELO)
    with open(ARQUIVO_VETORIZADOR, "wb") as f:
        pickle.dump(vectorizer, f)
        
    print("Treino Concluído! O modelo aprendeu a classificar personalidade!")

if __name__ == "__main__":
    treinar()