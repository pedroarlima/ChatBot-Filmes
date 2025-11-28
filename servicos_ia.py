# servicos_ia.py
import os
import pickle
import google.generativeai as genai
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import json

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --- Carregamento da Rede Neural (Cérebro) ---
if not os.path.exists("cerebro_filmes.pkl"):
    raise FileNotFoundError("Execute 'treinar_ia.py' primeiro.")

with open("cerebro_filmes.pkl", "rb") as f:
    dados_ia = pickle.load(f)

EMBEDDINGS = dados_ia["embeddings"]
MAP_ID_TO_IDX = dados_ia["map_id_to_idx"]
MOVIES_DF = dados_ia["movies_df"]

# Modelo Gemini
gemini_model = genai.GenerativeModel(
    model_name="models/gemini-2.0-flash-lite",
    generation_config={"temperature": 0.4} # Um pouco mais criativo para perguntar
)

# --- Funções Auxiliares ---

def entender_gosto_usuario(texto_usuario: str) -> list:
    """Extrai exemplos de filmes da fala do usuário (para criar o vetor)."""
    prompt = f"""
    Analise a frase do usuário: "{texto_usuario}"
    Retorne APENAS um JSON array com 3 a 5 títulos de filmes (em Inglês) que tenham a 'vibe', gênero ou estilo descrito.
    Se não conseguir, retorne [].
    """
    try:
        # Forçamos JSON aqui na chamada para garantir
        response = gemini_model.generate_content(
            prompt, 
            generation_config={"response_mime_type": "application/json"}
        )
        return json.loads(response.text)
    except:
        return []

def buscar_vetor_do_filme(titulo_filme: str):
    """Busca o vetor matemático de um filme pelo título."""
    filme = MOVIES_DF[MOVIES_DF['title'].str.contains(titulo_filme, case=False, regex=False)]
    if len(filme) == 0: return None
    movie_id_real = filme.iloc[0]['movieId']
    if movie_id_real in MAP_ID_TO_IDX:
        return EMBEDDINGS[MAP_ID_TO_IDX[movie_id_real]]
    return None

# --- NOVAS FUNÇÕES ---

def gerar_pergunta_exploratoria(historico_frases: list) -> str:
    """
    Lê o que já foi conversado e gera uma pergunta subjetiva (não binária)
    para entender melhor o gosto do usuário.
    """
    contexto = " | ".join(historico_frases)
    
    prompt = f"""
    Você é um assistente de cinema curioso e empático.
    O histórico da conversa com o usuário é: "{contexto}"
    
    Sua tarefa:
    Com base no que ele já disse (ou se for o início), faça UMA pergunta curta e aberta para entender melhor o gosto dele.
    
    Regras:
    1. NÃO pergunte gêneros diretamente (ex: "Gosta de terror?").
    2. Pergunte sobre sensações, cenários, ritmos ou complexidade.
    3. Exemplos: "Prefere finais felizes ou aqueles que deixam a pensar?", "Prefere histórias rápidas ou lentas?", "Gosta de viajar para o futuro ou passado?".
    4. Seja curto.
    """
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except:
        return "Se tivesse que escolher um filme para viver dentro dele, qual seria?"

def recomendar_filmes_com_memoria(historico_frases: list):
    """
    Calcula a média dos vetores e retorna a recomendação final.
    """
    todos_vetores = []
    
    # Processa todo o histórico para criar o vetor médio
    for frase in historico_frases:
        sugestoes = entender_gosto_usuario(frase)
        for titulo in sugestoes:
            vetor = buscar_vetor_do_filme(titulo)
            if vetor is not None:
                todos_vetores.append(vetor)

    if not todos_vetores:
        # Se não entendeu nada, pede ajuda
        return "Ainda estou confuso. Pode citar um filme famoso que você adora?"

    # Média dos vetores (O Perfil do Usuário)
    vetor_usuario = np.mean(todos_vetores, axis=0)
    
    # Distância do Cosseno
    scores = np.dot(EMBEDDINGS, vetor_usuario)
    top_indices = np.argsort(scores)[::-1][:5]
    
    resposta = "Perfil Traçado! Aqui estão as recomendações:\n\n"
    for idx in top_indices:
        movie_id_real = [k for k, v in MAP_ID_TO_IDX.items() if v == idx][0]
        dados = MOVIES_DF[MOVIES_DF['movieId'] == movie_id_real].iloc[0]
        match = scores[idx] * 100
        resposta += f"*{dados['title']}*\n   Gênero: {dados['genres']}\n   Match: {match:.1f}%\n\n"
    
    resposta += "_Calculado via Rede Neural baseada nas suas respostas._"
    return resposta