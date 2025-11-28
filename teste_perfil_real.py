# teste_perfil_real.py
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
import os
import sys

# Importa o recomendador de filmes (opcional, para a parte final)
try:
    from servicos_ia import recomendar_filmes_com_memoria
except ImportError:
    pass

# --- Configurações ---
ARQUIVO_MOVIES = "movies.csv" # Usamos o do MovieLens para pegar os nomes

if not os.path.exists("modelo_personalidade_real.keras"):
    print("ERRO: Rode 'treinar_personalidade_real.py' primeiro!")
    sys.exit()

print("Carregando Modelo Neural da Personalidade...")
model = tf.keras.models.load_model("modelo_personalidade_real.keras")

with open("config_filmes_perfil.pkl", "rb") as f:
    lista_ids_filmes = pickle.load(f)

# Carrega nomes dos filmes para exibir bonito
df_titulos = pd.read_csv(ARQUIVO_MOVIES)
def get_nome_filme(movie_id):
    linha = df_titulos[df_titulos['movieId'] == movie_id]
    if not linha.empty:
        return linha.iloc[0]['title']
    return f"Filme ID {movie_id}"

TRACOS = ["Abertura (Openness)", "Amabilidade", "Estabilidade Emocional", "Organização", "Extroversão"]

def diagnostico_interativo():
    print("\n" + "="*60)
    print("DIAGNÓSTICO DE PERSONALIDADE VIA PREFERÊNCIAS DE CINEMA")
    print("A nossa Rede Neural encontrou padrões entre filmes e personalidade")
    print("Avalie os seguintes filmes de 0 a 5 (0 = Não vi/Neutro)")
    print("="*60 + "\n")
    
    notas_usuario = []
    
    # Vamos perguntar apenas sobre os filmes que a Rede Neural aprendeu
    for movie_id in lista_ids_filmes:
        nome = get_nome_filme(movie_id)
        while True:
            try:
                nota = float(input(f"Que nota dá para '{nome}'? (0-5): "))
                if 0 <= nota <= 5:
                    notas_usuario.append(nota)
                    break
                else:
                    print("Por favor, entre 0 e 5.")
            except ValueError:
                print("Digite um número.")
    
    # Previsão
    entrada_vetor = np.array([notas_usuario])
    predicao = model.predict(entrada_vetor, verbose=0)[0]
    
    # Resultado
    print("\nSEU PERFIL CALCULADO (Baseado nos seus ratings):")
    perfil_dict = {}
    
    for i, traco in enumerate(TRACOS):
        # Desnormalizar (voltar para escala 1-7 aprox, ou manter % 0-1)
        valor = predicao[i]
        perfil_dict[traco] = valor
        barra = "|" * int(valor * 20)
        print(f"{traco.ljust(25)}: {valor:.2f} | {barra}")

    # Explicação para o usuário
    print("\nO QUE ISTO SIGNIFICA?")
    if perfil_dict["Abertura (Openness)"] > 0.6:
        print("- Sua preferência por filmes sugere alta 'Abertura': Gosto por complexidade.")
    if perfil_dict["Extroversão"] > 0.6:
        print("- Seus ratings indicam alta 'Extroversão': Energia e ação.")
    if perfil_dict["Estabilidade Emocional"] < 0.5:
        print("- O modelo detectou padrões associados a alta sensibilidade emocional.")

    # Conexão com o Chatbot de Recomendação
    print("\nEnviando este perfil para o Modeo de Recomendação...")
    
    # Criamos um "contexto" baseado na personalidade descoberta para guiar o chatbot
    frase_contexto = "O meu perfil psicológico indica: "
    if perfil_dict["Abertura (Openness)"] > 0.6: frase_contexto += "Gosto de novidades e filmes complexos. "
    if perfil_dict["Extroversão"] > 0.6: frase_contexto += "Gosto de agitação e temas sociais. "
    if perfil_dict["Estabilidade Emocional"] < 0.5: frase_contexto += "Prefiro evitar stress excessivo, quero finais felizes. "
    
    #print(f"(Contexto gerado: '{frase_contexto}')")
    
    # Aqui chamamos o recomendador do exercício anterior (se disponível)
    try:
        from servicos_ia import recomendar_filmes_com_memoria
        print("\n--- RECOMENDAÇÃO FINAL ---")
        # Passamos a lista de filmes que ele avaliou bem + o perfil psicológico
        filmes_que_gostou = [get_nome_filme(lista_ids_filmes[i]) for i, n in enumerate(notas_usuario) if n >= 4]
        historico = [f"Eu gosto muito de: {', '.join(filmes_que_gostou)}", frase_contexto]
        
        resp = recomendar_filmes_com_memoria(historico)
        print(resp)
    except Exception as e:
        print("Não foi possível conectar ao modeo que recomenda filmes:", e)

if __name__ == "__main__":
    diagnostico_interativo()