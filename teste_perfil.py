# teste_perfil.py
import tensorflow as tf
import pickle
import numpy as np
import os
import sys

# Tenta importar o recomendador de filmes do outro arquivo
# Certifique-se que servicos_ia.py e cerebro_filmes.pkl estão na mesma pasta
try:
    from servicos_ia import recomendar_filmes_com_memoria
    TEM_RECOMENDADOR = True
except ImportError:
    print("Aviso: 'servicos_ia.py' não encontrado. Rodando apenas modo diagnóstico.")
    TEM_RECOMENDADOR = False

# --- Carregar Modelo de Personalidade ---
if not os.path.exists("modelo_personalidade.keras"):
    print("ERRO: Execute 'treinar_personalidade.py' primeiro!")
    sys.exit()

print("Carregando Rede Neural de Personalidade...")
model = tf.keras.models.load_model("modelo_personalidade.keras")
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Traços definidos no README.txt
TRACOS = [
    "Openness (Abertura)", 
    "Agreeableness (Amabilidade)", 
    "Emotional Stability", 
    "Conscientiousness (Organização)", 
    "Extraversion"
]

def prever_personalidade(texto):
    vetor = vectorizer.transform([texto]).toarray()
    # Retorna array de 5 números entre 0 e 1
    predicao = model.predict(vetor, verbose=0)[0] 
    return predicao

def entrevista_linha_de_comando():
    print("\n" + "="*60)
    print("BEM-VINDO AO CHATBOT QUE TE RECOMENDA FILMES BASEADO NA SUA PERSONALIDADE")
    print("Vou fazer algumas perguntas para entender quem você é, ok?")
    print("Responda com sinceridade (frases completas ajudam mais).")
    print("="*60 + "\n")
    
    perguntas = [
        "1. Como você descreveria o seu fim de semana perfeito? (Gosta de sair, ler, festas?)",
        "2. Como você lida com imprevistos ou bagunça no seu dia a dia?",
        "3. Você se considera uma pessoa que gosta de artes e ideias novas, ou prefere o prático?"
    ]
    
    respostas_usuario = []
    
    for p in perguntas:
        print(p)
        resp = input(">> ")
        respostas_usuario.append(resp)
        print("-" * 30)
    
    # Junta tudo para análise psicológica
    texto_total = " ".join(respostas_usuario)
    
    print("\nProcessando seus dados na Rede Neural...")
    perfil = prever_personalidade(texto_total)
    
    # --- Mostrar Resultado Visual ---
    print("\nSEU PERFIL NEURAL (Baseado no Dataset Personality 2018):")
    
    perfil_dict = {}
    for i, traco in enumerate(TRACOS):
        valor = perfil[i]
        perfil_dict[traco] = valor
        # Cria uma barra visual
        barra = "|" * int(valor * 20) 
        print(f"{traco.ljust(30)}: {valor:.2f} | {barra}")
        
    # --- A Mágica: Conectar Personalidade -> Gênero de Filme ---
    # Aqui fazemos uma "tradução" dos traços para gêneros
    print("\nINTERPRETAÇÃO PARA O CINEMA:")
    generos_sugeridos = []
    
    # Lógica baseada em psicologia dos traços
    if perfil_dict["Openness (Abertura)"] > 0.6:
        print("- Alta Abertura: Você deve gostar de filmes Complexos, Sci-Fi ou Documentários.")
        generos_sugeridos.append("Sci-Fi")
        generos_sugeridos.append("Fantasy")
    
    if perfil_dict["Extraversion"] > 0.6:
        print("- Alta Extroversão: Filmes de Ação e Comédia combinam com sua energia.")
        generos_sugeridos.append("Action")
        generos_sugeridos.append("Adventure")
    elif perfil_dict["Extraversion"] < 0.4:
        print("- Introversão: Talvez dramas intimistas ou suspense.")
        generos_sugeridos.append("Thriller")
        generos_sugeridos.append("Mystery")

    if perfil_dict["Emotional Stability"] < 0.4:
        print("- Baixa Estabilidade (Stress): Talvez evitar terror pesado? Sugiro algo para relaxar ou Catarse (Drama).")
        generos_sugeridos.append("Drama")
    
    # --- Chamada ao OUTRO modelo (Recomendador de Filmes) ---
    if TEM_RECOMENDADOR and generos_sugeridos:
        print("\nConsultando o 'Cérebro de Filmes' com essas dicas...")
        
        # Criamos uma frase artificial baseada na personalidade para alimentar o LLM
        frase_sintetica = f"Eu gosto de filmes dos gêneros {', '.join(generos_sugeridos)}."
        if perfil_dict["Openness (Abertura)"] > 0.6:
            frase_sintetica += " Gosto de histórias criativas e diferentes."
        
        # Adiciona ao histórico (simulando que o usuário disse isso)
        recomendacao = recomendar_filmes_com_memoria(respostas_usuario + [frase_sintetica])
        
        print("\n" + "="*20 + " RESULTADO FINAL " + "="*20)
        print(recomendacao)
    else:
        print("\n(Não consegui conectar ao servicos_ia.py para dar filmes específicos, mas o perfil está traçado!)")

if __name__ == "__main__":
    entrevista_linha_de_comando()