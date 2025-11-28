# main.py
from fastapi import FastAPI, Response
from pydantic import BaseModel
from telegram_sender import TelegramSender
# Importamos as duas funções agora: perguntar e recomendar
from servicos_ia import recomendar_filmes_com_memoria, gerar_pergunta_exploratoria 

app = FastAPI(title="CineBot - Doutorado IA")
telegram_client = TelegramSender()

# Memória da conversa
conversa_usuarios = {}

# Quantas perguntas o bot faz antes de sugerir?
LIMITE_PERGUNTAS = 3 

class Chat(BaseModel):
    id: int
class Message(BaseModel):
    chat: Chat
    text: str | None = None
class TelegramUpdate(BaseModel):
    message: Message | None = None

@app.post("/webhook")
async def telegram_webhook(update: TelegramUpdate):
    if not update.message or not update.message.text:
        return Response(status_code=200)

    chat_id = update.message.chat.id
    texto = update.message.text
    
    # --- 1. Início ou Reset ---
    if texto == "/start" or texto == "/reset":
        conversa_usuarios[chat_id] = [] # Começa do zero
        
        msg_inicial = (
            "Olá! Sou um assistente neural de cinema.\n"
            "Para eu encontrar o filme perfeito, vou fazer-lhe algumas perguntas rápidas, ok?\n\n"
            "Primeira: *Como você está se sentindo hoje ou que tipo de emoção procura agora?*"
        )
        telegram_client.send_message(chat_id, msg_inicial)
        return Response(status_code=200)

    # --- 2. Fluxo de Conversa ---
    
    # Se o usuário caiu aqui sem dar /start, criamos a memória dele
    if chat_id not in conversa_usuarios:
        conversa_usuarios[chat_id] = []

    # Guarda a resposta do usuário na memória
    conversa_usuarios[chat_id].append(texto)
    
    passos_dados = len(conversa_usuarios[chat_id])
    
    print(f"[Chat {chat_id}] Passo {passos_dados}/{LIMITE_PERGUNTAS}. Texto: {texto}")

    # --- 3. Decisão: Perguntar ou Recomendar? ---
    
    if passos_dados < LIMITE_PERGUNTAS:
        # AINDA ESTAMOS NA FASE DE ENTREVISTA
        telegram_client.send_message(chat_id, "Deixa eu pensar aqui...")
        
        # O bot gera a próxima pergunta baseada no histórico
        nova_pergunta = gerar_pergunta_exploratoria(conversa_usuarios[chat_id])
        telegram_client.send_message(chat_id, nova_pergunta)
        
    else:
        # FASE DE RECOMENDAÇÃO (Já temos dados suficientes)
        telegram_client.send_message(chat_id, "Fazendo so uns cacuos aqui minha mene...")
        
        recomendacao = recomendar_filmes_com_memoria(conversa_usuarios[chat_id])
        telegram_client.send_message(chat_id, recomendacao)
        
        # Opcional: Limpar memória ou permitir continuar
        telegram_client.send_message(chat_id, "Se quiser recomeçar, digite /reset")

    return Response(status_code=200)