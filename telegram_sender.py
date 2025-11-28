# telegram_sender.py
import os
import httpx
from dotenv import load_dotenv

load_dotenv()

class TelegramSender:
    """
    Classe responsável apenas por enviar mensagens de volta para o Telegram.
    """
    def __init__(self):
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        if not self.token:
            raise ValueError("TELEGRAM_BOT_TOKEN não configurado no .env")
        self.api_url = f"https://api.telegram.org/bot{self.token}"
        self.client = httpx.Client()

    def send_message(self, chat_id: int, message: str):
        endpoint = f"{self.api_url}/sendMessage"
        payload = {
            'chat_id': chat_id,
            'text': message,
            'parse_mode': 'Markdown' # Permite usar negrito com *texto*
        }
        try:
            response = self.client.post(endpoint, json=payload)
            response.raise_for_status()
            print(f"[Telegram] Mensagem enviada para {chat_id}.")
        except Exception as e:
            print(f"[Telegram] Erro ao enviar: {e}")

    def __del__(self):
        # Fecha a conexão ao desligar o bot
        if hasattr(self, 'client'):
            self.client.close()