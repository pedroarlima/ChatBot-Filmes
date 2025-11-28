# ChatBot-Filmes: Sistema de Recomendação Híbrido (Neuro-Simbólico)

Este projeto foi desenvolvido no âmbito da disciplina de Inteligência Artificial (Doutoramento). Trata-se de um sistema de recomendação de filmes que combina **Redes Neurais Profundas (Deep Learning)** com **Processamento de Linguagem Natural (LLM)**.

O sistema opera em duas frentes:
1.  **Diagnóstico de Personalidade:** Infere traços psicológicos (Big Five) baseando-se em ratings de filmes.
2.  **Recomendação Contextual:** Sugere filmes baseados na navegação vetorial (Embeddings) e no perfil do utilizador.

---

## Estrutura dos Arquivos

### 1. Preparação e Treino (Offline)
Estes scripts devem ser executados uma vez para gerar os "cérebros" da IA.

* **`treinar_ia.py`**:
    * **Função:** Treina a Rede Neural de Recomendação (Arquitetura NCF - Neural Collaborative Filtering).
    * **Entrada:** `ratings.csv`, `movies.csv` (Dataset MovieLens).
    * **Saída:** `cerebro_filmes.pkl` (Contém os Embeddings/Vetores dos filmes).
* **`treinar_personalidade_real.py`**:
    * **Função:** Treina a Rede Neural de Perfil Comportamental (MLP - Multilayer Perceptron). Aprende a relação entre *gostar de certos filmes* e *traços de personalidade*.
    * **Entrada:** `ratings.csv`, `personality-data.csv` (Dataset Personality 2018).
    * **Saída:** `modelo_personalidade_real.keras` (Modelo treinado) e `config_filmes_perfil.pkl`.

### 2. O Núcleo do Sistema (Backend)
Arquivos que contêm a lógica de inteligência e comunicação.

* **`servicos_ia.py`**:
    * O "Maestro". Carrega os modelos treinados e conecta-se à API do Google Gemini.
    * Responsável pela lógica de "Memória de Conversa" e cálculo de similaridade vetorial (Cosseno).
* **`telegram_sender.py`**:
    * Utilitário simples para envio de mensagens para a API do Telegram.
* **`main.py`**:
    * Servidor Web (FastAPI). Recebe as mensagens do usuário via Webhook do Telegram e orquestra a resposta.

### 3. Interfaces de Usuário
* **Telegram Bot (via `main.py`)**: Interface de chat conversacional.
* **`teste_perfil_real.py`**: Interface de linha de comando (Terminal) para demonstrar o diagnóstico de personalidade e a integração com o recomendador.

### 4. Dados (Datasets)
* `movies.csv` & `ratings.csv`: Dados do MovieLens (Filmes e Notas).
* `personality-data.csv`: Dados do projeto Personality 2018[cite: 3].

---

## Fluxo de Execução (Passo a Passo)

Para colocar o projeto para rodar, siga esta ordem de execuçao:

### Passo 1: Instalação
Instale as dependências necessárias via terminal: 
pip install -r requirements.txt

Certifique-se de configurar o arquivo .env com as chaves TELEGRAM_BOT_TOKEN, GEMINI_API_KEY e Maps_API_KEY.

### Passo 2: Treinamento da Rede Neural de Filmes
Execute o script para criar o mapa vetorial dos filmes:
python treinar_ia.py

Aguarde a mensagem: "TREINO CONCLUÍDO! Arquivo 'cerebro_filmes.pkl' gerado."

### Passo 3: Treinamento da Rede Neural de Personalidade
Execute o script para ensinar a IA a detectar perfis psicológicos:
python treinar_personalidade_real.py

Aguarde a mensagem: "TREINO CONCLUÍDO! Modelo baseado nos dados gerado."

### Passo 4: Executar o Chatbot (Opção A - Telegram)
Inicie o servidor local:
uvicorn main:app --reload

Em um outro terminal, exponha a porta 8000 (usando ngrok) e configure o Webhook no Telegram.

### Passo 5: Executar Diagnóstico no Terminal (Opção B - Demo Rápida)
Para testar a lógica de personalidade sem usar o Telegram:
python teste_perfil_real.py

---

## Detalhes da Arquitetura Neural

### Modelo A: Recomendação (NCF)
Tipo: Neural Collaborative Filtering.
Camadas: Embedding Layers (50 dimensões) + Dot Product.
Objetivo: Transformar filmes e usuários em vetores matemáticos para cálculo de similaridade.

### Modelo B: Personalidade (Behavioral Profiling)
Tipo: Dense Feedforward Network (MLP).
Entrada: Vetor de ratings dos 20 filmes mais populares.
Ocultas: Camadas densas (64 e 32 neurônios) com ativação ReLU e Dropout (20%) para evitar overfitting.
Saída: 5 Neurônios (Sigmoid) representando os traços OCEAN (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) .

---

## Referências de Dados
MovieLens: GroupLens Research
Personality 2018: Nguyen, T.T., Maxwell Harper, F., Terveen, L. et al. Inf Syst Front (2018)



