import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent

# Lê o .env da raiz do projeto. Variáveis já definidas no terminal têm prioridade.
load_dotenv(RAIZ / ".env")
# Uma chave vazia no .env esconderia outras credenciais (ex.: login via `ant auth login`).
if os.environ.get("ANTHROPIC_API_KEY") == "":
    del os.environ["ANTHROPIC_API_KEY"]
DIR_BRUTOS = RAIZ / "data" / "raw"
DIR_INDICE = RAIZ / "data" / "index"
ARQ_EMPRESAS = RAIZ / "empresas.yaml"

MODELO_LLM = os.getenv("RAG_MODELO", "claude-opus-5-5")
ESFORCO = os.getenv("RAG_ESFORCO", "medium")  # low | medium | high | xhigh | max

MODELO_EMBEDDING = os.getenv("RAG_EMBEDDING", "intfloat/multilingual-e5-base")
MODELO_RERANK = os.getenv("RAG_RERANK", "BAAI/bge-reranker-v2-m3")
# CPU por padrão: o backend Metal (mps) de versões recentes do PyTorch falha em macOS mais antigos.
DISPOSITIVO = os.getenv("RAG_DISPOSITIVO", "cpu")  # cpu | mps | cuda

TAMANHO_TRECHO = 1500  # caracteres
SOBREPOSICAO = 200

# Preço em US$ por milhão de tokens (entrada, saída), API da Anthropic, dez/2026.
PRECOS = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def custo_usd(modelo: str, entrada: int, saida: int) -> float | None:
    if modelo not in PRECOS:
        return None
    preco_entrada, preco_saida = PRECOS[modelo]
    return (entrada * preco_entrada + saida * preco_saida) / 1_000_000
