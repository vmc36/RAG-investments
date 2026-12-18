"""Configurações do sistema (uma por linha da tabela de avaliação) e o fluxo pergunta -> resposta."""
from dataclasses import dataclass

from .busca import Buscador, Resultado
from .resposta import RespostaGerada, Verificacao, gerar_resposta, verificar_numeros


@dataclass(frozen=True)
class Config:
    descricao: str
    contexto: bool = True
    indice: str = "tabelas"        # "texto" | "tabelas"
    estrategia: str = "hibrida"    # "vetorial" | "bm25" | "hibrida"
    filtros: bool = True
    rerank: bool = False
    k: int = 8


# Cada configuração muda uma coisa em relação à anterior.
CONFIGS: dict[str, Config] = {
    "llm_sozinho": Config("Claude sem RAG", contexto=False),
    "rag_simples": Config("RAG simples: texto puro + busca vetorial",
                          indice="texto", estrategia="vetorial", filtros=False),
    "tabelas": Config("+ extração de tabelas e cabeçalho por trecho",
                      indice="tabelas", estrategia="vetorial", filtros=False),
    "hibrida": Config("+ busca híbrida (BM25 + vetorial)",
                      indice="tabelas", estrategia="hibrida", filtros=False),
    "filtros": Config("+ filtro por empresa e período",
                      indice="tabelas", estrategia="hibrida", filtros=True),
    "rerank": Config("+ reranking",
                     indice="tabelas", estrategia="hibrida", filtros=True, rerank=True),
}
PADRAO = "rerank"


@dataclass
class Resposta:
    gerada: RespostaGerada
    recuperados: list[Resultado]
    verificacao: Verificacao


class Pipeline:
    def __init__(self):
        self._embedder = None
        self._buscadores: dict[str, Buscador] = {}

    def buscador(self, indice: str) -> Buscador:
        if indice not in self._buscadores:
            if self._embedder is None:
                from .embeddings import Embedder

                self._embedder = Embedder()
            self._buscadores[indice] = Buscador.do_disco(indice, self._embedder)
        return self._buscadores[indice]

    def responder(self, pergunta: str, config: Config, modelo: str | None = None) -> Resposta:
        if not config.contexto:
            gerada = gerar_resposta(pergunta, None, modelo)
            return Resposta(gerada, [], verificar_numeros(gerada.resposta, [], pergunta))
        recuperados = self.buscador(config.indice).buscar(
            pergunta, k=config.k, estrategia=config.estrategia,
            usar_filtros=config.filtros, rerank=config.rerank,
        )
        gerada = gerar_resposta(pergunta, [r.trecho for r in recuperados], modelo)
        return Resposta(gerada, recuperados, verificar_numeros(gerada.resposta, gerada.citados, pergunta))
