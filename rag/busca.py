"""Busca vetorial, BM25, híbrida (RRF), filtros por empresa/período e reranking."""
import math
import re
from dataclasses import dataclass
from itertools import product

import numpy as np

from .config import DISPOSITIVO, MODELO_RERANK
from .empresas import Filtros, detectar_filtros, normalizar
from .ingestao import Trecho

RRF_K = 60          # constante padrão do Reciprocal Rank Fusion
CANDIDATOS = 50     # quantos itens de cada ranking entram na fusão


def tokenizar(texto: str) -> list[str]:
    return re.findall(r"\w+", normalizar(texto))


@dataclass
class Resultado:
    trecho: Trecho
    score: float


class Buscador:
    def __init__(self, trechos: list[Trecho], matriz: np.ndarray, embedder):
        from rank_bm25 import BM25Okapi

        self.trechos = trechos
        self.matriz = matriz
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenizar(t.texto) for t in trechos])
        self._reranker = None

    @classmethod
    def do_disco(cls, modo: str, embedder) -> "Buscador":
        from .indexar import carregar_indice

        trechos, matriz, meta = carregar_indice(modo)
        if meta["embedding"] != embedder.nome:
            raise ValueError(f"Índice '{modo}' foi gerado com {meta['embedding']}, mas o embedder é {embedder.nome}")
        return cls(trechos, matriz, embedder)

    # -- rankings ---------------------------------------------------------

    def _indices_filtrados(self, empresa: str | None, periodo: str | None, anos: set[str]) -> np.ndarray:
        idx = [
            i for i, t in enumerate(self.trechos)
            if (empresa is None or t.empresa == empresa)
            and (periodo is None or t.periodo == periodo)
            and (periodo is not None or not anos or t.periodo[-2:] in anos)
        ]
        return np.array(idx, dtype=int)

    def _ranking_vetorial(self, vetor: np.ndarray, idx: np.ndarray) -> list[int]:
        scores = self.matriz[idx] @ vetor
        return [int(idx[i]) for i in np.argsort(-scores)[:CANDIDATOS]]

    def _ranking_bm25(self, pergunta: str, idx: np.ndarray) -> list[int]:
        scores = self.bm25.get_scores(tokenizar(pergunta))[idx]
        return [int(idx[i]) for i in np.argsort(-scores)[:CANDIDATOS]]

    def _fundir(self, *rankings: list[int]) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for ranking in rankings:
            for posicao, i in enumerate(ranking):
                scores[i] = scores.get(i, 0.0) + 1 / (RRF_K + posicao + 1)
        return sorted(scores.items(), key=lambda par: -par[1])

    def _rerank(self, pergunta: str, candidatos: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(MODELO_RERANK, device=DISPOSITIVO)
        scores = self._reranker.predict([(pergunta, self.trechos[i].texto) for i, _ in candidatos])
        return sorted(((i, float(s)) for (i, _), s in zip(candidatos, scores)), key=lambda par: -par[1])

    # -- busca ------------------------------------------------------------

    def buscar(self, pergunta: str, k: int = 8, estrategia: str = "hibrida",
               usar_filtros: bool = True, rerank: bool = False) -> list[Resultado]:
        """Retorna até k trechos (mais, se a pergunta compara várias empresas/períodos).

        Com filtros, cada combinação empresa x período detectada na pergunta é
        buscada separadamente. Assim uma pergunta que compara 4 empresas traz
        trechos das 4, em vez de 8 trechos da empresa mais "parecida" com a pergunta.
        """
        if estrategia not in ("vetorial", "bm25", "hibrida"):
            raise ValueError("estrategia deve ser vetorial, bm25 ou hibrida")
        filtros = detectar_filtros(pergunta) if usar_filtros else Filtros()
        grupos = list(product(sorted(filtros.empresas) or [None], sorted(filtros.periodos) or [None]))
        k_grupo = k if len(grupos) == 1 else max(2, math.ceil(k / len(grupos)))
        vetor = self.embedder.pergunta(pergunta) if estrategia != "bm25" else None

        resultados, vistos = [], set()
        for empresa, periodo in grupos:
            idx = self._indices_filtrados(empresa, periodo, filtros.anos if usar_filtros else set())
            if len(idx) == 0:
                continue
            rankings = []
            if estrategia in ("vetorial", "hibrida"):
                rankings.append(self._ranking_vetorial(vetor, idx))
            if estrategia in ("bm25", "hibrida"):
                rankings.append(self._ranking_bm25(pergunta, idx))
            candidatos = self._fundir(*rankings)
            if rerank:
                candidatos = self._rerank(pergunta, candidatos[: k_grupo * 4])
            for i, score in candidatos[:k_grupo]:
                if i not in vistos:
                    vistos.add(i)
                    resultados.append(Resultado(self.trechos[i], score))
        return resultados
