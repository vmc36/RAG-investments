"""Gera a imagem de resultados para o post a partir da última avaliação.

    python -m avaliacao.painel                         # usa o .jsonl mais recente de resultados/
    python -m avaliacao.painel resultados/<data>.jsonl

Saída: resultados/painel.png (1200x1500, formato retrato do LinkedIn).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from rag.config import RAIZ
from rag.pipeline import CONFIGS

DIR_RESULTADOS = RAIZ / "resultados"

ROTULOS = {
    "llm_sozinho": "Só o modelo, sem documentos",
    "rag_simples": "RAG simples",
    "tabelas": "+ tabelas extraídas do PDF",
    "hibrida": "+ busca híbrida (BM25 + vetorial)",
    "filtros": "+ filtro por empresa e trimestre",
    "rerank": "+ reranking",
}

# Paleta: uma série, um tom (azul); texto em tinta neutra.
SUPERFICIE = "#ffffff"
TEXTO = "#191919"
TEXTO_2 = "#666666"
GRADE = "#e6e6e6"
SERIE = "#257de0"
BASE = "#b3b3b3"  # linha de base (sem RAG) em cinza, para não competir com as configurações de RAG


def _fonte() -> str:
    disponiveis = {f.name for f in font_manager.fontManager.ttflist}
    for nome in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        if nome in disponiveis:
            return nome
    return "sans-serif"


def calcular(arquivo: Path) -> tuple[dict, dict]:
    linhas = [json.loads(l) for l in arquivo.read_text(encoding="utf-8").splitlines() if l.strip()]
    por_config = defaultdict(list)
    for l in linhas:
        if "erro" not in l:
            por_config[l["config"]].append(l)
    metricas = {}
    for nome in CONFIGS:
        rs = por_config.get(nome)
        if not rs:
            continue
        com_fonte = [r["achou_fonte"] for r in rs if r["achou_fonte"] is not None]
        metricas[nome] = {
            "acerto": sum(r["certo"] for r in rs) / len(rs),
            "pagina": sum(com_fonte) / len(com_fonte) if com_fonte else None,
            "sem_fonte": sum(bool(r["numeros_sem_fonte"]) for r in rs) / len(rs),
            "n": len(rs),
        }
    info = {"perguntas": max(m["n"] for m in metricas.values())}
    return metricas, info


def _barras(ax, nomes, valores):
    ax.set_facecolor(SUPERFICIE)
    y = list(range(len(nomes)))[::-1]
    altura = 0.56
    for yi, nome, v in zip(y, nomes, valores):
        if v is None:
            ax.text(0.01, yi, "não se aplica", va="center", fontsize=11, color=TEXTO_2)
            continue
        cor = BASE if nome == "llm_sozinho" else SERIE
        largura = max(v, 0.004)
        ax.add_patch(FancyBboxPatch((0, yi - altura / 2), largura, altura,
                                    boxstyle="round,pad=0,rounding_size=0.012",
                                    mutation_aspect=1 / 9, linewidth=0, facecolor=cor))
        ax.text(largura + 0.015, yi, f"{v:.0%}", va="center", fontsize=14, fontweight="bold", color=TEXTO)
    ax.set_yticks(y, [ROTULOS[n] for n in nomes], fontsize=12.5, color=TEXTO)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.7, len(nomes) - 0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"], fontsize=10.5, color=TEXTO_2)
    ax.grid(axis="x", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    for lado in ax.spines.values():
        lado.set_visible(False)


def _secao(fig, y, titulo, subtitulo):
    fig.text(0.06, y, titulo, fontsize=16, fontweight="bold", color=TEXTO, va="top")
    fig.text(0.06, y - 0.03, subtitulo, fontsize=11.5, color=TEXTO_2, va="top")


def gerar(arquivo: Path, saida: Path, modelo: str) -> None:
    metricas, info = calcular(arquivo)
    nomes = list(metricas)
    plt.rcParams["font.family"] = _fonte()

    fig = plt.figure(figsize=(8, 10), dpi=150, facecolor=SUPERFICIE)
    fig.text(0.06, 0.955, "O que mais melhorou meu RAG\nsobre balanços da B3", fontsize=24,
             fontweight="bold", color=TEXTO, va="top", linespacing=1.15)
    fig.text(0.06, 0.865, f"{info['perguntas']} perguntas com gabarito sobre os resultados do 1T26 ao 3T26 de\n"
                          "Itaú, Petrobras, Vale, WEG e Ambev. Cada linha muda uma coisa em relação à anterior.",
             fontsize=11.5, color=TEXTO_2, va="top", linespacing=1.4)

    _secao(fig, 0.79, "Respostas corretas", "a resposta contém o valor do gabarito")
    _barras(fig.add_axes([0.42, 0.495, 0.53, 0.23]), nomes, [metricas[n]["acerto"] for n in nomes])
    _secao(fig, 0.425, "A busca encontrou a página da resposta", "entre os 8 trechos enviados ao modelo")
    _barras(fig.add_axes([0.42, 0.13, 0.53, 0.23]), nomes, [metricas[n]["pagina"] for n in nomes])

    fig.text(0.06, 0.03, f"Modelo: {modelo} · Embeddings: multilingual-e5-base · "
                          "Documentos: centrais de resultados oficiais (RI).\n"
                          "Projeto técnico de leitura de documentos. Não é recomendação de investimento.",
             fontsize=9.5, color=TEXTO_2, va="bottom", linespacing=1.5)
    saida.parent.mkdir(exist_ok=True)
    fig.savefig(saida, dpi=150, facecolor=SUPERFICIE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arquivo", nargs="?", type=Path, help="resultados/<data>.jsonl (padrão: o mais recente)")
    parser.add_argument("--saida", type=Path, default=DIR_RESULTADOS / "painel.png")
    parser.add_argument("--modelo", help="nome exibido no rodapé (padrão: RAG_MODELO)")
    args = parser.parse_args()

    arquivo = args.arquivo or max(
        (p for p in DIR_RESULTADOS.glob("*.jsonl")), key=lambda p: p.stat().st_mtime, default=None)
    if arquivo is None:
        raise SystemExit("Nenhum resultado encontrado. Rode antes: python -m avaliacao.avaliar")
    from rag.config import MODELO_LLM

    gerar(arquivo, args.saida, args.modelo or MODELO_LLM)
    print(f"Imagem salva em {args.saida} (a partir de {arquivo.name})")


if __name__ == "__main__":
    main()
