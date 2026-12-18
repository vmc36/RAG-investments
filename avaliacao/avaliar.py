"""Roda o conjunto de avaliação em cada configuração e gera a tabela de resultados.

    python -m avaliacao.avaliar                          # todas as configurações
    python -m avaliacao.avaliar --configs rag_simples rerank
    python -m avaliacao.avaliar --limite 5               # teste rápido
    python -m avaliacao.avaliar --so-busca               # só a busca: local e sem custo

Atenção: cada pergunta x configuração é uma chamada à API do Claude (tem custo).
"""
import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from rag.config import MODELO_LLM, RAIZ
from rag.empresas import normalizar
from rag.numeros import Numero, confere, extrair_numeros
from rag.pipeline import CONFIGS, Pipeline, Resposta

ARQ_PERGUNTAS = RAIZ / "avaliacao" / "perguntas.yaml"
DIR_RESULTADOS = RAIZ / "resultados"

ESCALAS = {"unidade": 1.0, "mil": 1e3, "milhoes": 1e6, "bilhoes": 1e9, "percentual": 1.0}


def tem_gabarito(p: dict) -> bool:
    return p.get("tipo") == "sem_resposta" or p.get("valor_esperado") is not None or bool(p.get("texto_esperado"))


def corrigir(p: dict, r: Resposta) -> bool:
    texto = r.gerada.resposta
    if p["tipo"] == "sem_resposta":
        return not r.gerada.encontrado
    if p.get("valor_esperado") is not None:
        escala = p.get("escala", "unidade")
        esperado = Numero(str(p["valor_esperado"]), float(p["valor_esperado"]), ESCALAS[escala],
                          casas=0, percentual=escala == "percentual")
        return any(confere(n, esperado) for n in extrair_numeros(texto) if n.percentual == esperado.percentual)
    termos = p["texto_esperado"]
    return all(normalizar(str(t)) in normalizar(texto) for t in termos)


def _do_documento(fonte: dict, trecho) -> bool:
    return trecho.empresa == fonte["empresa"] and trecho.periodo == fonte["periodo"]


def _da_pagina(fonte: dict, trecho) -> bool:
    paginas = fonte.get("pagina")
    if paginas is None:
        return _do_documento(fonte, trecho)
    paginas = paginas if isinstance(paginas, list) else [paginas]
    return _do_documento(fonte, trecho) and trecho.pagina in paginas


def achou_fonte(p: dict, r: Resposta) -> bool | None:
    fonte = p.get("fonte")
    if not fonte or not r.recuperados:
        return None
    return any(_da_pagina(fonte, res.trecho) for res in r.recuperados)


def avaliar_busca(perguntas: list[dict], nomes: list[str]) -> str:
    """Mede só a recuperação: roda local, sem chamar a API.

    - Página certa: algum trecho recuperado é da página onde está a resposta.
    - Trechos do documento certo: fração dos trechos que são da empresa e do trimestre da pergunta.
    - Cobertura nas comparações: fração das empresas citadas na pergunta que aparecem nos trechos.
    """
    from rag.empresas import detectar_filtros

    pipeline = Pipeline()
    linhas = [
        "| Configuração | Página certa recuperada | Trechos do documento certo | Cobertura nas comparações entre empresas |",
        "|---|---|---|---|",
    ]
    for nome in nomes:
        config = CONFIGS[nome]
        if not config.contexto:
            continue
        buscador = pipeline.buscador(config.indice)
        acertos, total, fracoes, coberturas = 0, 0, [], []
        for p in perguntas:
            if p["tipo"] == "sem_resposta":
                continue
            res = buscador.buscar(p["pergunta"], k=config.k, estrategia=config.estrategia,
                                  usar_filtros=config.filtros, rerank=config.rerank)
            if fonte := p.get("fonte"):
                total += 1
                acertos += any(_da_pagina(fonte, r.trecho) for r in res)
                fracoes.append(sum(_do_documento(fonte, r.trecho) for r in res) / max(len(res), 1))
            elif p["tipo"] == "comparacao_empresas":
                citadas = detectar_filtros(p["pergunta"]).empresas
                achadas = {r.trecho.empresa for r in res} & citadas
                coberturas.append(len(achadas) / len(citadas))
        media = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"
        linhas.append(f"| {config.descricao} | {acertos}/{total} | {media(fracoes)} | {media(coberturas)} |")
        print(f"   {nome} ok")
    return "\n".join(linhas)


@dataclass
class Placar:
    total: int = 0
    acertos: int = 0
    com_numero_sem_fonte: int = 0
    busca_avaliada: int = 0
    busca_acertou: int = 0
    erros: int = 0
    tokens_entrada: int = 0
    tokens_saida: int = 0
    segundos: float = 0.0

    def pct(self, a: int, b: int) -> str:
        return f"{100 * a / b:.0f}%" if b else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--limite", type=int, help="usa só as N primeiras perguntas com gabarito")
    parser.add_argument("--so-busca", action="store_true", help="avalia só a recuperação, sem chamar a API")
    args = parser.parse_args()

    todas = yaml.safe_load(ARQ_PERGUNTAS.read_text(encoding="utf-8"))["perguntas"]
    perguntas = [p for p in todas if tem_gabarito(p)]
    if len(perguntas) < len(todas):
        print(f"{len(todas) - len(perguntas)} perguntas sem gabarito foram puladas (preencha em {ARQ_PERGUNTAS.name}).")
    if args.limite:
        perguntas = perguntas[: args.limite]
    if not perguntas:
        raise SystemExit("Nenhuma pergunta com gabarito.")

    if args.so_busca:
        print(f"Avaliando só a busca em {len(perguntas)} perguntas (sem chamar a API)...")
        tabela = avaliar_busca(perguntas, args.configs)
        print("\n" + tabela)
        DIR_RESULTADOS.mkdir(exist_ok=True)
        carimbo = datetime.now().strftime("%Y%m%d-%H%M%S")
        (DIR_RESULTADOS / f"{carimbo}-busca.md").write_text(
            f"# Avaliação da busca {carimbo}\n\nPerguntas: {len(perguntas)}.\n\n{tabela}\n", encoding="utf-8")
        return

    print(f"{len(perguntas)} perguntas x {len(args.configs)} configurações = "
          f"{len(perguntas) * len(args.configs)} chamadas ao {MODELO_LLM}\n")

    DIR_RESULTADOS.mkdir(exist_ok=True)
    carimbo = datetime.now().strftime("%Y%m%d-%H%M%S")
    detalhes = open(DIR_RESULTADOS / f"{carimbo}.jsonl", "w", encoding="utf-8")
    pipeline = Pipeline()
    placares: dict[str, Placar] = {}

    for nome in args.configs:
        config, placar = CONFIGS[nome], Placar()
        placares[nome] = placar
        print(f"== {nome}: {config.descricao}")
        for p in perguntas:
            placar.total += 1
            inicio = time.monotonic()
            try:
                r = pipeline.responder(p["pergunta"], config)
            except Exception as erro:  # registra e segue para a próxima pergunta
                placar.erros += 1
                print(f"   FALHA {p['pergunta']}: {erro}")
                detalhes.write(json.dumps({"config": nome, "pergunta": p["pergunta"], "erro": str(erro)},
                                          ensure_ascii=False) + "\n")
                continue
            placar.segundos += time.monotonic() - inicio
            certo = corrigir(p, r)
            fonte = achou_fonte(p, r)
            placar.acertos += certo
            placar.com_numero_sem_fonte += not r.verificacao.ok
            if fonte is not None:
                placar.busca_avaliada += 1
                placar.busca_acertou += fonte
            placar.tokens_entrada += r.gerada.tokens_entrada
            placar.tokens_saida += r.gerada.tokens_saida
            print(f"   {'OK   ' if certo else 'ERROU'}  {p['pergunta']}")
            detalhes.write(json.dumps({
                "config": nome, "pergunta": p["pergunta"], "tipo": p["tipo"], "certo": certo,
                "resposta": r.gerada.resposta, "encontrado": r.gerada.encontrado,
                "numeros_sem_fonte": r.verificacao.nao_verificados, "achou_fonte": fonte,
                "citados": [t.id for t in r.gerada.citados],
            }, ensure_ascii=False) + "\n")
        print()
    detalhes.close()

    linhas = [
        "| Configuração | Acerto | Respostas com número sem fonte | Busca achou a página certa | Erros | Tokens (entrada/saída) |",
        "|---|---|---|---|---|---|",
    ]
    for nome, pl in placares.items():
        respondidas = pl.total - pl.erros
        linhas.append(
            f"| {CONFIGS[nome].descricao} | {pl.pct(pl.acertos, respondidas)} "
            f"| {pl.pct(pl.com_numero_sem_fonte, respondidas)} | {pl.pct(pl.busca_acertou, pl.busca_avaliada)} "
            f"| {pl.erros} | {pl.tokens_entrada:,} / {pl.tokens_saida:,} |"
        )
    tabela = "\n".join(linhas)
    print(tabela)
    (DIR_RESULTADOS / f"{carimbo}.md").write_text(
        f"# Avaliação {carimbo}\n\nModelo: {MODELO_LLM}. Perguntas: {len(perguntas)}.\n\n{tabela}\n", encoding="utf-8"
    )
    print(f"\nDetalhes em {DIR_RESULTADOS / (carimbo + '.jsonl')}")


if __name__ == "__main__":
    main()
