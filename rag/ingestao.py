"""Leitura dos PDFs e divisão em trechos.

Dois modos, para comparar na avaliação:
- "texto":   extração de texto simples (pypdf). Tabelas viram uma sopa de números.
- "tabelas": pdfplumber separa as tabelas do texto corrido. Cada tabela vira linhas
             "célula | célula | ..." e é dividida repetindo o cabeçalho em cada pedaço.
             Cada trecho ganha um cabeçalho com empresa, período e página.
"""
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .config import DIR_BRUTOS, SOBREPOSICAO, TAMANHO_TRECHO
from .empresas import carregar_empresas, nome_empresa, periodo_do_arquivo

log = logging.getLogger(__name__)

MODOS = ("texto", "tabelas")


@dataclass
class Trecho:
    id: str
    empresa: str
    periodo: str
    pagina: int
    tipo: str   # "texto" | "tabela"
    texto: str


def _empacotar(linhas: list[str], cabecalho: list[str], tamanho: int, sobreposicao: int) -> list[str]:
    """Junta linhas em pedaços de até `tamanho` caracteres.

    `cabecalho` é repetido no início de cada pedaço (usado nas tabelas);
    `sobreposicao` repete as últimas linhas do pedaço anterior (usado no texto).
    """
    pedacos, atual, tam = [], [], 0
    base = sum(len(c) + 1 for c in cabecalho)
    for linha in linhas:
        if atual and base + tam + len(linha) > tamanho:
            pedacos.append("\n".join(cabecalho + atual))
            reaproveitar, total = [], 0
            for anterior in reversed(atual):
                if total + len(anterior) > sobreposicao:
                    break
                reaproveitar.insert(0, anterior)
                total += len(anterior) + 1
            atual, tam = reaproveitar, total
        atual.append(linha)
        tam += len(linha) + 1
    if atual:
        pedacos.append("\n".join(cabecalho + atual))
    return pedacos


def dividir_texto(texto: str, tamanho: int = TAMANHO_TRECHO, sobreposicao: int = SOBREPOSICAO) -> list[str]:
    linhas = [l.strip() for l in texto.splitlines() if l.strip()]
    return _empacotar(linhas, [], tamanho, sobreposicao)


_ESCALA = re.compile(r"(R\$|US\$)\s*(mil|milh[õo]es|bilh[õo]es|MM|mi|bi)\b", re.IGNORECASE)
_NOMES_ESCALA = {"mil": "mil", "milhoes": "milhões", "milhões": "milhões", "mm": "milhões", "mi": "milhões",
                 "bilhoes": "bilhões", "bilhões": "bilhões", "bi": "bilhões"}


def escala_da_linha(linha: str) -> str | None:
    """'Em R$ milhões' -> 'R$ milhões'. Só linhas curtas, que funcionam como cabeçalho de tabela."""
    if len(linha) > 120:
        return None
    m = _ESCALA.search(linha)
    if not m:
        return None
    moeda = "US$" if m.group(1).upper().startswith("US") else "R$"
    return f"{moeda} {_NOMES_ESCALA[m.group(2).lower()]}"


def escalas_por_trecho(pedacos: list[str], escalas_da_pagina: list[str]) -> list[str | None]:
    """Escala vigente em cada pedaço: a última vista na página antes dele ou dentro dele.

    Sem nenhuma antes, usa a da página se ela for única. Resolve o caso em que a tabela
    é cortada em dois pedaços e só o primeiro fica com o "Em R$ milhões".
    """
    unica = escalas_da_pagina[0] if len(set(escalas_da_pagina)) == 1 else None
    vigente, resultado = None, []
    for pedaco in pedacos:
        no_pedaco = [e for e in map(escala_da_linha, pedaco.splitlines()) if e]
        resultado.append(vigente or (no_pedaco[0] if no_pedaco else unica))
        if no_pedaco:
            vigente = no_pedaco[-1]
    return resultado


def dividir_tabela(linhas: list[str], tamanho: int = TAMANHO_TRECHO) -> list[str]:
    if not linhas:
        return []
    return _empacotar(linhas[1:], [linhas[0]], tamanho, 0) if len(linhas) > 1 else [linhas[0]]


def _linhas_da_tabela(tabela: list[list[str | None]]) -> list[str]:
    linhas = []
    for linha in tabela:
        celulas = [" ".join((c or "").split()) for c in linha]
        if any(celulas):
            linhas.append(" | ".join(celulas))
    return linhas


def _paginas_modo_texto(caminho: Path):
    from pypdf import PdfReader

    for numero, pagina in enumerate(PdfReader(caminho).pages, start=1):
        yield numero, "texto", pagina.extract_text() or ""


def _paginas_modo_tabelas(caminho: Path):
    import pdfplumber

    with pdfplumber.open(caminho) as pdf:
        for numero, pagina in enumerate(pdf.pages, start=1):
            tabelas = pagina.find_tables()
            caixas = [t.bbox for t in tabelas]

            def fora_das_tabelas(obj, caixas=caixas):
                if obj.get("object_type") != "char":
                    return True
                x = (obj["x0"] + obj["x1"]) / 2
                y = (obj["top"] + obj["bottom"]) / 2
                return not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in caixas)

            yield numero, "texto", pagina.filter(fora_das_tabelas).extract_text() or ""
            for tabela in tabelas:
                yield numero, "tabela", _linhas_da_tabela(tabela.extract())


def trechos_do_pdf(caminho: Path, empresa: str, periodo: str, modo: str) -> list[Trecho]:
    leitor = _paginas_modo_texto if modo == "texto" else _paginas_modo_tabelas
    por_pagina: dict[int, list[tuple[str, list[str]]]] = {}
    for pagina, tipo, conteudo in leitor(caminho):
        pedacos = dividir_texto(conteudo) if tipo == "texto" else dividir_tabela(conteudo)
        por_pagina.setdefault(pagina, []).append((tipo, pedacos))

    trechos = []
    for pagina, blocos in por_pagina.items():
        escalas_da_pagina = [e for _, pedacos in blocos for p in pedacos
                             for e in map(escala_da_linha, p.splitlines()) if e]
        for tipo, pedacos in blocos:
            escalas = escalas_por_trecho(pedacos, escalas_da_pagina)
            for pedaco, escala in zip(pedacos, escalas):
                if modo == "tabelas":
                    extra = f" | valores em {escala}" if escala else ""
                    pedaco = f"[{nome_empresa(empresa)} | {periodo} | página {pagina}{extra}]\n{pedaco}"
                trechos.append(Trecho(
                    id=f"{empresa}-{periodo}-p{pagina}-{len(trechos)}",
                    empresa=empresa, periodo=periodo, pagina=pagina, tipo=tipo, texto=pedaco,
                ))
    return trechos


def gerar_trechos(modo: str, dir_brutos: Path = DIR_BRUTOS) -> list[Trecho]:
    """Percorre data/raw/<empresa>/<periodo>.pdf."""
    if modo not in MODOS:
        raise ValueError(f"modo deve ser um de {MODOS}")
    empresas = carregar_empresas()
    trechos = []
    for pasta in sorted(p for p in dir_brutos.iterdir() if p.is_dir()):
        if pasta.name not in empresas:
            log.warning("Pasta %s ignorada: empresa não está em empresas.yaml", pasta.name)
            continue
        for pdf in sorted(pasta.glob("*.pdf")):
            periodo = periodo_do_arquivo(pdf.name)
            if not periodo:
                log.warning("Arquivo %s ignorado: nome deve conter o período, ex.: 3T25.pdf", pdf)
                continue
            novos = trechos_do_pdf(pdf, pasta.name, periodo, modo)
            log.info("%s %s: %d trechos (%s)", pasta.name, periodo, len(novos), modo)
            trechos.extend(novos)
    return trechos
