"""Cadastro de empresas e detecção de empresa/período nas perguntas."""
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from .config import ARQ_EMPRESAS


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos ("Itaú 1º" -> "itau 1o")."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()


@lru_cache
def carregar_empresas() -> dict[str, dict]:
    with open(ARQ_EMPRESAS, encoding="utf-8") as f:
        return yaml.safe_load(f)["empresas"]


def nome_empresa(slug: str) -> str:
    return carregar_empresas().get(slug, {}).get("nome", slug)


@dataclass
class Filtros:
    empresas: set[str] = field(default_factory=set)
    periodos: set[str] = field(default_factory=set)  # ex.: {"3T25"}
    anos: set[str] = field(default_factory=set)      # ex.: {"25"}


_ORDINAIS = {"primeiro": "1", "segundo": "2", "terceiro": "3", "quarto": "4"}
_RE_TRI_CURTO = re.compile(r"\b([1-4])\s*t\s*(\d{4}|\d{2})\b")
_RE_TRI_LONGO = re.compile(
    r"\b([1-4]|primeiro|segundo|terceiro|quarto)\s*o?\s*trimestre\s*(?:de\s*)?(\d{4})\b"
)
_RE_ANO = re.compile(r"\b(20\d{2})\b")


def detectar_filtros(pergunta: str) -> Filtros:
    texto = normalizar(pergunta)
    filtros = Filtros()
    for slug, info in carregar_empresas().items():
        for alias in [slug, *info.get("aliases", [])]:
            if re.search(rf"\b{re.escape(normalizar(alias))}\b", texto):
                filtros.empresas.add(slug)
                break
    for tri, ano in _RE_TRI_CURTO.findall(texto):
        filtros.periodos.add(f"{tri}T{ano[-2:]}")
    for tri, ano in _RE_TRI_LONGO.findall(texto):
        filtros.periodos.add(f"{_ORDINAIS.get(tri, tri)}T{ano[-2:]}")
    filtros.anos = {ano[-2:] for ano in _RE_ANO.findall(texto)}
    return filtros


_RE_PERIODO_ARQUIVO = re.compile(r"([1-4])T(\d{4}|\d{2})(?!\d)", re.IGNORECASE)


def periodo_do_arquivo(nome: str) -> str | None:
    """'3T25.pdf', '3T2025_release.pdf' -> '3T25'."""
    m = _RE_PERIODO_ARQUIVO.search(nome)
    return f"{m[1]}T{m[2][-2:]}" if m else None
