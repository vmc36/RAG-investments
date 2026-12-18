"""Testa a busca e a verificação sem baixar modelos nem chamar a API."""
import numpy as np

from rag.busca import Buscador
from rag.empresas import detectar_filtros, periodo_do_arquivo
from rag.ingestao import Trecho, dividir_tabela, dividir_texto
from rag.resposta import verificar_numeros


class EmbedderFalso:
    """Bag-of-words com hashing: suficiente para testar a lógica da busca."""
    nome = "falso"

    def _vetor(self, texto):
        v = np.zeros(256, dtype=np.float32)
        for palavra in texto.lower().split():
            v[hash(palavra) % 256] += 1
        return v / (np.linalg.norm(v) or 1)

    def trechos(self, textos):
        return np.stack([self._vetor(t) for t in textos])

    def pergunta(self, texto):
        return self._vetor(texto)


TRECHOS = [
    Trecho("a", "itau", "3T25", 1, "texto", "Lucro líquido recorrente de R$ 11,9 bilhões no trimestre"),
    Trecho("b", "itau", "2T25", 1, "texto", "Lucro líquido recorrente de R$ 11,5 bilhões no trimestre"),
    Trecho("c", "weg", "3T25", 2, "tabela", "Receita Operacional Líquida | 10.512 | 9.876"),
    Trecho("d", "vale", "3T25", 3, "texto", "Produção de minério de ferro de 94 milhões de toneladas"),
]


def _buscador():
    emb = EmbedderFalso()
    return Buscador(TRECHOS, emb.trechos([t.texto for t in TRECHOS]), emb)


def test_detecta_empresa_e_periodo():
    f = detectar_filtros("Qual o lucro do Itaú no 3º trimestre de 2025 e no 2T25?")
    assert f.empresas == {"itau"}
    assert f.periodos == {"3T25", "2T25"}
    assert periodo_do_arquivo("3T2025_release.pdf") == "3T25"


def test_filtro_restringe_empresa_e_periodo():
    res = _buscador().buscar("lucro líquido do Itaú no 3T25", k=3)
    assert [r.trecho.id for r in res] == ["a"]


def test_sem_filtro_traz_outros():
    res = _buscador().buscar("lucro líquido do Itaú no 3T25", k=3, usar_filtros=False)
    assert {r.trecho.id for r in res} >= {"a", "b"}


def test_comparacao_traz_cada_empresa():
    res = _buscador().buscar("Compare WEG e Vale no 3T25", k=2, estrategia="bm25")
    assert {r.trecho.empresa for r in res} == {"weg", "vale"}


def test_periodo_inexistente_nao_traz_nada():
    assert _buscador().buscar("lucro da WEG no 1T19") == []


def test_verificacao_de_numeros():
    v = verificar_numeros("A receita foi de R$ 10,5 bilhões, alta de 6,4%.", [TRECHOS[2]])
    assert v.verificados == ["10,5 bilhões"]
    assert v.nao_verificados == ["6,4%"]


def test_divisao_de_tabela_repete_cabecalho():
    linhas = ["Indicador | 3T25 | 2T25"] + [f"Linha {i} | {i} | {i}" for i in range(200)]
    pedacos = dividir_tabela(linhas, tamanho=300)
    assert len(pedacos) > 1
    assert all(p.startswith("Indicador | 3T25 | 2T25") for p in pedacos)


def test_divisao_de_texto_respeita_tamanho():
    texto = "\n".join(f"frase número {i} do relatório" for i in range(300))
    assert all(len(p) <= 1600 for p in dividir_texto(texto, tamanho=1500))


def test_pergunta_sem_metrica_busca_os_destaques():
    from rag.busca import TERMOS_DESTAQUES, consulta_de_busca

    assert TERMOS_DESTAQUES in consulta_de_busca("vale vs itau no 3t2026")
    assert consulta_de_busca("Compare o lucro da Vale e do Itaú") == "Compare o lucro da Vale e do Itaú"
    assert consulta_de_busca("Qual a margem EBITDA da Ambev?") == "Qual a margem EBITDA da Ambev?"
