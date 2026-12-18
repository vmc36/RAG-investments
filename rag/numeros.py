"""Extração e comparação de números escritos em português ("R$ 10,5 bilhões", "1.234", "12,3%").

Usado em dois lugares:
- verificação: todo número da resposta precisa aparecer num trecho citado;
- avaliação: a resposta precisa conter o valor do gabarito.

Dois números "conferem" quando a diferença cabe no arredondamento do número
da resposta ("10,5 bi" aceita de 10,45 a 10,55 bi) e não passa de 2%.
"""
import re
from dataclasses import dataclass

_ESCALAS = {
    "tri": 1e12, "trilhao": 1e12, "trilhão": 1e12, "trilhoes": 1e12, "trilhões": 1e12,
    "bi": 1e9, "bilhao": 1e9, "bilhão": 1e9, "bilhoes": 1e9, "bilhões": 1e9,
    "mi": 1e6, "mm": 1e6, "milhao": 1e6, "milhão": 1e6, "milhoes": 1e6, "milhões": 1e6,
    "mil": 1e3,
}

_RE_NUMERO = re.compile(
    r"""
    (?<![\w.,])
    (?P<num>-?(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+|\d+\.\d{1,2}(?!\d)|\d+))
    (?![\w]|[.,]\d)
    (?:\s*(?P<pct>%)|\s+(?P<esc>trilh(?:ao|ão|oes|ões)|tri|bilh(?:ao|ão|oes|ões)|bi
        |milh(?:ao|ão|oes|ões)|mi|mm|mil)(?!\w))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

TOLERANCIA_RELATIVA = 0.02


@dataclass(frozen=True)
class Numero:
    texto: str
    bruto: float       # valor como escrito, sem escala
    escala: float      # 1, 1e3, 1e6, 1e9...
    casas: int         # casas decimais exibidas
    percentual: bool = False

    @property
    def absoluto(self) -> float:
        return self.bruto * self.escala


def _para_float(s: str) -> tuple[float, int]:
    negativo = s.startswith("-")
    s = s.lstrip("-")
    if "," in s:
        inteiro, decimal = s.split(",", 1)
        valor, casas = float(inteiro.replace(".", "") + "." + decimal), len(decimal)
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        valor, casas = float(s.replace(".", "")), 0
    elif "." in s:
        valor, casas = float(s), len(s.split(".", 1)[1])
    else:
        valor, casas = float(s), 0
    return (-valor if negativo else valor), casas


def extrair_numeros(texto: str) -> list[Numero]:
    numeros = []
    for m in _RE_NUMERO.finditer(texto):
        bruto, casas = _para_float(m["num"])
        escala = _ESCALAS[m["esc"].lower()] if m["esc"] else 1.0
        numeros.append(Numero(m.group(0).strip(), bruto, escala, casas, bool(m["pct"])))
    return numeros


def eh_ano(n: Numero) -> bool:
    return n.escala == 1 and not n.percentual and n.casas == 0 and 1990 <= n.bruto <= 2100


def confere(resposta: Numero, fonte: Numero) -> bool:
    """O número da resposta é o número da fonte (talvez em outra escala ou arredondado)?

    Tabelas costumam trazer valores sem escala ("10.512" numa coluna em R$ milhões),
    então para fontes sem escala testamos as escalas comuns.
    """
    # Os dois números podem estar arredondados: vale a maior das duas margens de arredondamento.
    arred_resposta = 0.5 * 10 ** (-resposta.casas)
    arred_fonte = 0.5 * 10 ** (-fonte.casas)
    if resposta.percentual:
        alvo = abs(resposta.bruto)
        candidatos = [(abs(fonte.bruto), max(arred_resposta, arred_fonte))]
    else:
        alvo = abs(resposta.absoluto)
        arred_resposta *= resposta.escala
        if fonte.escala != 1:
            candidatos = [(abs(fonte.absoluto), max(arred_resposta, arred_fonte * fonte.escala))]
        else:
            candidatos = [(abs(fonte.bruto) * m, max(arred_resposta, arred_fonte * m)) for m in (1, 1e3, 1e6, 1e9)]
    for valor, tolerancia in candidatos:
        diferenca = abs(alvo - valor)
        if diferenca <= tolerancia * (1 + 1e-9) and diferenca <= TOLERANCIA_RELATIVA * max(valor, 1e-12):
            return True
    return False
