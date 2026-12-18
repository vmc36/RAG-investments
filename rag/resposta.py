"""Geração da resposta com Claude e verificação dos números citados."""
import json
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic

from .config import ESFORCO, MODELO_LLM
from .empresas import nome_empresa
from .ingestao import Trecho
from .numeros import Numero, confere, eh_ano, extrair_numeros

SISTEMA_RAG = """Você responde perguntas sobre resultados trimestrais de empresas listadas na B3 usando apenas os trechos de documentos fornecidos.

Regras:
- Use somente o que está nos trechos. Se a resposta não estiver neles, diga que não encontrou e marque "encontrado" como false.
- Liste em "citacoes" os ids dos trechos que você usou (ex.: "T3").
- Escreva números no formato brasileiro (1.234,5), com unidade e escala (ex.: R$ 10,5 bilhões, 12,3%). Quando a tabela informar a escala no cabeçalho (ex.: "R$ milhões"), aplique-a.
- Valores de R$ 1 bilhão ou mais: escreva primeiro em bilhões, com uma casa decimal, e depois o valor exato do documento entre parênteses. Ex.: "R$ 12,2 bilhões (R$ 12.164 milhões)". Nunca escreva só "R$ 12.164 milhões", que é lido como 12 milhões.
- Copie os valores dos trechos. Se fizer uma conta (ex.: comparar trimestres), mostre também os valores de origem.
- Atenção à empresa e ao período de cada trecho: não misture dados de empresas ou trimestres diferentes.
- Não dê recomendação de investimento nem opinião sobre comprar ou vender ações.
- Responda em português, em até 4 frases."""

SISTEMA_SEM_CONTEXTO = """Você responde perguntas sobre resultados trimestrais de empresas listadas na B3 usando o seu próprio conhecimento.

Regras:
- Se não souber o valor, diga que não sabe e marque "encontrado" como false.
- Deixe "citacoes" vazio.
- Escreva números no formato brasileiro (1.234,5), com unidade e escala (ex.: R$ 10,5 bilhões, 12,3%).
- Não dê recomendação de investimento nem opinião sobre comprar ou vender ações.
- Responda em português, em até 4 frases."""

ESQUEMA = {
    "type": "object",
    "properties": {
        "resposta": {"type": "string"},
        "encontrado": {"type": "boolean"},
        "citacoes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["resposta", "encontrado", "citacoes"],
    "additionalProperties": False,
}


MODELOS_COM_FALLBACK = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")


class RespostaRecusada(RuntimeError):
    pass


@dataclass
class Verificacao:
    verificados: list[str] = field(default_factory=list)
    nao_verificados: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.nao_verificados


@dataclass
class RespostaGerada:
    resposta: str
    encontrado: bool
    citados: list[Trecho]
    tokens_entrada: int
    tokens_saida: int


@lru_cache
def _cliente() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def formatar_contexto(trechos: list[Trecho]) -> str:
    blocos = []
    for n, t in enumerate(trechos, start=1):
        blocos.append(
            f'<trecho id="T{n}" empresa="{nome_empresa(t.empresa)}" periodo="{t.periodo}" '
            f'pagina="{t.pagina}" tipo="{t.tipo}">\n{t.texto}\n</trecho>'
        )
    return "\n\n".join(blocos)


def gerar_resposta(pergunta: str, trechos: list[Trecho] | None, modelo: str | None = None) -> RespostaGerada:
    """trechos=None responde sem RAG (linha de base da avaliação). modelo=None usa RAG_MODELO do .env."""
    modelo = modelo or MODELO_LLM
    if trechos is None:
        sistema, conteudo = SISTEMA_SEM_CONTEXTO, pergunta
    else:
        sistema = SISTEMA_RAG
        conteudo = f"<trechos>\n{formatar_contexto(trechos)}\n</trechos>\n\nPergunta: {pergunta}"

    extras = {}
    if modelo.startswith(MODELOS_COM_FALLBACK):
        # se o modelo recusar, a API tenta de novo num modelo alternativo
        extras = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    resposta = _cliente().beta.messages.create(
        model=modelo,
        max_tokens=16000,
        output_config={"effort": ESFORCO, "format": {"type": "json_schema", "schema": ESQUEMA}},
        system=sistema,
        messages=[{"role": "user", "content": conteudo}],
        **extras,
    )
    if resposta.stop_reason == "refusal":
        raise RespostaRecusada(str(resposta.stop_details))
    if resposta.stop_reason == "max_tokens":
        raise RuntimeError("Resposta cortada por max_tokens")

    texto = next(b.text for b in resposta.content if b.type == "text")
    dados = json.loads(texto)
    por_id = {f"T{n}": t for n, t in enumerate(trechos or [], start=1)}
    citados = [por_id[c] for c in dict.fromkeys(dados["citacoes"]) if c in por_id]
    return RespostaGerada(
        resposta=dados["resposta"],
        encontrado=dados["encontrado"],
        citados=citados,
        tokens_entrada=resposta.usage.input_tokens,
        tokens_saida=resposta.usage.output_tokens,
    )


def verificar_numeros(resposta: str, citados: list[Trecho], pergunta: str = "") -> Verificacao:
    """Confere se cada número da resposta aparece em algum trecho citado.

    Ignora anos e números que já estavam na pergunta. Números calculados pelo modelo
    (ex.: uma variação que o documento não traz) aparecem como não verificados, de propósito.
    """
    da_pergunta = extrair_numeros(pergunta)
    fontes: list[Numero] = [n for t in citados for n in extrair_numeros(t.texto)]
    verificacao = Verificacao()
    for n in extrair_numeros(resposta):
        if eh_ano(n) or any(confere(n, p) for p in da_pergunta):
            continue
        if any(confere(n, f) for f in fontes):
            verificacao.verificados.append(n.texto)
        else:
            verificacao.nao_verificados.append(n.texto)
    return verificacao
