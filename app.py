"""Interface web: pergunte sobre os resultados das empresas e veja a resposta com as fontes.

    streamlit run app.py
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from rag.config import MODELO_LLM, PRECOS, custo_usd  # noqa: E402
from rag.empresas import nome_empresa  # noqa: E402
from rag.pipeline import CONFIGS, Pipeline  # noqa: E402

st.set_page_config(page_title="Pergunte aos balanços da B3", page_icon="📊", layout="wide")

EXEMPLOS = [
    "Qual foi a receita operacional líquida da WEG no 3T26?",
    "Qual foi o índice de inadimplência acima de 90 dias do Itaú no 3T26?",
    "Compare o lucro líquido da WEG no 2T26 e no 3T26.",
    "Entre WEG e Ambev, qual teve a maior margem EBITDA no 3T26?",
]
NOMES = {
    "llm_sozinho": "Só o modelo, sem documentos",
    "rag_simples": "RAG simples",
    "tabelas": "+ tabelas extraídas",
    "hibrida": "+ busca híbrida",
    "filtros": "+ filtro por empresa e trimestre",
    "rerank": "Completo (com reranking)",
}


@st.cache_resource(show_spinner="Carregando os modelos de busca (só na primeira vez)...")
def carregar_pipeline() -> Pipeline:
    return Pipeline()


@st.cache_data(show_spinner=False, max_entries=200)
def responder(pergunta: str, config: str, modelo: str) -> dict:
    r = carregar_pipeline().responder(pergunta, CONFIGS[config], modelo)
    trecho = lambda t: {"empresa": nome_empresa(t.empresa), "periodo": t.periodo, "pagina": t.pagina,
                        "tipo": t.tipo, "texto": t.texto}
    return {
        "resposta": r.gerada.resposta,
        "encontrado": r.gerada.encontrado,
        "citados": [trecho(t) for t in r.gerada.citados],
        "recuperados": [trecho(x.trecho) for x in r.recuperados],
        "verificados": r.verificacao.verificados,
        "nao_verificados": r.verificacao.nao_verificados,
        "modelo": modelo,
        "tokens_entrada": r.gerada.tokens_entrada,
        "tokens_saida": r.gerada.tokens_saida,
        "custo": custo_usd(modelo, r.gerada.tokens_entrada, r.gerada.tokens_saida),
    }


def _relevante(numero: str) -> bool:
    # esconde números soltos como "1" de "Tabela 1" ou "página 5"
    return not (numero.isdigit() and len(numero) <= 2)


def _usd(valor: float | None) -> str:
    if valor is None:
        return "preço desconhecido"
    return f"US$ {valor:.4f}".replace(".", ",")


def mostrar(res: dict, titulo: str) -> None:
    st.markdown(f"##### {titulo}")
    st.caption(f"Modelo: `{res['modelo']}`")
    with st.container(border=True):
        if res["encontrado"]:
            st.markdown(res["resposta"])
        else:
            st.warning(res["resposta"], icon="🔎")

        if res["citados"]:
            fontes = [f"📄 **{t['empresa']} {t['periodo']}**, página {t['pagina']}"
                      f"{' (tabela)' if t['tipo'] == 'tabela' else ''}" for t in res["citados"]]
            st.markdown("**Fontes**  \n" + "  \n".join(dict.fromkeys(fontes)))
        elif res["encontrado"]:
            st.markdown(":orange[**Sem fonte citada.**]")

        verificados = [n for n in res["verificados"] if _relevante(n)]
        nao_verificados = [n for n in res["nao_verificados"] if _relevante(n)]
        if verificados:
            st.markdown(":green[✔ Números conferidos no documento:] " + ", ".join(f"`{n}`" for n in verificados))
        if nao_verificados:
            st.markdown(":orange[⚠ Números que não aparecem nos trechos citados:] "
                        + ", ".join(f"`{n}`" for n in nao_verificados))

        c1, c2 = st.columns(2)
        c1.metric("Custo desta resposta", _usd(res["custo"]))
        c2.metric("Tokens (entrada / saída)", f"{res['tokens_entrada']:,} / {res['tokens_saida']:,}".replace(",", "."))

        if res["citados"]:
            with st.expander("Ver os trechos citados"):
                for t in res["citados"]:
                    st.caption(f"{t['empresa']} {t['periodo']}, página {t['pagina']} ({t['tipo']})")
                    st.text(t["texto"][:1500])


def aba_perguntar() -> None:
    st.title("Pergunte aos balanços da B3")
    st.markdown("Releases oficiais do **1T26 ao 3T26** de **Itaú, Petrobras, Vale, WEG e Ambev**. "
                "Toda resposta mostra de qual documento e página saiu, e os números são conferidos no texto original.")

    if "pergunta" not in st.session_state:
        st.session_state.pergunta = EXEMPLOS[0]

    st.caption("Exemplos:")
    colunas = st.columns(len(EXEMPLOS))
    for coluna, exemplo in zip(colunas, EXEMPLOS):
        if coluna.button(exemplo, use_container_width=True):
            st.session_state.pergunta = exemplo
            st.session_state.enviar = True

    with st.form("pergunta_form"):
        pergunta = st.text_input("Sua pergunta", key="pergunta",
                                 placeholder="Ex.: Qual foi o lucro líquido da Ambev no 2T26?")
        modelos = list(PRECOS)
        c1, c2 = st.columns(2)
        modelo_puro = c1.selectbox("Modelo puro (sem documentos)", modelos, index=modelos.index("claude-haiku-5-5"),
                                   help="Responde só com o que o modelo aprendeu no treino.")
        modelo_rag = c2.selectbox("Modelo do RAG", modelos,
                                  index=modelos.index(MODELO_LLM) if MODELO_LLM in modelos else 0,
                                  help="Recebe os trechos dos PDFs encontrados pela busca.")
        enviado = st.form_submit_button("Perguntar", type="primary")

    if not (enviado or st.session_state.pop("enviar", False)) or not pergunta.strip():
        return

    lados = [("llm_sozinho", modelo_puro, "Modelo puro, sem documentos"),
             ("rerank", modelo_rag, "Com RAG nos balanços")]
    resultados = {}
    colunas = st.columns(2)
    for coluna, (config, modelo, titulo) in zip(colunas, lados):
        with coluna:
            with st.spinner(f"{titulo}: gerando a resposta..."):
                try:
                    resultados[config] = responder(pergunta.strip(), config, modelo)
                except Exception as erro:
                    st.error(f"Não foi possível responder: {erro}")
                    continue
            mostrar(resultados[config], titulo)

    puro, rag = resultados.get("llm_sozinho"), resultados.get("rerank")
    if puro and rag and puro["custo"] and rag["custo"]:
        razao = puro["custo"] / rag["custo"]
        vezes = lambda x: (f"{x:.0f}" if x >= 10 else f"{x:.1f}".replace(".", ",")) + "x"
        if razao >= 1.05:
            st.success(f"O RAG com `{rag['modelo']}` custou **{vezes(razao)} menos** que o `{puro['modelo']}` "
                       "sozinho nesta pergunta, e ainda mostra a página do documento.")
        else:
            st.info(f"O RAG custou {vezes(1 / razao)} mais nesta pergunta ({_usd(rag['custo'])} contra "
                    f"{_usd(puro['custo'])}), porque envia os trechos dos PDFs ao modelo. Em troca, responde com "
                    "o dado do balanço e a página de onde ele saiu.")

    st.caption("Custo calculado com os tokens reais desta chamada e a tabela de preços da API da Anthropic. "
               "Projeto técnico de leitura de documentos. Não é recomendação de investimento.")


def aba_avaliacao() -> None:
    st.header("Avaliação")
    st.markdown("Perguntas com gabarito tirado dos PDFs, respondidas em cada configuração. "
                "Cada configuração acrescenta uma melhoria em relação à anterior.")
    arquivos = sorted((RAIZ / "resultados").glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not arquivos:
        st.info("Nenhuma avaliação ainda. Rode no terminal: python -m avaliacao.avaliar")
        return
    linhas = [json.loads(l) for l in arquivos[-1].read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame([l for l in linhas if "erro" not in l])
    if df.empty:
        st.info("A última avaliação não tem respostas.")
        return

    ordem = [c for c in CONFIGS if c in set(df["config"])]
    metricas = []
    for config in ordem:
        parte = df[df["config"] == config]
        pagina = parte["achou_fonte"].dropna()
        metricas.append({
            "Configuração": NOMES[config],
            "Respostas corretas (%)": round(100 * parte["certo"].mean()),
            "Busca achou a página certa (%)": round(100 * pagina.astype(float).mean()) if len(pagina) else None,
            "Perguntas": len(parte),
        })
    tabela = pd.DataFrame(metricas)
    st.caption(f"Arquivo: {arquivos[-1].name}")

    st.markdown("**Respostas corretas por configuração**")
    st.bar_chart(tabela.set_index("Configuração")["Respostas corretas (%)"], horizontal=True, height=280, sort=False)
    st.dataframe(tabela, hide_index=True, use_container_width=True)

    st.markdown("**Cada pergunta, em cada configuração**")
    grade = df.assign(resultado=df["certo"].map({True: "✅", False: "❌"}),
                      configuracao=df["config"].map(NOMES))
    grade = grade.pivot_table(index="pergunta", columns="configuracao", values="resultado", aggfunc="first")
    st.dataframe(grade[[NOMES[c] for c in ordem]], use_container_width=True)

    with st.expander("Ver todas as respostas"):
        escolha = st.selectbox("Configuração", ordem, format_func=lambda c: NOMES[c], index=min(1, len(ordem) - 1))
        parte = df[df["config"] == escolha][["pergunta", "certo", "resposta"]]
        st.dataframe(parte.rename(columns={"pergunta": "Pergunta", "certo": "Acertou", "resposta": "Resposta"}),
                     hide_index=True, use_container_width=True)


aba1, aba2 = st.tabs(["💬 Perguntar", "📊 Avaliação"])
with aba1:
    aba_perguntar()
with aba2:
    aba_avaliacao()
