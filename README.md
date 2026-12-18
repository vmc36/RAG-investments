# RAG sobre resultados trimestrais da B3

Pergunte em português sobre os releases de resultados de Itaú, Petrobras, Vale, WEG e Ambev (1T26 a 3T26) e receba a resposta com a fonte: empresa, trimestre e página do PDF. Cada número da resposta é conferido no trecho citado.

![Demonstração: o modelo sem documentos não sabe o lucro do Itaú no 3T26; com RAG, responde com o valor e a página do release](docs/demo.gif)

> Projeto técnico de leitura de documentos. Não é recomendação de investimento.

## Por que RAG

Um modelo de linguagem só conhece o que viu no treino, até uma data de corte. Os resultados do 3T26 saíram depois disso, então o modelo sozinho não sabe responder ou chuta.

O RAG (Retrieval-Augmented Generation) busca os trechos relevantes nos documentos e os envia junto com a pergunta. O modelo deixa de responder de memória e passa a ler a fonte. Com isso:

- responde sobre informação atual e sobre documentos que nunca estiveram no treino;
- atualizar é só indexar o documento novo, sem treinar nada;
- quando o dado não está na base, diz que não encontrou;
- cada resposta aponta a página de onde saiu, e os números podem ser conferidos.

## Resultados

12 perguntas com gabarito tirado dos PDFs, respondidas pelo `claude-haiku-5-5` em seis configurações. Cada configuração acrescenta uma melhoria à anterior.

| Configuração | Respostas corretas | Busca achou a página certa |
|---|---|---|
| Só o modelo, sem documentos | 33% | — |
| RAG simples: texto puro + busca vetorial | 83% | 50% |
| + tabelas extraídas e cabeçalho por trecho | 92% | 62% |
| + busca híbrida (BM25 + vetorial) | 92% | 62% |
| + filtro por empresa e trimestre | 92% | 100% |
| + reranking | 92% | 100% |

O que os números mostram:

- Sem documentos, o modelo errou todos os 8 valores específicos. Acertou só comparações gerais e as perguntas sem resposta na base, dizendo "não sei".
- A qualidade da busca define a qualidade da resposta: o filtro por empresa e trimestre levou a página certa de 50% para 100%.
- Balanço é tabela. O resultado recorrente do Itaú só sai certo com a extração de tabelas.
- O único erro restante (EBITDA da Petrobras "incluindo eventos exclusivos") é de leitura: o release traz dois EBITDAs ajustados lado a lado e o modelo pega o outro.

A amostra é pequena: os percentuais indicam direção, não são benchmark. Esta rodada é anterior à correção que leva a escala da página ("Em R$ milhões") para cada trecho.

## Arquitetura

```
PDFs (data/raw/<empresa>/<periodo>.pdf)
   │  rag/ingestao.py   pypdf (modo texto) ou pdfplumber (modo tabelas)
   ▼
Trechos com metadados (empresa, período, página, tipo, escala dos valores)
   │  rag/indexar.py    embeddings locais (multilingual-e5) + BM25
   ▼
Busca  rag/busca.py     vetorial | BM25 | híbrida (RRF) + filtros + rerank
   ▼
Resposta  rag/resposta.py   Claude com saída estruturada (resposta, citações)
   ▼
Verificação de números  rag/numeros.py
   ▼
Interface  app.py (Streamlit)  ·  CLI  rag/perguntar.py  ·  Avaliação  avaliacao/
```

A busca (embeddings, BM25 e reranker) roda localmente. Só a geração da resposta usa a API do Claude.

## Como rodar

Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Abra o `.env` e preencha `ANTHROPIC_API_KEY` (crie a chave em platform.claude.com > Settings > API Keys). O `.env` está no `.gitignore` e não vai para o git. Também dá para usar `ant auth login` (login pelo navegador no Claude Console) e deixar a chave vazia.

Os comandos abaixo assumem o ambiente ativado (`source .venv/bin/activate`) e devem ser rodados na pasta do projeto.

### 1. Baixe os releases

Os links oficiais do 1T26 ao 3T26 das 5 empresas estão em `fontes.yaml`:

```bash
python -m rag.baixar
```

Para adicionar outros trimestres ou empresas, baixe o **release de resultados** no site de Relações com Investidores de cada empresa e salve assim:

```
data/raw/itau/4T26.pdf
data/raw/weg/4T26.pdf
...
```

O nome da pasta precisa estar em `empresas.yaml` e o nome do arquivo precisa conter o período (`4T26`, `4T2026_release` etc.).

### 2. Gere os índices

```bash
python -m rag.indexar
```

Na primeira vez, baixa os modelos de embeddings e de reranking (cerca de 6 GB no cache do Hugging Face) e leva alguns minutos na CPU. Depois disso, coloque `HF_HUB_OFFLINE=1` no `.env` para o projeto não consultar o Hugging Face a cada início.

### 3. Pergunte

Pela interface web, que compara lado a lado o modelo sem documentos e o RAG, com o custo de cada resposta:

```bash
streamlit run app.py
```

Ou pelo terminal:

```bash
python -m rag.perguntar "Qual foi a margem EBITDA ajustada da Ambev no 3T26?"
python -m rag.perguntar "Compare o lucro líquido da WEG no 2T26 e no 3T26" --trechos
python -m rag.perguntar "..." --config rag_simples
```

### 4. Avalie

O gabarito está em `avaliacao/perguntas.yaml`, com a página de cada resposta anotada.

```bash
python -m avaliacao.avaliar --so-busca     # só a busca: roda local, sem custo de API
python -m avaliacao.avaliar --limite 3     # teste rápido
python -m avaliacao.avaliar                # tudo
python -m avaliacao.painel                 # imagem com os resultados (resultados/painel.png)
```

A tabela sai no terminal e em `resultados/<data>.md`; cada resposta fica em `resultados/<data>.jsonl`. A aba "Avaliação" do app mostra a rodada mais recente.

**Custo:** cada pergunta × configuração é uma chamada à API: 12 perguntas × 6 configurações = 72 chamadas. Com o Haiku, a avaliação completa custa poucos centavos de dólar.

### Testes

```bash
pytest
```

Os testes não chamam a API nem baixam modelos.

## Configurações avaliadas

| Configuração | O que muda |
|---|---|
| `llm_sozinho` | Claude responde sem documentos (linha de base) |
| `rag_simples` | Texto puro do PDF + busca vetorial |
| `tabelas` | Tabelas extraídas separadamente, com cabeçalho repetido; cada trecho marcado com empresa, período, página e escala dos valores |
| `hibrida` | Busca vetorial + BM25, combinadas com Reciprocal Rank Fusion |
| `filtros` | Empresa e período detectados na pergunta filtram a busca; comparações buscam cada empresa separadamente |
| `rerank` | Um cross-encoder reordena os candidatos |

Métricas:
- **Respostas corretas:** a resposta contém o valor do gabarito (aceita arredondamento e outra escala: "R$ 12,2 bilhões" confere com "12.164" numa tabela em R$ milhões). Nas perguntas sem resposta na base (trimestre não indexado, empresa fora da base), o certo é dizer que não encontrou.
- **Busca achou a página certa:** algum trecho enviado ao modelo é da página onde está a resposta.
- **Respostas com número sem fonte:** a resposta traz algum número que não aparece nos trechos citados. Números que o modelo calcula (uma variação que o documento não traz) também entram aqui.

## Configuração

Defina no `.env` ou como variáveis de ambiente (as do terminal têm prioridade):

| Variável | Padrão |
|---|---|
| `ANTHROPIC_API_KEY` | vazio (usa `ant auth login`) |
| `RAG_MODELO` | `claude-opus-5-5` (também `claude-sonnet-5-5`, `claude-haiku-5-5`) |
| `RAG_ESFORCO` | `medium` (`low` a `max`) |
| `RAG_EMBEDDING` | `intfloat/multilingual-e5-base` |
| `RAG_RERANK` | `BAAI/bge-reranker-v2-m3` |
| `RAG_DISPOSITIVO` | `cpu` (`mps` para a GPU do Mac, `cuda` para NVIDIA) |
| `HF_HUB_OFFLINE` | `0` (use `1` depois que os modelos estiverem baixados) |

Se trocar o modelo de embeddings ou mudar a ingestão, rode `python -m rag.indexar` de novo.

## Limitações conhecidas

- O alias "vale" também casa com "vale a pena"; em perguntas assim o filtro de empresa pode errar.
- Em alguns PDFs, a extração quebra números com um espaço ("1 1.561" em vez de "11.561"). O número está no documento, mas o verificador não o reconhece e o marca como "sem fonte".
- A verificação de números aceita escalas diferentes (unidade, mil, milhão, bilhão) para valores de tabela sem escala explícita. Isso pode, raramente, confirmar um número por coincidência.
- Perguntas que exigem juntar dados de muitos documentos ("qual empresa cresceu mais em 3 anos?") ficam fora do alcance da busca, que traz poucos trechos.
- A Vale publica os resultados em US$.
- PDFs escaneados (imagem) não têm texto extraível; precisariam de OCR.
