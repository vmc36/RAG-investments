"""Faz uma pergunta ao sistema.

    python -m rag.perguntar "Qual foi o lucro líquido do Itaú no 3T25?"
    python -m rag.perguntar "..." --config rag_simples --trechos
"""
import argparse

from .empresas import nome_empresa
from .pipeline import CONFIGS, PADRAO, Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pergunta")
    parser.add_argument("--config", choices=CONFIGS, default=PADRAO)
    parser.add_argument("--trechos", action="store_true", help="mostra os trechos recuperados")
    args = parser.parse_args()

    r = Pipeline().responder(args.pergunta, CONFIGS[args.config])

    print(f"\n{r.gerada.resposta}\n")
    if r.gerada.citados:
        print("Fontes:")
        for t in r.gerada.citados:
            print(f"  - {nome_empresa(t.empresa)} {t.periodo}, página {t.pagina} ({t.tipo})")
    v = r.verificacao
    if v.verificados:
        print(f"\nNúmeros conferidos na fonte: {', '.join(v.verificados)}")
    if v.nao_verificados:
        print(f"Números SEM fonte nos trechos citados: {', '.join(v.nao_verificados)}")
    if args.trechos:
        print("\nTrechos recuperados:")
        for n, res in enumerate(r.recuperados, start=1):
            t = res.trecho
            print(f"\n--- T{n} | {t.empresa} {t.periodo} p.{t.pagina} {t.tipo} | score {res.score:.4f}")
            print(t.texto[:600])


if __name__ == "__main__":
    main()
