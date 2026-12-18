"""Baixa os PDFs listados em fontes.yaml para data/raw/<empresa>/<periodo>.pdf.

    python -m rag.baixar             # pula os que já existem
    python -m rag.baixar --refazer
"""
import argparse
import urllib.request

import yaml

from .config import DIR_BRUTOS, RAIZ


def baixar(url: str, destino) -> int:
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (rag-balancos)"})
    with urllib.request.urlopen(pedido, timeout=120) as resposta:
        dados = resposta.read()
    if not dados.startswith(b"%PDF"):
        raise ValueError("o link não devolveu um PDF")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(dados)
    return len(dados)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refazer", action="store_true", help="baixa de novo mesmo se o arquivo existir")
    args = parser.parse_args()

    fontes = yaml.safe_load((RAIZ / "fontes.yaml").read_text(encoding="utf-8"))
    falhas = 0
    for empresa, info in fontes.items():
        for periodo, url in info["arquivos"].items():
            destino = DIR_BRUTOS / empresa / f"{periodo}.pdf"
            if destino.exists() and not args.refazer:
                print(f"já existe  {destino.relative_to(RAIZ)}")
                continue
            try:
                tamanho = baixar(url, destino)
                print(f"baixado    {destino.relative_to(RAIZ)} ({tamanho / 1e6:.1f} MB)")
            except Exception as erro:
                falhas += 1
                print(f"FALHOU     {empresa} {periodo}: {erro}")
    if falhas:
        raise SystemExit(f"{falhas} arquivo(s) não baixaram. Confira os links em fontes.yaml.")


if __name__ == "__main__":
    main()
