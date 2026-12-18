"""Gera os índices a partir dos PDFs em data/raw.

    python -m rag.indexar              # os dois modos
    python -m rag.indexar --modo tabelas
"""
import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import DIR_INDICE
from .embeddings import Embedder
from .ingestao import MODOS, Trecho, gerar_trechos


def salvar_indice(modo: str, trechos: list[Trecho], matriz: np.ndarray, nome_embedding: str,
                  dir_indice: Path = DIR_INDICE) -> None:
    destino = dir_indice / modo
    destino.mkdir(parents=True, exist_ok=True)
    with open(destino / "trechos.jsonl", "w", encoding="utf-8") as f:
        for t in trechos:
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
    np.save(destino / "embeddings.npy", matriz)
    (destino / "meta.json").write_text(json.dumps({"embedding": nome_embedding, "trechos": len(trechos)}))


def carregar_indice(modo: str, dir_indice: Path = DIR_INDICE) -> tuple[list[Trecho], np.ndarray, dict]:
    origem = dir_indice / modo
    if not (origem / "trechos.jsonl").exists():
        raise FileNotFoundError(f"Índice '{modo}' não encontrado. Rode: python -m rag.indexar --modo {modo}")
    with open(origem / "trechos.jsonl", encoding="utf-8") as f:
        trechos = [Trecho(**json.loads(linha)) for linha in f]
    matriz = np.load(origem / "embeddings.npy")
    meta = json.loads((origem / "meta.json").read_text())
    return trechos, matriz, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=[*MODOS, "ambos"], default="ambos")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    embedder = Embedder()
    for modo in MODOS if args.modo == "ambos" else [args.modo]:
        trechos = gerar_trechos(modo)
        if not trechos:
            raise SystemExit("Nenhum PDF encontrado. Coloque os arquivos em data/raw/<empresa>/<periodo>.pdf")
        matriz = embedder.trechos([t.texto for t in trechos])
        salvar_indice(modo, trechos, matriz, embedder.nome)
        print(f"Índice '{modo}': {len(trechos)} trechos salvos em {DIR_INDICE / modo}")


if __name__ == "__main__":
    main()
