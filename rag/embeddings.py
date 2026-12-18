import numpy as np

from .config import DISPOSITIVO, MODELO_EMBEDDING


class Embedder:
    """Embeddings locais com sentence-transformers (roda sem API, na CPU mesmo)."""

    def __init__(self, nome: str = MODELO_EMBEDDING):
        from sentence_transformers import SentenceTransformer

        self.nome = nome
        self.modelo = SentenceTransformer(nome, device=DISPOSITIVO)
        # Modelos e5 esperam os prefixos "passage:" e "query:".
        self._e5 = "e5" in nome.lower()

    def trechos(self, textos: list[str]) -> np.ndarray:
        if self._e5:
            textos = [f"passage: {t}" for t in textos]
        vetores = self.modelo.encode(textos, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
        return np.asarray(vetores, dtype=np.float32)

    def pergunta(self, texto: str) -> np.ndarray:
        if self._e5:
            texto = f"query: {texto}"
        return np.asarray(self.modelo.encode([texto], normalize_embeddings=True)[0], dtype=np.float32)
