"""
Programa de Indexación Semántica Latente (LSI)
------------------------------------------------
Permite:
  1. Ingresar frases/títulos como "documentos" (tu base de datos).
  2. Construir un modelo LSI (TF-IDF + SVD) sobre esos documentos.
  3. Ingresar una nueva frase de consulta y obtener los documentos
     más similares semánticamente, ordenados por relevancia.

Requiere: scikit-learn, numpy
    pip install scikit-learn numpy
"""
ghh
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class BuscadorLSI:
    def __init__(self, n_componentes=100):
        """
        n_componentes: número de dimensiones latentes (topics) del SVD.
        Si tienes pocos documentos, este valor se ajustará automáticamente.
        """
        self.n_componentes = n_componentes
        self.documentos = []  # lista de frases/títulos originales
        self.vectorizer = None
        self.svd = None
        self.matriz_lsi = None  # representación de los documentos en el espacio latente

    def agregar_documento(self, texto):
        """Agrega un documento (frase/título) a la base de datos."""
        self.documentos.append(texto)

    def agregar_documentos(self, lista_textos):
        """Agrega varios documentos de una vez."""
        self.documentos.extend(lista_textos)

    def construir_indice(self):
        """
        Construye el modelo LSI a partir de todos los documentos agregados.
        Debe llamarse después de agregar los documentos y antes de consultar.
        """
        if len(self.documentos) < 2:
            raise ValueError("Se necesitan al menos 2 documentos para construir el índice.")

        # 1. Vectorización TF-IDF
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None  # puedes poner una lista de stopwords en español si quieres
        )
        matriz_tfidf = self.vectorizer.fit_transform(self.documentos)

        # 2. Reducción de dimensionalidad con SVD (esto es el "Latent Semantic")
        # n_componentes no puede ser mayor que min(n_documentos, n_terminos) - 1
        max_componentes = min(matriz_tfidf.shape) - 1
        n_comp = min(self.n_componentes, max_componentes) if max_componentes > 0 else 1
        n_comp = max(n_comp, 1)

        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.matriz_lsi = self.svd.fit_transform(matriz_tfidf)

        print(f"Índice construido con {len(self.documentos)} documentos "
              f"y {n_comp} dimensiones latentes.")

    def buscar(self, consulta, top_n=5):
        """
        Compara una frase de consulta contra todos los documentos indexados
        y devuelve los 'top_n' más similares (documento, score de similitud).
        """
        if self.vectorizer is None or self.svd is None:
            raise ValueError("Primero debes construir el índice con construir_indice().")

        # Proyectar la consulta al mismo espacio TF-IDF -> LSI
        vector_tfidf = self.vectorizer.transform([consulta])
        vector_lsi = self.svd.transform(vector_tfidf)

        # Calcular similitud de coseno contra todos los documentos
        similitudes = cosine_similarity(vector_lsi, self.matriz_lsi)[0]

        # Ordenar por similitud descendente
        indices_ordenados = np.argsort(similitudes)[::-1]

        resultados = []
        for idx in indices_ordenados[:top_n]:
            resultados.append((self.documentos[idx], float(similitudes[idx])))

        return resultados


def menu_interactivo():
    buscador = BuscadorLSI(n_componentes=100)

    print("=== Sistema de Búsqueda Semántica (LSI) ===")
    print("Primero ingresa tus documentos (frases o títulos).")
    print("Escribe 'fin' cuando termines de ingresar documentos.\n")

    while True:
        texto = input("Documento: ").strip()
        if texto.lower() == "fin":
            break
        if texto:
            buscador.agregar_documento(texto)

    if len(buscador.documentos) < 2:
        print("\nNecesitas al menos 2 documentos. Usando ejemplos de respaldo.")
        buscador.agregar_documentos([
            "El gato duerme en el sofá durante la tarde",
            "Los perros corren felices en el parque",
            "La inteligencia artificial transforma la tecnología moderna",
            "Los algoritmos de machine learning aprenden de los datos",
            "El clima en la montaña es frío durante el invierno",
        ])

    buscador.construir_indice()

    print("\n--- Listo para buscar ---")
    print("Escribe una frase de consulta (o 'salir' para terminar).\n")

    while True:
        consulta = input("Buscar: ").strip()
        if consulta.lower() == "salir":
            break
        if not consulta:
            continue

        resultados = buscador.buscar(consulta, top_n=5)

        print(f"\nResultados más similares a: '{consulta}'")
        for i, (doc, score) in enumerate(resultados, 1):
            print(f"  {i}. ({score:.4f}) {doc}")
        print()


if __name__ == "__main__":
    menu_interactivo()