"""
calibrate_threshold.py

Ayuda a elegir un buen valor de --distance_threshold para el guardrail
anti-alucinación de generation.py. Ejecuta varias preguntas "dentro de
corpus" (deberían tener distancias bajas) y "fuera de corpus" (deberían
tener distancias altas), y muestra la mejor distancia obtenida en cada caso.

Uso:
    python src/calibrate_threshold.py
"""

from retrieval import Retriever

PREGUNTAS_DENTRO_DE_CORPUS = [
    "¿qué es DBSCAN?",
    "¿qué es un árbol de decisión?",
    "¿qué es una red neuronal convolucional?",
    "¿qué es el algoritmo A*?",
    "¿qué es el etiquetado POS?",
]

PREGUNTAS_FUERA_DE_CORPUS = [
    "¿qué es un gato?",
    "¿cuál es la receta de la tortilla de patatas?",
    "¿qué opina el máster sobre la computación cuántica?",
    "¿quién ganó el mundial de fútbol de 2022?",
]


def main():
    retriever = Retriever()

    print("=== Preguntas DENTRO de corpus (distancias deberían ser BAJAS) ===")
    dentro_distancias = []
    for q in PREGUNTAS_DENTRO_DE_CORPUS:
        hits = retriever.search(q, k=5)
        best = min(h["distance"] for h in hits)
        dentro_distancias.append(best)
        print(f"  {best:.4f}  <- {q}")

    print("\n=== Preguntas FUERA de corpus (distancias deberían ser ALTAS) ===")
    fuera_distancias = []
    for q in PREGUNTAS_FUERA_DE_CORPUS:
        hits = retriever.search(q, k=5)
        best = min(h["distance"] for h in hits)
        fuera_distancias.append(best)
        print(f"  {best:.4f}  <- {q}")

    print(f"\nDentro de corpus: min={min(dentro_distancias):.4f} max={max(dentro_distancias):.4f}")
    print(f"Fuera de corpus:  min={min(fuera_distancias):.4f} max={max(fuera_distancias):.4f}")

    sugerido = (max(dentro_distancias) + min(fuera_distancias)) / 2
    print(f"\nUmbral sugerido (punto medio entre ambos grupos): {sugerido:.4f}")
    print("Usa este valor con --distance_threshold en generation.py / app.py")


if __name__ == "__main__":
    main()