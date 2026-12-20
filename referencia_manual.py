"""
Referencia manual de validación para la muestra A (recorte X=[0,500), Y=[0,400)).

Se construyó ANTES de procesar B y sin consultar las máscaras de los métodos 1 y 2.
Procedimiento:
  1. Inspección visual de A.png completa. Se marcó a mano un punto (x, y) dentro de cada
     poro válido que toca el recorte. Se descartaron a ojo: poros que tocan el borde de la
     imagen (p. ej. x≈400,y≈8 y x≈8,y≈180), polvo (puntos de < 200 px) y rayaduras.
  2. Cada poro se delimita con el criterio de "media altura": el borde está donde la
     intensidad cae a la mitad entre el interior del poro (mediana 7x7 en la semilla) y el
     fondo local (percentil 90 en una ventana de 120x120). Es el mismo criterio que usa un
     anotador al trazar el borde en el punto medio de la transición.
  3. Se toma la región conexa (8-conectividad) que contiene la semilla en la imagen
     completa y recién después se recorta a 500x400.
La única intervención manual es la lista SEMILLAS.
"""
from pathlib import Path
import cv2
import numpy as np

SEMILLAS = [  # (x, y) marcados a mano sobre A.png
    (75, 85), (190, 57), (320, 58), (447, 82),
    (77, 197), (200, 185), (335, 202), (448, 220),
    (85, 340), (203, 314), (337, 351), (455, 326),
]


def construir_referencia(ruta_img="A.png", salida="salidas/mascaras/referencia_A_recorte.png"):
    g = cv2.cvtColor(cv2.imread(ruta_img), cv2.COLOR_BGR2GRAY)
    ref = np.zeros_like(g)
    for x, y in SEMILLAS:
        ventana = g[max(0, y - 60):y + 60, max(0, x - 60):x + 60]
        interior = np.median(g[y - 3:y + 4, x - 3:x + 4])
        fondo = np.percentile(ventana, 90)
        t = (interior + fondo) / 2.0
        _, lab = cv2.connectedComponents((g < t).astype(np.uint8), connectivity=8)
        ref[lab == lab[y, x]] = 255
    recorte = ref[:400, :500]
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(salida, recorte)
    return recorte


if __name__ == "__main__":
    r = construir_referencia()
    print("Referencia guardada:", r.shape, "píxeles positivos:", int((r > 0).sum()))
