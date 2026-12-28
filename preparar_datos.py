"""Convierte el dataset RDD2022 (fotos + etiquetas XML) al formato que usa YOLO.

Uso:  python preparar_datos.py CARPETA_RDD2022 CARPETA_SALIDA [CARPETA_EXTRA]

CARPETA_EXTRA es opcional: otra carpeta con paises (Japon y Chequia). De ahi solo se
toman las fotos con baches, y solo para entrenar. Asi la calificacion no cambia de
examen y se pueden comparar los modelos.

RDD2022 trae un archivo XML por foto con las esquinas de cada recuadro en pixeles.
YOLO pide un TXT por foto, con una linea por recuadro:
    clase  centro_x  centro_y  ancho  alto      (todo entre 0 y 1)
"""
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Las 4 clases que usamos. Las demas etiquetas (alcantarillas, lineas borradas,
# parches) no son un daño que queramos reportar, asi que se ignoran.
CLASES = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
PAISES = ["India", "China_MotorBike"]
PAISES_EXTRA = ["Japan", "Czech"]

BLOQUE = 50          # fotos seguidas que van juntas
VALIDACION = 0.15    # parte de los datos que el modelo no ve al entrenar
VACIAS = 0.15        # fotos sin daño que se quedan, para reducir falsas alarmas


def leer_xml(ruta):
    """Regresa las lineas en formato YOLO de una foto."""
    raiz = ET.parse(ruta).getroot()
    ancho = float(raiz.find("size/width").text)
    alto = float(raiz.find("size/height").text)
    lineas = []
    for objeto in raiz.iter("object"):
        clase = CLASES.get(objeto.find("name").text)
        if clase is None:
            continue
        caja = objeto.find("bndbox")
        x1, y1, x2, y2 = (float(caja.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        # Algunas cajas se salen un poco de la foto: se recortan al borde
        x1, x2 = max(0, x1), min(ancho, x2)
        y1, y2 = max(0, y1), min(alto, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lineas.append(f"{clase} {(x1 + x2) / 2 / ancho:.6f} {(y1 + y2) / 2 / alto:.6f} "
                      f"{(x2 - x1) / ancho:.6f} {(y2 - y1) / alto:.6f}")
    return lineas


def guardar(foto, lineas, salida, parte):
    for carpeta in ("images", "labels"):
        (salida / carpeta / parte).mkdir(parents=True, exist_ok=True)
    shutil.copy(foto, salida / "images" / parte / foto.name)
    (salida / "labels" / parte / f"{foto.stem}.txt").write_text("\n".join(lineas))


def agregar_extra(extra, salida):
    """Suma a train las fotos con baches de otros paises. Regresa cuantas fueron."""
    total = 0
    for pais in PAISES_EXTRA:
        for foto in sorted((extra / pais / "images").glob("*.jpg")):
            lineas = leer_xml(extra / pais / "annotations" / "xmls" / f"{foto.stem}.xml")
            if any(linea.startswith(f"{CLASES['D40']} ") for linea in lineas):
                guardar(foto, lineas, salida, "train")
                total += 1
    return total


def main(origen, salida, extra=None):
    random.seed(0)  # siempre sale la misma division
    conteo = {"train": 0, "val": 0}
    for pais in PAISES:
        fotos = sorted((origen / pais / "train" / "images").glob("*.jpg"))
        # Las fotos seguidas son casi iguales (se tomaron desde un vehiculo en
        # movimiento). Si una cae en train y su vecina en val, la calificacion
        # sale inflada. Por eso se reparten bloques completos, no fotos sueltas.
        bloques = [fotos[i:i + BLOQUE] for i in range(0, len(fotos), BLOQUE)]
        random.shuffle(bloques)
        n_val = round(len(bloques) * VALIDACION)
        for i, bloque in enumerate(bloques):
            parte = "val" if i < n_val else "train"
            for foto in bloque:
                xml = foto.parents[1] / "annotations" / "xmls" / f"{foto.stem}.xml"
                lineas = leer_xml(xml)
                if not lineas and random.random() > VACIAS:
                    continue
                guardar(foto, lineas, salida, parte)
                conteo[parte] += 1

    if extra:
        conteo["train"] += agregar_extra(extra, salida)

    nombres = "\n".join(f"  {i}: {c}" for c, i in CLASES.items())
    (salida / "data.yaml").write_text(
        f"path: {salida.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{nombres}\n")
    print("Fotos:", conteo)


if __name__ == "__main__":
    main(*(Path(ruta) for ruta in sys.argv[1:]))
