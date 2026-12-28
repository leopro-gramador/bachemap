"""Entrena el detector de baches.

Con GPU (Google Colab):  python entrenar.py datos/data.yaml
Sin GPU (prueba rapida): python entrenar.py datos/data.yaml --modelo yolo11n.pt --tam 416 --horas 1.25
"""
import argparse

from ultralytics import YOLO

opciones = argparse.ArgumentParser()
opciones.add_argument("datos", help="ruta de data.yaml")
opciones.add_argument("--modelo", default="yolo11s.pt", help="modelo ya entrenado con COCO del que partimos")
opciones.add_argument("--tam", type=int, default=640, help="tamaño de la foto en pixeles")
opciones.add_argument("--epocas", type=int, default=50, help="vueltas completas a los datos")
opciones.add_argument("--horas", type=float, help="limite de tiempo; si se pone, manda sobre --epocas")
o = opciones.parse_args()

# Transfer learning: el modelo ya sabe reconocer formas y texturas por COCO.
# Aqui solo aprende como se ven los baches y las grietas.
modelo = YOLO(o.modelo)
modelo.train(data=o.datos, imgsz=o.tam, epochs=o.epocas, time=o.horas,
             batch=16, patience=15, seed=0, name="bachemap", exist_ok=True)

# Calificacion por clase con las fotos que el modelo no vio
resultado = YOLO(modelo.trainer.best).val(data=o.datos, imgsz=o.tam)
print("\nmAP50 por clase")
for i, valor in zip(resultado.box.ap_class_index, resultado.box.ap50):
    print(f"  {resultado.names[i]}: {valor:.3f}")
print(f"  promedio: {resultado.box.map50:.3f}")
print("Modelo guardado en:", modelo.trainer.best)
