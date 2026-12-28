# BacheMap: sube fotos de la calle, encuentra los baches y ponlos en un mapa.
#
# Como funciona:
#   1. Un modelo YOLO11 entrenado con fotos de calles (best.pt) encuentra los daños.
#   2. La ubicacion sale de los datos GPS de la foto, o la marcas en el mapa.
#   3. Las reglas de funciones.py estiman la gravedad y arman el reporte.
#
# Las fotos no se guardan: viven en la memoria mientras la pagina esta abierta.

import base64
import csv
import hashlib
import io
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_folium import st_folium
from ultralytics import YOLO

from funciones import COLORES, DAÑOS, NIVELES, gravedad, leer_gps, resumir, texto_reporte

PUEBLA = (19.0433, -98.1981)  # Zocalo de Puebla
SEGURIDAD_MINIMA = 0.25
COLUMNAS = ["lat", "lon", "daños", "gravedad", "referencia", "fecha"]

st.set_page_config(page_title="BacheMap", layout="wide")


@st.cache_resource
def cargar_modelo():
    return YOLO("best.pt")


def analizar(archivo):
    """Corre el modelo en una foto y regresa todo lo que necesita la pagina."""
    original = Image.open(archivo)
    fecha = original.getexif().get(306, "")[:10].replace(":", "-")  # 306 = fecha
    ubicacion = leer_gps(original)
    # exif_transpose endereza las fotos de celular que vienen giradas
    foto = ImageOps.exif_transpose(original).convert("RGB")
    foto.thumbnail((1600, 1600))

    modelo = cargar_modelo()
    resultado = modelo.predict(foto, conf=SEGURIDAD_MINIMA, verbose=False)[0]
    daños = []
    for caja in resultado.boxes:
        clase = modelo.names[int(caja.cls)]
        _, _, ancho, alto = caja.xywhn[0].tolist()  # tamaño entre 0 y 1
        daños.append({"clase": clase, "gravedad": gravedad(clase, ancho * alto * 100)})

    # Etiquetas en español en los recuadros, en vez de D00, D10...
    resultado.names = {i: DAÑOS[c][0] for i, c in modelo.names.items()}
    # La foto marcada viene en BGR; [..., ::-1] la pasa a RGB
    marcada = Image.fromarray(resultado.plot()[..., ::-1])
    return {"nombre": archivo.name, "marcada": marcada, "daños": daños,
            "ubicacion": ubicacion, "fecha": fecha, "referencia": ""}


def miniatura(foto):
    """Foto chica en texto base64, para meterla en el globo del mapa."""
    chica = foto.copy()
    chica.thumbnail((240, 240))
    memoria = io.BytesIO()
    chica.save(memoria, "JPEG", quality=70)
    return base64.b64encode(memoria.getvalue()).decode()


def poner_punto(mapa, lugar, nivel, titulo, globo):
    folium.CircleMarker(lugar, radius=11, color="white", weight=2, fill=True,
                        fill_color=COLORES[nivel], fill_opacity=0.9,
                        tooltip=titulo, popup=globo).add_to(mapa)


def cargar_publicados():
    """Reportes ya guardados en el repositorio (reportes.csv)."""
    ruta = Path("reportes.csv")
    if not ruta.exists():
        return []
    with ruta.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# st.session_state guarda los datos entre un clic y otro
fotos = st.session_state.setdefault("fotos", {})

st.title("BacheMap")
st.write("Sube fotos de la calle. BacheMap encuentra los baches y las grietas, los pone "
         "en un mapa y te arma el reporte para el municipio.")

archivos = st.file_uploader("Fotos de la calle", type=["jpg", "jpeg", "png", "webp"],
                            accept_multiple_files=True)

subidas = []
for archivo in archivos:
    llave = hashlib.md5(archivo.getvalue()).hexdigest()  # la misma foto no se repite
    if llave not in fotos:
        with st.spinner(f"Buscando daños en {archivo.name}..."):
            fotos[llave] = analizar(archivo)
    if llave not in subidas:
        subidas.append(llave)

con_daño = [k for k in subidas if fotos[k]["daños"]]
sin_ubicar = [k for k in con_daño if fotos[k]["ubicacion"] is None]

# ---- Mapa ----
elegida = None
if sin_ubicar:
    elegida = st.selectbox(
        "Estas fotos no traen ubicación. Elige una y haz clic en el mapa donde la tomaste:",
        sin_ubicar, format_func=lambda k: fotos[k]["nombre"])

mapa = folium.Map(location=PUEBLA, zoom_start=13)
puntos = []

for r in cargar_publicados():
    punto = (float(r["lat"]), float(r["lon"]))
    puntos.append(punto)
    poner_punto(mapa, punto, r["gravedad"], r["daños"], f"{r['daños']} ({r['fecha']})")

reportes = []
for llave in con_daño:
    f = fotos[llave]
    if f["ubicacion"] is None:
        continue
    texto, peor = resumir(f["daños"])
    puntos.append(f["ubicacion"])
    reportes.append({"llave": llave, "lat": f["ubicacion"][0], "lon": f["ubicacion"][1],
                     "daños": texto, "gravedad": peor, "fecha": f["fecha"]})
    globo = (f'<img src="data:image/jpeg;base64,{miniatura(f["marcada"])}"><br>'
             f"<b>{texto}</b><br>Gravedad estimada: {peor}")
    poner_punto(mapa, f["ubicacion"], peor, texto, folium.Popup(globo, max_width=260))

if len(puntos) > 1:
    mapa.fit_bounds(puntos, max_zoom=16)
elif puntos:
    mapa.location = list(puntos[0])

clic = st_folium(mapa, height=430, use_container_width=True, key="mapa",
                 returned_objects=["last_clicked"])["last_clicked"]
st.caption("Rojo: gravedad alta. Naranja: media. Azul: baja.")

if clic and clic != st.session_state.get("ultimo_clic"):
    st.session_state["ultimo_clic"] = clic
    if elegida:
        fotos[elegida]["ubicacion"] = (round(clic["lat"], 6), round(clic["lng"], 6))
        st.rerun()

# ---- Reportes, los mas graves primero ----
reportes.sort(key=lambda r: NIVELES.index(r["gravedad"]), reverse=True)
if reportes:
    st.header("Reportes")
for r in reportes:
    f = fotos[r["llave"]]
    izquierda, derecha = st.columns(2)
    izquierda.image(f["marcada"], caption=f["nombre"], width="stretch")
    with derecha:
        st.subheader(f"Gravedad {r['gravedad']}: {r['daños']}")
        f["referencia"] = st.text_input("Calle o referencia (opcional)", f["referencia"],
                                        key="ref" + r["llave"])
        r["referencia"] = f["referencia"]
        st.code(texto_reporte(r), language=None, wrap_lines=True)
        st.caption("Revisa que el daño sea real antes de mandarlo. En Puebla los baches "
                   "se reportan en la línea 072.")
        if st.button("Cambiar ubicación", key="mover" + r["llave"]):
            f["ubicacion"] = None
            st.rerun()

if reportes:
    tabla = pd.DataFrame(reportes)[COLUMNAS]
    st.download_button("Descargar reportes (CSV)", tabla.to_csv(index=False).encode("utf-8"),
                       "reportes.csv", "text/csv")

# ---- Fotos que no llegaron al mapa ----
for llave in sin_ubicar:
    st.image(fotos[llave]["marcada"], width=420,
             caption=f"{fotos[llave]['nombre']}: falta marcar su ubicación en el mapa")
for llave in subidas:
    if not fotos[llave]["daños"]:
        st.info(f"No encontré daños en {fotos[llave]['nombre']}. Prueba con una foto más "
                "cerca y con buena luz.")

st.caption("BacheMap usa inteligencia artificial y puede equivocarse. La gravedad es una "
           "estimación a partir de la foto. Toma las fotos a pie, nunca manejando.")
