"""Las reglas de BacheMap: ubicacion, gravedad y texto del reporte.

Aqui no hay IA. El modelo solo encuentra los daños (ver app.py); lo demas son
reglas escritas a mano, para que se pueda explicar por que salio cada resultado.
"""
from collections import Counter

# Nombre de la clase en el dataset -> como se lo decimos a la gente
DAÑOS = {
    "D00": ("grieta a lo largo", "grietas a lo largo"),
    "D10": ("grieta a lo ancho", "grietas a lo ancho"),
    "D20": ("zona cuarteada", "zonas cuarteadas"),
    "D40": ("bache", "baches"),
}

NIVELES = ["baja", "media", "alta"]
COLORES = {"alta": "red", "media": "orange", "baja": "blue"}

# Un bache que ocupa al menos este porcentaje de la foto cuenta como grande
BACHE_GRANDE = 3.0


def leer_gps(foto):
    """Saca (latitud, longitud) de una foto. Regresa None si no trae ubicacion."""
    gps = foto.getexif().get_ifd(0x8825)  # 0x8825 = seccion GPS de los datos EXIF
    try:
        lat, lon = a_decimal(gps[2]), a_decimal(gps[4])
        if gps[1] == "S":
            lat = -lat
        if gps[3] == "W":
            lon = -lon
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    # Algunos celulares guardan 0, 0 cuando no alcanzaron a ubicarse
    if (lat, lon) == (0, 0) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return round(lat, 6), round(lon, 6)


def a_decimal(gms):
    """Convierte grados, minutos y segundos a un solo numero."""
    grados, minutos, segundos = (float(x) for x in gms)
    return grados + minutos / 60 + segundos / 3600


def gravedad(clase, porcentaje):
    """Gravedad estimada de un daño segun su tipo y cuanto ocupa en la foto.

    Es una estimacion: un bache chico fotografiado de cerca se ve grande.
    """
    if clase == "D40":
        return "alta" if porcentaje >= BACHE_GRANDE else "media"
    if clase == "D20":
        return "media"
    return "baja"


def resumir(daños):
    """Junta los daños de una foto: texto con el conteo y la gravedad mas alta."""
    conteo = Counter(d["clase"] for d in daños)
    partes = []
    for clase in ("D40", "D20", "D10", "D00"):  # del mas grave al menos grave
        n = conteo[clase]
        if n:
            partes.append(f"{n} {DAÑOS[clase][0] if n == 1 else DAÑOS[clase][1]}")
    peor = max((d["gravedad"] for d in daños), key=NIVELES.index)
    return ", ".join(partes), peor


def texto_reporte(reporte):
    """Arma el mensaje para mandar al municipio."""
    lat, lon = reporte["lat"], reporte["lon"]
    lineas = ["Buen día. Quiero reportar daños en la calle.", ""]
    if reporte.get("referencia"):
        lineas.append(f"Referencia: {reporte['referencia']}")
    lineas += [
        f"Ubicación: https://maps.google.com/?q={lat},{lon}",
        f"Daños: {reporte['daños']}",
        f"Gravedad estimada: {reporte['gravedad']}",
    ]
    if reporte.get("fecha"):
        lineas.append(f"Fecha de la foto: {reporte['fecha']}")
    lineas += ["", "Adjunto la foto. Gracias."]
    return "\n".join(lineas)
