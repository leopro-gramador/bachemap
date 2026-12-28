"""Pruebas de las reglas. Se corren con: python -m pytest"""
from PIL import Image

from funciones import gravedad, leer_gps, resumir, texto_reporte


def foto_con_gps(tmp_path, datos):
    foto = Image.new("RGB", (10, 10))
    exif = Image.Exif()
    exif.get_ifd(0x8825).update(datos)
    foto.save(tmp_path / "f.jpg", exif=exif)
    return Image.open(tmp_path / "f.jpg")


def test_gps_de_puebla(tmp_path):
    foto = foto_con_gps(tmp_path, {1: "N", 2: (19.0, 2.0, 35.88), 3: "W", 4: (98.0, 11.0, 53.16)})
    assert leer_gps(foto) == (19.0433, -98.1981)


def test_foto_sin_gps(tmp_path):
    assert leer_gps(Image.new("RGB", (10, 10))) is None
    assert leer_gps(foto_con_gps(tmp_path, {1: "N", 2: (0.0, 0.0, 0.0), 3: "W", 4: (0.0, 0.0, 0.0)})) is None
    assert leer_gps(foto_con_gps(tmp_path, {1: "N", 2: (19.0, 2.0, 35.0)})) is None


def test_gravedad():
    assert gravedad("D40", 5) == "alta"
    assert gravedad("D40", 1) == "media"
    assert gravedad("D20", 50) == "media"
    assert gravedad("D00", 50) == "baja"


def test_resumen_usa_lo_mas_grave():
    daños = [{"clase": "D00", "gravedad": "baja"}, {"clase": "D40", "gravedad": "alta"},
             {"clase": "D40", "gravedad": "media"}]
    assert resumir(daños) == ("2 baches, 1 grieta a lo largo", "alta")


def test_reporte():
    texto = texto_reporte({"lat": 19.04, "lon": -98.2, "daños": "1 bache", "gravedad": "alta",
                           "referencia": "", "fecha": ""})
    assert "https://maps.google.com/?q=19.04,-98.2" in texto
    assert "Referencia" not in texto and "Fecha" not in texto
