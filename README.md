# BacheMap

**Upload photos of a damaged street. BacheMap finds the potholes and cracks, puts them on a map and writes the report for the city.**

*Bache* is Spanish for pothole. The app is in Spanish because it is made for people in Puebla, Mexico.

Built for **Cosmo Hacks 2026** (Tech for Student & Community Life), College/University division.

- Live camera version (open it on a phone): https://leopro-gramador.github.io/bachemap/en-vivo/
- Photo app: _(link pending)_
- Demo video: _(link pending)_

## The problem

The city of Puebla repaired [226,536 potholes in 2025, at a cost of 154.3 million pesos](https://www.publimetro.com.mx/puebla/2026/08/30/cuanto-cuesta-reparar-un-bache-esto-gastan-ayuntamiento-y-estado-en-pavimentacion). Residents can report them, but a useful report needs the exact place, what the damage is and how bad it looks. BacheMap gets all three from a photo.

## What it does

1. You upload one or more photos of the street.
2. A YOLO11 model finds four kinds of damage: potholes, alligator cracking, longitudinal cracks and transverse cracks.
3. The app reads the GPS position stored in each photo. If there is none, you click the spot on the map.
4. Every photo becomes a point on the map, colored by estimated severity.
5. You copy a ready-to-send report, or download them all as CSV.

Photos are never saved. They stay in memory while the page is open.

## How it works

| File | What it does |
| --- | --- |
| `app.py` | The page: upload, detection, map and reports (Streamlit + Folium) |
| `funciones.py` | GPS reading, severity rules and report text. No AI here |
| `preparar_datos.py` | Turns the RDD2022 labels into YOLO format and splits the photos |
| `entrenar.py` | Trains and scores the model |
| `entrenamiento.ipynb` | The same training, step by step, on a Google Colab GPU |
| `en-vivo/` | Prototype of a live version: the phone camera, with the model running in the browser |
| `test_funciones.py` | Tests for the rules |

**Severity is a rule, not a prediction.** A pothole that fills at least 3% of the photo is *high*, a smaller one is *medium*, alligator cracking is *medium* and single cracks are *low*. A small pothole photographed up close looks big, so the app always calls it an estimate.

## The model

- **Starting point:** YOLO11 pretrained on COCO, fine-tuned on road photos (transfer learning).
- **Data:** the India and China (motorbike) parts of [RDD2022](https://github.com/sekilab/RoadDamageDetector). India has most of the potholes.
- **Split:** 4,954 photos to train and 892 to validate. Neighboring photos were taken seconds apart from a moving vehicle, so they are split in blocks of 50. Splitting them one by one would leak near-copies into validation and inflate the score.

**Results** on the 892 validation photos (YOLO11s, 640 px, 50 epochs on a Colab T4 GPU):

| Damage | mAP50 | Precision | Recall |
| --- | --- | --- | --- |
| Transverse crack (D10) | 0.852 | 0.71 | 0.87 |
| Alligator cracking (D20) | 0.721 | 0.67 | 0.66 |
| Longitudinal crack (D00) | 0.713 | 0.68 | 0.68 |
| Pothole (D40) | 0.518 | 0.59 | 0.46 |
| **All** | **0.701** | | |

Precision (how many detections are right) and recall (how much of the damage is found) are measured at the app's confidence threshold, 0.25. Potholes are the weakest class. Lowering the threshold to 0.15 finds more of them (recall 0.56), but then more than half of the pothole detections are wrong (precision 0.43), so the app keeps 0.25.

### Live version

`en-vivo/` is a web page that runs a smaller model (YOLO11n, 416 px) inside the phone's browser with ONNX Runtime Web. The video never leaves the phone. It uses several CPU cores and tries the GPU when the CPU is slow, then keeps the faster one. Damage has to appear in three of the last five frames before it is saved to the map, which filters out one-frame mistakes.

The small model scores mAP50 0.680 on the same validation photos: D10 0.857, D20 0.690, D00 0.685 and potholes 0.487. The page has been tested with a simulated camera and GPS, not yet on a real phone.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`.

## Limits

- The model misses about half of the potholes in the validation photos.
- The model has not been trained on streets in Mexico.
- Shadows, patches and manhole covers can be mistaken for damage. Check each result before sending it.
- The map shows the photos of the current session plus the ones saved in `reportes.csv`. There is no shared database yet.
- WhatsApp and some phone browsers remove the location from photos.

## How AI was used

- **In the product:** the YOLO11 model detects the damage. Everything else is hand-written rules.
- **To build it:** Claude (Anthropic) wrote the first version of the code, the tests and this README from the idea and direction of the author.

## Prior work

The idea of a YOLO model behind a Streamlit page comes from my earlier project [Testigo](https://github.com/leopro-gramador/testigo) (dashboard warning lights). BacheMap has a different problem, dataset, model and code.

## Credits

- RDD2022 dataset: Arya et al., [arXiv:2209.08538](https://arxiv.org/abs/2209.08538), CC BY-SA 4.0
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), AGPL-3.0
- Map data: OpenStreetMap contributors
