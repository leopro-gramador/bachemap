// BacheMap en vivo: corre el modelo dentro del navegador, cuadro por cuadro.
//
// 1. La cámara da un cuadro de video y se ajusta a 416 x 416.
// 2. El modelo YOLO (modelo.onnx) regresa recuadros con su clase y seguridad.
// 3. Si el mismo daño sale en 3 de los últimos 5 cuadros, se guarda en el mapa.

const TAM = 416;
const SEGURIDAD_MINIMA = 0.25;  // con 0.35 se le iban 2 de cada 3 baches
const REPETICIONES = 3;       // cuadros en que debe salir un daño para guardarlo...
const MEMORIA = 5;            // ...de los últimos 5
const DISTANCIA_MINIMA = 10;  // metros; más cerca se toma como el mismo daño
const BACHE_GRANDE = 3;       // % de la imagen, igual que en funciones.py

const CLASES = ["grieta a lo largo", "grieta a lo ancho", "zona cuarteada", "bache"];
const COLORES = { alta: "red", media: "orange", baja: "blue" };

const $ = id => document.getElementById(id);
const video = $("video"), cuadros = $("cuadros"), dibujo = cuadros.getContext("2d");

const lienzo = document.createElement("canvas");
lienzo.width = lienzo.height = TAM;
const pincel = lienzo.getContext("2d", { willReadFrequently: true });

let motor, posicion = null, ultimos = [[], [], [], []];
let puntos = JSON.parse(localStorage.getItem("bachemap") || "[]");

// ---- Mapa ----
const mapa = L.map("mapa").setView([19.0433, -98.1981], 13);  // Zócalo de Puebla
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
  { maxZoom: 19, attribution: "&copy; OpenStreetMap" }).addTo(mapa);
const capa = L.layerGroup().addTo(mapa);
const yo = L.circleMarker([0, 0], { radius: 6, color: "#fff", weight: 2, fillColor: "#1d1d1f", fillOpacity: 1 });

function mostrarPuntos() {
  capa.clearLayers();
  for (const p of puntos) {
    L.circleMarker([p.lat, p.lon], { radius: 10, color: "#fff", weight: 2, fillColor: COLORES[p.gravedad], fillOpacity: .9 })
      .bindPopup(`${p.daño}. Gravedad estimada: ${p.gravedad}`).addTo(capa);
  }
  $("descargar").disabled = $("borrar").disabled = puntos.length === 0;
}

// ---- Reglas (las mismas que funciones.py) ----
function gravedad(clase, porcentaje) {
  if (clase === 3) return porcentaje >= BACHE_GRANDE ? "alta" : "media";
  return clase === 2 ? "media" : "baja";
}

function guardar(clase, porcentaje) {
  if (!posicion) return;
  const aqui = L.latLng(posicion.latitude, posicion.longitude);
  // Con mala señal el GPS se equivoca más, así que se pide más separación
  const separacion = Math.max(DISTANCIA_MINIMA, posicion.accuracy);
  if (puntos.some(p => p.clase === clase && aqui.distanceTo([p.lat, p.lon]) < separacion)) return;
  puntos.push({ clase, daño: CLASES[clase], gravedad: gravedad(clase, porcentaje),
    lat: +aqui.lat.toFixed(6), lon: +aqui.lng.toFixed(6), fecha: new Date().toLocaleDateString("sv") });
  localStorage.setItem("bachemap", JSON.stringify(puntos));
  mostrarPuntos();
}

// ---- Motor: el que corre el modelo ----
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ESPERA = 20000;  // ms máximos para probar la tarjeta gráfica
const RAPIDO = 120;  // ms por cuadro; si el procesador lo logra, no hace falta probar la tarjeta gráfica

// La primera visita se recarga una vez para que el navegador permita usar varios núcleos
if ("serviceWorker" in navigator && !window.crossOriginIsolated) {
  navigator.serviceWorker.register("aislar.js").then(() => navigator.serviceWorker.ready).then(() => {
    if (sessionStorage.getItem("recargada")) return;
    sessionStorage.setItem("recargada", "si");
    location.reload();
  }).catch(() => {});  // sin esto también funciona, solo que más lento
}

function cargarScript(url) {
  return new Promise((listo, falla) => {
    const script = document.createElement("script");
    script.src = url;
    script.onload = listo;
    script.onerror = () => falla(new Error("no se pudo descargar el motor del modelo"));
    document.head.append(script);
  });
}

async function crearMotor(archivo, proveedor, nombre) {
  await cargarScript(ORT + archivo);
  const libreria = window.ort;
  if (proveedor === "wasm") libreria.env.wasm.numThreads = nucleos();
  const sesion = await libreria.InferenceSession.create("modelo.onnx", { executionProviders: [proveedor] });
  const nuevo = { libreria, sesion, nombre };
  // Las primeras vueltas siempre son lentas, así que se mide después de calentar
  const prueba = Float32Array.from({ length: 3 * TAM * TAM }, (_, i) => (i * 7919 % 256) / 255);
  for (let i = 0; i < 2; i++) await correr(nuevo, prueba);
  const inicio = performance.now();
  for (let i = 0; i < 3; i++) nuevo.salida = (await correr(nuevo, prueba)).data;
  nuevo.ms = (performance.now() - inicio) / 3;
  return nuevo;
}

function nucleos() {
  return window.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
}

async function elegirMotor() {
  const cpu = await crearMotor("ort.wasm.min.js", "wasm", `procesador, ${nucleos()} núcleo(s)`);
  if (cpu.ms <= RAPIDO || !navigator.gpu) return cpu;
  try {
    const tarjeta = await navigator.gpu.requestAdapter();
    if (!tarjeta || tarjeta.info?.isFallbackAdapter) return cpu;  // no hay, o es simulada y muy lenta
    const limite = new Promise(listo => setTimeout(listo, ESPERA));
    const gpu = await Promise.race([crearMotor("ort.webgpu.min.js", "webgpu", "tarjeta gráfica"), limite]);
    if (gpu && gpu.ms < cpu.ms && diferencia(cpu.salida, gpu.salida) < 1) return gpu;
  } catch { /* hay celulares que anuncian WebGPU y no lo pueden usar */ }
  return cpu;
}

// Algunas tarjetas gráficas de celular calculan mal. Si no da lo mismo que el procesador, no se usa.
function diferencia(a, b) {
  let suma = 0;
  for (let i = 0; i < a.length; i++) suma += Math.abs(a[i] - b[i]);
  return suma / a.length;  // en pixeles, promedio
}

async function correr({ libreria, sesion }, datos) {
  const entrada = new libreria.Tensor("float32", datos, [1, 3, TAM, TAM]);
  return (await sesion.run({ [sesion.inputNames[0]]: entrada }))[sesion.outputNames[0]];
}

// ---- Modelo ----
function prepararCuadro() {
  // Se conserva la proporción del video y lo que sobra se rellena de gris
  const w = video.videoWidth, h = video.videoHeight, escala = TAM / Math.max(w, h);
  const x0 = (TAM - w * escala) / 2, y0 = (TAM - h * escala) / 2;
  pincel.fillStyle = "rgb(114,114,114)";
  pincel.fillRect(0, 0, TAM, TAM);
  pincel.drawImage(video, x0, y0, w * escala, h * escala);
  const pixeles = pincel.getImageData(0, 0, TAM, TAM).data, n = TAM * TAM;
  const datos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    datos[i] = pixeles[4 * i] / 255;
    datos[n + i] = pixeles[4 * i + 1] / 255;
    datos[2 * n + i] = pixeles[4 * i + 2] / 255;
  }
  return { datos, escala, x0, y0 };
}

function leerRecuadros(salida, { escala, x0, y0 }) {
  const [, filas, n] = salida.dims, d = salida.data, cajas = [];
  for (let i = 0; i < n; i++) {
    let clase = 0, seguridad = 0;
    for (let c = 0; c < filas - 4; c++) {
      const s = d[(4 + c) * n + i];
      if (s > seguridad) { seguridad = s; clase = c; }
    }
    if (seguridad < SEGURIDAD_MINIMA) continue;
    const w = d[2 * n + i] / escala, h = d[3 * n + i] / escala;
    cajas.push({ clase, seguridad, w, h, x: (d[i] - x0) / escala - w / 2, y: (d[n + i] - y0) / escala - h / 2 });
  }
  // Varios recuadros pueden señalar el mismo daño: se queda el más seguro
  cajas.sort((a, b) => b.seguridad - a.seguridad);
  const finales = [];
  for (const c of cajas) {
    if (!finales.some(f => f.clase === c.clase && encimados(f, c) > 0.45)) finales.push(c);
  }
  return finales;
}

function encimados(a, b) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  return w * h / (a.w * a.h + b.w * b.h - w * h);
}

function dibujar(cajas) {
  cuadros.width = video.videoWidth;
  cuadros.height = video.videoHeight;
  const grosor = Math.max(3, cuadros.width / 200), letra = Math.max(16, cuadros.width / 32);
  dibujo.lineWidth = grosor;
  dibujo.font = `600 ${letra}px system-ui, sans-serif`;
  for (const c of cajas) {
    const texto = `${CLASES[c.clase]} ${Math.round(c.seguridad * 100)}%`;
    dibujo.strokeStyle = dibujo.fillStyle = c.clase === 3 ? "#ff3b30" : "#ffcc00";
    dibujo.strokeRect(c.x, c.y, c.w, c.h);
    const y = Math.max(c.y, letra * 1.4);
    const ancho = dibujo.measureText(texto).width + letra * .6;
    const x = Math.max(0, Math.min(c.x, cuadros.width - ancho));  // que no se corte en la orilla
    dibujo.fillRect(x, y - letra * 1.4, ancho, letra * 1.4);
    dibujo.fillStyle = "#000";
    dibujo.fillText(texto, x + letra * .3, y - letra * .4);
  }
}

async function ciclo() {
  let antes = performance.now(), promedio = 0;
  while (video.srcObject) {
    const cuadro = prepararCuadro();
    const salida = await correr(motor, cuadro.datos);
    const cajas = leerRecuadros(salida, cuadro);
    dibujar(cajas);

    const area = video.videoWidth * video.videoHeight;
    for (let clase = 0; clase < CLASES.length; clase++) {
      const deClase = cajas.filter(c => c.clase === clase);
      ultimos[clase] = [...ultimos[clase], deClase.length > 0].slice(-MEMORIA);
      if (deClase.length && ultimos[clase].filter(Boolean).length >= REPETICIONES) {
        guardar(clase, Math.max(...deClase.map(c => c.w * c.h)) / area * 100);
      }
    }

    const ahora = performance.now(), fps = 1000 / (ahora - antes);
    antes = ahora;
    promedio = promedio ? promedio * .9 + fps * .1 : fps;
    const gps = posicion ? `GPS ±${Math.round(posicion.accuracy)} m` : "Buscando GPS, los daños aún no se guardan";
    $("estado").textContent = `${promedio.toFixed(1)} cuadros por segundo (${motor.nombre}). ${gps}. ${puntos.length} en el mapa.`;
    await new Promise(requestAnimationFrame);  // deja respirar a la página
  }
}

// ---- Botones ----
$("iniciar").addEventListener("click", async () => {
  if (video.srcObject) {
    video.srcObject.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    $("iniciar").textContent = "Encender cámara";
    $("estado").textContent = "La cámara está apagada.";
    return;
  }
  $("iniciar").disabled = true;
  try {
    $("estado").textContent = "Cargando el modelo y midiendo tu celular. La primera vez tarda más...";
    motor ??= await elegirMotor();
    $("estado").textContent = "Abriendo la cámara...";
    video.srcObject = await navigator.mediaDevices.getUserMedia(
      { video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false });
    await video.play();
    navigator.geolocation.watchPosition(p => {
      if (!posicion) mapa.setView([p.coords.latitude, p.coords.longitude], 17);
      posicion = p.coords;
      yo.setLatLng([posicion.latitude, posicion.longitude]).addTo(mapa);
    }, () => { posicion = null; }, { enableHighAccuracy: true, maximumAge: 1000 });
    $("iniciar").textContent = "Apagar cámara";
    ciclo().catch(mostrarError);
  } catch (error) {
    mostrarError(error);
  } finally {
    $("iniciar").disabled = false;
  }
});

function mostrarError(error) {
  $("estado").textContent = error.name === "NotAllowedError"
    ? "Falta permiso para usar la cámara. Actívalo en el navegador y vuelve a intentar."
    : `No se pudo iniciar: ${error.message}`;
}

$("descargar").addEventListener("click", () => {
  // Mismas columnas que reportes.csv de la app de fotos
  const filas = puntos.map(p => [p.lat, p.lon, `1 ${p.daño}`, p.gravedad, "", p.fecha].join(","));
  const archivo = new Blob([["lat,lon,daños,gravedad,referencia,fecha", ...filas].join("\n")], { type: "text/csv" });
  const enlace = document.createElement("a");
  enlace.href = URL.createObjectURL(archivo);
  enlace.download = "reportes.csv";
  enlace.click();
});

$("borrar").addEventListener("click", () => {
  puntos = [];
  localStorage.removeItem("bachemap");
  mostrarPuntos();
});

mostrarPuntos();
