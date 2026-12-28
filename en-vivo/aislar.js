// Para usar varios núcleos del celular, el navegador pide dos encabezados que
// GitHub Pages no manda. Este service worker los agrega a la página.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", evento => evento.waitUntil(self.clients.claim()));
self.addEventListener("fetch", evento => {
  if (evento.request.mode !== "navigate") return;
  evento.respondWith(fetch(evento.request).then(respuesta => {
    const encabezados = new Headers(respuesta.headers);
    encabezados.set("Cross-Origin-Opener-Policy", "same-origin");
    encabezados.set("Cross-Origin-Embedder-Policy", "credentialless");
    return new Response(respuesta.body, { status: respuesta.status, statusText: respuesta.statusText, headers: encabezados });
  }));
});
