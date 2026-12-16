"use strict";

// Landing page: as soon as the page has fully loaded, download both models in the
// background so the camera page opens ready. Files go into the same Cache
// Storage that app.js and speech-input.js read, so they are never downloaded
// twice. If the child leaves the page early, finished files stay cached and the
// app downloads only the rest.
//
// Keep these names in sync with app.js (expandedCacheName) and speech-input.js
// (runtimeCacheName, vadModelUrl, speechFolder).
(() => {
  const CACHE_NAME = "misk-expanded-model-v5";
  const objectFolder = new URL("vendor/expanded-lite/", document.baseURI);
  const speechFolder = new URL("vendor/moonshine/", document.baseURI);
  const vadUrl = new URL("vendor/vad/silero_vad.onnx", document.baseURI);
  const statusLine = document.getElementById("preload-status");

  // Shows progress of the object model under the start button. The voice model
  // keeps loading quietly after "ready".
  function show(text, ready = false) {
    if (!statusLine) return;
    statusLine.hidden = false;
    statusLine.textContent = text;
    statusLine.classList.toggle("ready", ready);
  }
  const arabicNumber = (n) => n.toLocaleString("ar-EG");

  const connection = navigator.connection;
  // Respect "data saver" and very slow connections: the models are big.
  if (!window.caches || connection?.saveData || /(^|-)2g$/.test(connection?.effectiveType ?? "")) return;

  async function json(url) {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`Could not read ${url}`);
    return response.json();
  }

  // Downloads one file into the cache unless it is already there, whole.
  async function keep(cache, url, bytes) {
    const cached = await cache.match(url).catch(() => null);
    if (cached) {
      const size = (await cached.arrayBuffer().catch(() => null))?.byteLength;
      if (size === bytes) return;
    }
    const response = await fetch(url, { priority: "low" });
    if (!response.ok) throw new Error(`Download failed: ${url}`);
    const data = await response.arrayBuffer();
    if (data.byteLength !== bytes) throw new Error(`Incomplete file: ${url}`);
    await cache.put(url, new Response(data));
  }

  async function preloadObjectModel(cache) {
    const assets = await json(new URL("assets.json", objectFolder));
    const parts = Object.values(assets).flatMap((entry) => entry.parts ?? []);
    const total = parts.reduce((sum, { bytes }) => sum + bytes, 0);
    let done = 0;
    show(`نجهّز لك التطبيق… ${arabicNumber(0)}٪`);
    for (const { name, bytes } of parts) {
      await keep(cache, new URL(name, objectFolder).href, bytes);
      done += bytes;
      show(`نجهّز لك التطبيق… ${arabicNumber(Math.floor(100 * done / total))}٪`);
    }
    show("التطبيق جاهز، ابدأ التجربة!", true);
  }

  async function preloadVoiceModel(cache) {
    const assets = await json(new URL("assets.json", speechFolder));
    await keep(cache, vadUrl.href, assets.silero);
    for (const lang of ["ar", "en"]) {
      for (const [name, bytes] of Object.entries(assets[lang])) {
        await keep(cache, new URL(`${lang}/${name}`, speechFolder).href, bytes);
      }
    }
  }

  async function preload() {
    const cache = await caches.open(CACHE_NAME);
    // Both models start together; each one downloads one file at a time.
    await Promise.all([
      preloadObjectModel(cache).catch((error) => {
        if (statusLine) statusLine.hidden = true;
        console.info("[preload] object model:", error.message);
      }),
      preloadVoiceModel(cache).catch((error) => {
        console.info("[preload] voice model:", error.message);
      }),
    ]);
    console.info("[preload] done");
  }

  // "load" fires only after the whole page (fonts, styles, pictures) is ready.
  if (document.readyState === "complete") preload();
  else window.addEventListener("load", preload, { once: true });
})();
