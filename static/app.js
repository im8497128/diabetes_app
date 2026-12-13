const $ = (id) => document.getElementById(id);
const form = $("form");
const NIVELES = { bajo: "Riesgo bajo", moderado: "Riesgo moderado", alto: "Riesgo alto" };
let ultimaEntrada = null;

/* ---------- pestañas ---------- */
function mostrarVista(cual) {
  const eval_ = cual === "eval";
  $("vista-eval").hidden = !eval_;
  $("vista-pac").hidden = eval_;
  $("tab-eval").setAttribute("aria-selected", eval_);
  $("tab-pac").setAttribute("aria-selected", !eval_);
  if (!eval_) cargarPacientes();
}
$("tab-eval").addEventListener("click", () => mostrarVista("eval"));
$("tab-pac").addEventListener("click", () => mostrarVista("pac"));

/* ---------- utilidades ---------- */
async function api(url, opciones) {
  const r = await fetch(url, opciones);
  if (r.status === 204) return null;
  const datos = await r.json();
  if (!r.ok) throw new Error(datos.error || "Ocurrió un error inesperado.");
  return datos;
}
const post = (url, cuerpo) =>
  api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo) });

function mostrarError(msg) {
  const el = $("error");
  el.textContent = msg;
  el.hidden = !msg;
}

/* ---------- IMC en vivo ---------- */
function actualizarIMC() {
  const peso = parseFloat(form.peso_kg.value);
  const talla = parseFloat(form.talla_cm.value) / 100;
  $("imc-valor").textContent = peso > 0 && talla > 0 ? (peso / talla ** 2).toFixed(1) : "—";
}
form.peso_kg.addEventListener("input", actualizarIMC);
form.talla_cm.addEventListener("input", actualizarIMC);

/* ---------- calcular riesgo ---------- */
function leerFormulario() {
  const datos = {};
  for (const el of form.elements) {
    if (el.name) datos[el.name] = el.value.trim();
  }
  return datos;
}

function validar() {
  let primero = null;
  for (const el of form.elements) {
    if (!el.name || el.name === "codigo") continue;
    const vacio = el.value.trim() === "";
    const fuera = !vacio && el.type === "number" &&
      (Number(el.value) < Number(el.min) || Number(el.value) > Number(el.max));
    el.classList.toggle("invalido", vacio || fuera);
    if ((vacio || fuera) && !primero) primero = el;
  }
  if (primero) {
    primero.focus();
    mostrarError("Revise los campos marcados: todos son obligatorios y deben estar dentro del rango permitido.");
    return false;
  }
  mostrarError("");
  return true;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!validar()) return;
  const datos = leerFormulario();
  try {
    const r = await post("/api/predecir", datos);
    ultimaEntrada = datos;
    mostrarResultado(r);
  } catch (err) {
    mostrarError(err.message);
  }
});

form.addEventListener("reset", () => {
  setTimeout(() => {
    actualizarIMC();
    mostrarError("");
    form.querySelectorAll(".invalido").forEach((el) => el.classList.remove("invalido"));
    $("contenido").hidden = true;
    $("vacio").hidden = false;
    ultimaEntrada = null;
  });
});

function mostrarResultado(r) {
  const pct = Math.round(r.probabilidad * 100);
  $("vacio").hidden = true;
  $("contenido").hidden = false;
  $("guardado").hidden = true;
  $("guardar").disabled = false;

  $("pct").textContent = pct;
  const nivel = $("nivel");
  nivel.textContent = NIVELES[r.nivel];
  nivel.className = "nivel " + r.nivel;
  $("marcador").style.left = Math.min(pct, 99) + "%";

  $("avisos").innerHTML = r.avisos.map((a) => `<p class="aviso">${a}</p>`).join("");

  const maximo = Math.max(...r.factores.map((f) => Math.abs(f.efecto)), 0.01);
  $("factores").innerHTML = r.factores.map((f) => `
    <li>
      <div class="fila"><span>${f.etiqueta}</span><span>${f.valor}</span></div>
      <div class="barra" title="${f.sentido === "aumenta" ? "Aumenta" : "Reduce"} el riesgo">
        <i class="${f.sentido}" style="width:${Math.max(6, (Math.abs(f.efecto) / maximo) * 100)}%"></i>
      </div>
    </li>`).join("") +
    `<p class="leyenda">Rojo: aumenta el riesgo. Verde: lo reduce.</p>`;

  $("recomendaciones").innerHTML = r.recomendaciones.map((t) => `<li>${t}</li>`).join("");
}

/* ---------- guardar ---------- */
$("guardar").addEventListener("click", async () => {
  if (!ultimaEntrada) return;
  try {
    await post("/api/pacientes", ultimaEntrada);
    $("guardado").hidden = false;
    $("guardar").disabled = true;
  } catch (err) {
    mostrarError(err.message);
  }
});

/* ---------- pacientes ---------- */
async function cargarPacientes() {
  const [filas, resumen] = await Promise.all([api("/api/pacientes"), api("/api/resumen")]);
  $("resumen").textContent = resumen.total
    ? `${resumen.total} evaluaciones: ${resumen.alto} de riesgo alto, ${resumen.moderado} moderado y ${resumen.bajo} bajo.`
    : "";
  $("tabla-vacia").hidden = filas.length > 0;

  $("tabla").innerHTML = filas.map((f) => `
    <tr>
      <td>${new Date(f.fecha).toLocaleString("es-DO", { dateStyle: "short", timeStyle: "short" })}</td>
      <td>${escapar(f.codigo)}</td>
      <td class="num">${f.edad}</td>
      <td class="num">${f.imc}</td>
      <td class="num">${f.glucosa} mg/dL</td>
      <td class="num">${Math.round(f.probabilidad * 100)} %<span class="etiqueta ${f.nivel}">${f.nivel}</span></td>
      <td><button class="borrar" data-id="${f.id}">Eliminar</button></td>
    </tr>`).join("");
}

function escapar(t) {
  return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

$("tabla").addEventListener("click", async (e) => {
  const id = e.target.dataset.id;
  if (!id || !confirm("¿Eliminar esta evaluación del registro?")) return;
  await api(`/api/pacientes/${id}`, { method: "DELETE" });
  cargarPacientes();
});

/* ---------- información del modelo ---------- */
(async function () {
  try {
    const m = await api("/api/modelo");
    $("banner-demo").hidden = !m.demostracion;
    $("pie-modelo").textContent =
      `Modelo de regresión logística entrenado con ${m.registros.toLocaleString("es-DO")} registros ` +
      `(${m.origen}). AUC ${m.auc}, sensibilidad ${Math.round(m.sensibilidad * 100)} % y ` +
      `especificidad ${Math.round(m.especificidad * 100)} % con el umbral de 25 %.`;
  } catch {
    $("pie-modelo").textContent = "";
  }
})();
