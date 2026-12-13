"""Modelo de riesgo de diabetes tipo 2.

Uso por línea de comandos:
    python model.py        # (re)entrena el modelo

Si existe data/historial_clinico.csv se entrena con esos datos reales.
Si no existe, se usan datos sintéticos de demostración.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DATA_CSV = BASE / "data" / "historial_clinico.csv"
MODEL_PATH = BASE / "model" / "modelo.joblib"
META_PATH = BASE / "model" / "meta.json"

# nombre: (etiqueta, mínimo, máximo, unidad)
CAMPOS = {
    "edad": ("Edad", 18, 100, "años"),
    "sexo": ("Sexo", 0, 1, ""),
    "imc": ("IMC", 14, 60, "kg/m²"),
    "cintura_cm": ("Circunferencia de cintura", 50, 200, "cm"),
    "glucosa_ayunas": ("Glucosa en ayunas", 50, 400, "mg/dL"),
    "presion_sistolica": ("Presión sistólica", 70, 260, "mmHg"),
    "antecedentes_familiares": ("Antecedentes familiares", 0, 1, ""),
    "actividad_dias": ("Actividad física", 0, 7, "días/semana"),
    "fuma": ("Tabaquismo", 0, 1, ""),
    "bebidas_azucaradas": ("Bebidas azucaradas", 0, 10, "por día"),
}
BINARIOS = {"sexo", "antecedentes_familiares", "fuma"}

UMBRAL_MODERADO = 0.25
UMBRAL_ALTO = 0.50

RECOMENDACIONES = {
    "alto": [
        "Programar consulta médica prioritaria.",
        "Solicitar HbA1c y glucosa en ayunas de confirmación.",
        "Referir a orientación nutricional y plan de actividad física.",
        "Dar seguimiento en un plazo de 3 meses.",
    ],
    "moderado": [
        "Repetir el control de glucosa en 6 meses.",
        "Dar consejería sobre alimentación y actividad física.",
        "Revisar peso y presión arterial en la próxima visita.",
    ],
    "bajo": [
        "Reforzar hábitos saludables.",
        "Repetir el tamizaje según criterio médico (cada 1 a 3 años).",
    ],
}


# ---------------------------------------------------------------- datos
def generar_datos_sinteticos(n=6000, seed=42):
    """Datos de DEMOSTRACIÓN. No representan a pacientes reales."""
    rng = np.random.default_rng(seed)
    edad = rng.integers(18, 86, n)
    sexo = rng.integers(0, 2, n)
    imc = np.clip(rng.normal(27 + (edad - 45) * 0.03, 5.5), 17, 55)
    cintura = np.clip(70 + (imc - 22) * 2.1 + sexo * 8 + rng.normal(0, 6, n), 55, 160)
    glucosa = np.clip(rng.normal(88 + (imc - 25) * 0.9 + (edad - 40) * 0.2, 12), 60, 220)
    pas = np.clip(rng.normal(110 + (edad - 40) * 0.4 + (imc - 25) * 0.6, 13), 85, 210)
    fam = rng.binomial(1, 0.3, n)
    act = rng.integers(0, 8, n)
    fuma = rng.binomial(1, 0.18, n)
    beb = np.clip(rng.poisson(1.2, n), 0, 8)

    z = (0.035 * (edad - 40) + 0.11 * (imc - 25) + 0.02 * (cintura - 90)
         + 0.07 * (glucosa - 90) + 0.012 * (pas - 120) + 0.8 * fam
         - 0.12 * act + 0.4 * fuma + 0.15 * beb + 0.2 * sexo)
    # Ajusta el intercepto para una prevalencia cercana al 18 %.
    b = brentq(lambda b: (1 / (1 + np.exp(-(z + b)))).mean() - 0.18, -20, 5)
    p = 1 / (1 + np.exp(-(z + b)))
    y = rng.binomial(1, p)

    return pd.DataFrame({
        "edad": edad, "sexo": sexo, "imc": imc.round(1), "cintura_cm": cintura.round(0),
        "glucosa_ayunas": glucosa.round(0), "presion_sistolica": pas.round(0),
        "antecedentes_familiares": fam, "actividad_dias": act, "fuma": fuma,
        "bebidas_azucaradas": beb, "diabetes": y,
    })


# ------------------------------------------------------------ entrenamiento
def entrenar():
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
        origen = "historial_clinico.csv (datos reales)"
    else:
        df = generar_datos_sinteticos()
        origen = "datos sintéticos de demostración"

    X, y = df[list(CAMPOS)], df["diabetes"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ]).fit(X_tr, y_tr)

    prob = modelo.predict_proba(X_te)[:, 1]
    pred = (prob >= UMBRAL_MODERADO).astype(int)
    meta = {
        "origen": origen,
        "registros": int(len(df)),
        "auc": round(float(roc_auc_score(y_te, prob)), 3),
        "sensibilidad": round(float(recall_score(y_te, pred)), 3),
        "especificidad": round(float(recall_score(y_te, pred, pos_label=0)), 3),
        "demostracion": not DATA_CSV.exists(),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, MODEL_PATH)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return modelo, meta


_cache = {}


def cargar():
    if "modelo" not in _cache:
        if MODEL_PATH.exists() and META_PATH.exists():
            _cache["modelo"] = joblib.load(MODEL_PATH)
            _cache["meta"] = json.loads(META_PATH.read_text(encoding="utf-8"))
        else:
            _cache["modelo"], _cache["meta"] = entrenar()
    return _cache["modelo"], _cache["meta"]


# --------------------------------------------------------------- predicción
def preparar(datos):
    """Valida la entrada y devuelve un dict con las variables del modelo."""
    datos = dict(datos)
    if not datos.get("imc"):
        try:
            peso, talla = float(datos["peso_kg"]), float(datos["talla_cm"]) / 100
        except (KeyError, TypeError, ValueError):
            raise ValueError("Ingrese peso (kg) y talla (cm) válidos.")
        if not (20 <= peso <= 400) or not (1.0 <= talla <= 2.5):
            raise ValueError("El peso o la talla están fuera de rango.")
        datos["imc"] = round(peso / talla ** 2, 1)

    limpio = {}
    for campo, (etiqueta, minimo, maximo, unidad) in CAMPOS.items():
        try:
            valor = float(datos[campo])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Falta un valor válido en «{etiqueta}».")
        if not (minimo <= valor <= maximo):
            raise ValueError(f"«{etiqueta}» debe estar entre {minimo} y {maximo} {unidad}.".strip())
        limpio[campo] = valor
    return limpio


def _texto_valor(campo, v):
    if campo == "sexo":
        return "Masculino" if v == 1 else "Femenino"
    if campo in BINARIOS:
        return "Sí" if v == 1 else "No"
    return f"{v:g} {CAMPOS[campo][3]}"


def predecir(datos):
    modelo, meta = cargar()
    x = preparar(datos)
    fila = pd.DataFrame([x])[list(CAMPOS)]
    p = float(modelo.predict_proba(fila)[0, 1])

    nivel = "alto" if p >= UMBRAL_ALTO else "moderado" if p >= UMBRAL_MODERADO else "bajo"

    # Contribución de cada variable = coeficiente × valor estandarizado.
    z = modelo.named_steps["scaler"].transform(fila)[0]
    coef = modelo.named_steps["clf"].coef_[0]
    contrib = coef * z
    factores = [
        {
            "campo": c,
            "etiqueta": CAMPOS[c][0],
            "valor": _texto_valor(c, x[c]),
            "efecto": round(float(v), 3),
            "sentido": "aumenta" if v > 0 else "reduce",
        }
        for c, v in zip(CAMPOS, contrib) if abs(v) >= 0.05
    ]
    factores.sort(key=lambda f: abs(f["efecto"]), reverse=True)

    avisos = []
    if x["glucosa_ayunas"] >= 126:
        avisos.append("La glucosa en ayunas está en rango diagnóstico (≥ 126 mg/dL). "
                      "Confirmar con una prueba de laboratorio.")
    elif x["glucosa_ayunas"] >= 100:
        avisos.append("La glucosa en ayunas está en rango de prediabetes (100 a 125 mg/dL).")

    return {
        "probabilidad": round(p, 4),
        "nivel": nivel,
        "imc": x["imc"],
        "factores": factores[:6],
        "recomendaciones": RECOMENDACIONES[nivel],
        "avisos": avisos,
        "datos": x,
    }


if __name__ == "__main__":
    _, meta = entrenar()
    print("Modelo entrenado:", json.dumps(meta, ensure_ascii=False, indent=2))
