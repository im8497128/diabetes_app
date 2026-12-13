# Tamizaje de diabetes tipo 2 – Clínica Cruz Jiminián

Aplicación web (Flask + scikit-learn + SQLite) que estima el riesgo de diabetes tipo 2
en pacientes adultos a partir de mediciones clínicas y hábitos de vida.

## Ejecutar
```bash
pip install -r requirements.txt
python app.py          # abre http://127.0.0.1:5000
```
El modelo se entrena automáticamente la primera vez. Para reentrenarlo: `python model.py`.

## Estructura
- `model.py`: variables, entrenamiento, predicción y explicación de factores.
- `app.py`: API REST y registro de evaluaciones (`pacientes.db`).
- `templates/` y `static/`: interfaz (HTML, CSS, JavaScript).
- `data/`: aquí va `historial_clinico.csv` (datos reales).

## Importante: datos de entrenamiento
Sin `data/historial_clinico.csv`, el modelo usa **datos sintéticos de demostración**.
Sirven para probar la app, pero **no son válidos para decisiones clínicas**.
Para usar datos reales, cree el CSV (anonimizado, con autorización de la clínica) con estas columnas
y ejecute `python model.py`:

`edad, sexo (0=F, 1=M), imc, cintura_cm, glucosa_ayunas, presion_sistolica,
antecedentes_familiares (0/1), actividad_dias (0-7), fuma (0/1), bebidas_azucaradas, diabetes (0/1)`

## Niveles de riesgo
Bajo: menos de 25 %. Moderado: 25 % a 49 %. Alto: 50 % o más (ajustables en `model.py`).

## Privacidad
Use códigos internos de paciente; no guarde nombres ni cédulas. Es una herramienta de apoyo
al tamizaje y no sustituye el diagnóstico médico.

## API
`POST /api/predecir`, `POST /api/pacientes`, `GET /api/pacientes`, `DELETE /api/pacientes/<id>`,
`GET /api/resumen`, `GET /api/modelo`, `GET /api/exportar` (CSV).
