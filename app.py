"""Backend Flask: API REST + registro de evaluaciones en SQLite."""
import csv
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

import model as ml

BASE = Path(__file__).parent
DB_PATH = BASE / "pacientes.db"
app = Flask(__name__)


def consulta(sql, params=(), escribir=False):
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        cur = con.execute(sql, params)
        if escribir:
            con.commit()
            return cur.lastrowid
        return cur.fetchall()


def iniciar_db():
    consulta("""CREATE TABLE IF NOT EXISTS evaluaciones (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        codigo TEXT,
        fecha TEXT NOT NULL,
        datos TEXT NOT NULL,
        probabilidad REAL NOT NULL,
        nivel TEXT NOT NULL)""", escribir=True)


def fila_a_dict(r):
    d = json.loads(r["datos"])
    return {"id": r["id"], "codigo": r["codigo"] or "Sin código", "fecha": r["fecha"],
            "edad": d["edad"], "imc": d["imc"], "glucosa": d["glucosa_ayunas"],
            "probabilidad": r["probabilidad"], "nivel": r["nivel"]}


@app.errorhandler(ValueError)
def error_validacion(e):
    return jsonify({"error": str(e)}), 400


@app.get("/")
def inicio():
    return render_template("index.html")


@app.post("/api/predecir")
def predecir():
    return jsonify(ml.predecir(request.get_json(force=True)))


@app.post("/api/pacientes")
def guardar():
    entrada = request.get_json(force=True)
    r = ml.predecir(entrada)
    codigo = (entrada.get("codigo") or "").strip()[:40]
    nuevo_id = consulta(
        "INSERT INTO evaluaciones (codigo, fecha, datos, probabilidad, nivel) VALUES (?,?,?,?,?)",
        (codigo, datetime.now().isoformat(timespec="seconds"),
         json.dumps(r["datos"]), r["probabilidad"], r["nivel"]), escribir=True)
    return jsonify({"id": nuevo_id}), 201


@app.get("/api/pacientes")
def listar():
    filas = consulta("SELECT * FROM evaluaciones ORDER BY id DESC")
    return jsonify([fila_a_dict(r) for r in filas])


@app.delete("/api/pacientes/<int:eval_id>")
def borrar(eval_id):
    consulta("DELETE FROM evaluaciones WHERE id = ?", (eval_id,), escribir=True)
    return "", 204


@app.get("/api/resumen")
def resumen():
    filas = consulta("SELECT nivel, COUNT(*) AS n FROM evaluaciones GROUP BY nivel")
    conteo = {"bajo": 0, "moderado": 0, "alto": 0}
    conteo.update({r["nivel"]: r["n"] for r in filas})
    conteo["total"] = sum(conteo.values())
    return jsonify(conteo)


@app.get("/api/modelo")
def info_modelo():
    return jsonify(ml.cargar()[1])


@app.get("/api/exportar")
def exportar():
    filas = [fila_a_dict(r) for r in consulta("SELECT * FROM evaluaciones ORDER BY id")]
    buf = io.StringIO()
    campos = ["id", "codigo", "fecha", "edad", "imc", "glucosa", "probabilidad", "nivel"]
    w = csv.DictWriter(buf, fieldnames=campos)
    w.writeheader()
    w.writerows(filas)
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=evaluaciones.csv"})


iniciar_db()

if __name__ == "__main__":
    ml.cargar()  # entrena en el primer arranque si no existe el modelo
    app.run(debug=True, port=5000)
