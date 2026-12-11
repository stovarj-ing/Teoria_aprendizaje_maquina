"""Exporta la matriz 24x27 y su flujo a un libro de Excel visual.

Caso: t0 = 26-11 23:00 -> objetivo 27-11 (viernes, laboral).

Hojas:
  1. Matriz 24x27  matriz coloreada por bloque, con escala de color por columna
  2. Flujo         c, g, y_hat, banda, real y grafico nativo de lineas
  3. Features      diccionario de las 27 features y su grupo
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import forecast as F  # noqa: E402

TZ = "America/Bogota"
NAVY = "1F3A5F"
ORIGEN = pd.Timestamp("2026-11-26 23:00", tz=TZ)

h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_simulada.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
p = h["P"].sort_index()
hist = p.loc[:ORIGEN].dropna()
bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")


class Spy:
    def __init__(self, m):
        self.m = m
        self.X = None

    def predict(self, X):
        self.X = X.copy()
        return self.m.predict(X)


spy = Spy(bundle["gbm_res"])
b = dict(bundle)
b["gbm_res"] = spy
fc = F.forecast_day(hist, b)
X = spy.X
real = p.reindex(fc["target"])

GRUPOS = [
    ("Horizonte", ["horizon"], "1F3A5F", "EFF2F6"),
    ("Nivel en t0 (constante)", ["P_origin", "lag1", "roll3", "roll6", "roll24", "std24"],
     "2563EB", "EFF6FF"),
    ("Memoria diaria (constante)", ["lag24", "lag168"], "0EA5E9", "E8F6FD"),
    ("Persistencia del objetivo", ["prev_day", "prev_week"], "F59E0B", "FFF7E6"),
    ("Calendario del objetivo", ["target_hour", "target_dow", "target_weekend"],
     "2E8B57", "EAF6EF"),
    ("Calendario del origen (constante)", ["origin_hour", "origin_dow"], "64748B", "F1F5F9"),
    ("Ciclicas del objetivo", ["hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
                               "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"],
     "7C3AED", "F4F0FE"),
    ("Ocupacion programada", ["ocupacion_total_s1", "salas_s1_programadas", "oficinas_activas"],
     "DC2626", "FDEDED"),
]
CONSTANTES = {"P_origin", "lag1", "roll3", "roll6", "roll24", "std24", "lag24", "lag168",
              "origin_hour", "origin_dow"}
FORMATOS = {
    "horizon": "0", "target_hour": "0", "target_dow": "0", "target_weekend": "0",
    "origin_hour": "0", "origin_dow": "0", "salas_s1_programadas": "0",
    "ocupacion_total_s1": "0.0", "oficinas_activas": "0.0",
}

DESCRIPCIONES = {
    "horizon": "Horas adelante desde t0 (1..24).",
    "P_origin": "Potencia medida en t0.",
    "lag1": "Potencia de la hora anterior a t0.",
    "lag24": "Potencia de la misma hora, un dia antes de t0.",
    "lag168": "Potencia de la misma hora, una semana antes de t0.",
    "roll3": "Media movil de las ultimas 3 h.",
    "roll6": "Media movil de las ultimas 6 h.",
    "roll24": "Media movil de las ultimas 24 h.",
    "std24": "Desvio estandar de las ultimas 24 h.",
    "prev_day": "Potencia de la hora objetivo, un dia antes (t0+k-24).",
    "prev_week": "Potencia de la hora objetivo, una semana antes (t0+k-168).",
    "target_hour": "Hora del dia del objetivo (0..23).",
    "target_dow": "Dia de la semana del objetivo (0=lunes).",
    "target_weekend": "1 si el objetivo es sabado, domingo o feriado.",
    "origin_hour": "Hora del dia del origen.",
    "origin_dow": "Dia de la semana del origen.",
    "hour_sin1": "Armonico 1 de la hora del objetivo (sin).",
    "hour_cos1": "Armonico 1 de la hora del objetivo (cos).",
    "hour_sin2": "Armonico 2 de la hora del objetivo (sin).",
    "hour_cos2": "Armonico 2 de la hora del objetivo (cos).",
    "hour_sin3": "Armonico 3 de la hora del objetivo (sin).",
    "hour_cos3": "Armonico 3 de la hora del objetivo (cos).",
    "dow_sin": "Ciclica del dia de la semana del objetivo (sin).",
    "dow_cos": "Ciclica del dia de la semana del objetivo (cos).",
    "ocupacion_total_s1": "Personas programadas en el bloque S1.",
    "salas_s1_programadas": "Salas S1 con reserva.",
    "oficinas_activas": "Oficinas con actividad programada.",
}

wb = Workbook()

# =====================================================================
# HOJA 1: MATRIZ
# =====================================================================
ws = wb.active
ws.title = "Matriz 24x27"
ws.sheet_view.showGridLines = False

feats = X.columns.tolist()
n_f = len(feats)
COL0 = 2  # B
LAST = COL0 + n_f - 1  # AB

ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=LAST)
c = ws.cell(row=1, column=1, value="MATRIZ DE PREDICCION  X: 24 filas (horas) x 27 columnas (features)")
c.font = Font(name="Calibri", size=15, bold=True, color=NAVY)
c.alignment = Alignment(vertical="center")
ws.row_dimensions[1].height = 26

ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=LAST)
c = ws.cell(row=2, column=1,
            value="Origen: jueves 26-11-2026 23:00   |   Objetivo: viernes 27-11-2026   |   "
                  "Las filas no se realimentan entre si: las 24 se evaluan juntas.")
c.font = Font(name="Calibri", size=10, italic=True, color="475569")
ws.row_dimensions[2].height = 18

thin = Side(style="thin", color="C3CFDD")
medio = Side(style="medium", color="64748B")
borde = Border(left=thin, right=thin, top=thin, bottom=thin)

# fila de grupos
col = COL0
for nombre, cols, color, tinte in GRUPOS:
    ini, fin = col, col + len(cols) - 1
    if fin > ini:
        ws.merge_cells(start_row=3, start_column=ini, end_row=3, end_column=fin)
    cell = ws.cell(row=3, column=ini, value=nombre)
    cell.fill = PatternFill("solid", fgColor=color)
    cell.font = Font(name="Calibri", size=7.5 if len(cols) == 1 else 9, bold=True,
                     color="FFFFFF")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for j in range(ini, fin + 1):
        ws.cell(row=3, column=j).fill = PatternFill("solid", fgColor=color)
    col = fin + 1
ws.row_dimensions[3].height = 32

# encabezado de features
cell = ws.cell(row=4, column=1, value="hora objetivo")
cell.font = Font(name="Calibri", size=9, bold=True, color="FFFFFF")
cell.fill = PatternFill("solid", fgColor=NAVY)
cell.alignment = Alignment(horizontal="center", vertical="bottom", wrap_text=True)
cell.border = borde

for i, f in enumerate(feats):
    cell = ws.cell(row=4, column=COL0 + i, value=f)
    cell.font = Font(name="Calibri", size=8.5, bold=True, color="0F172A")
    cell.alignment = Alignment(horizontal="center", vertical="bottom",
                               textRotation=90, wrap_text=False)
    cell.border = borde
ws.row_dimensions[4].height = 148

# datos
for r, (_, fila) in enumerate(X.iterrows(), start=5):
    etiqueta = fc["target"].iloc[r - 5]
    cell = ws.cell(row=r, column=1, value=f"{etiqueta:%d-%m}  {etiqueta:%H:%M}")
    cell.font = Font(name="Calibri", size=9, bold=True, color=NAVY)
    cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    cell.border = borde
    for i, f in enumerate(feats):
        cell = ws.cell(row=r, column=COL0 + i, value=float(fila[f]))
        cell.number_format = FORMATOS.get(f, "0.000")
        cell.font = Font(name="Calibri", size=9, color="0F172A")
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = borde
    ws.row_dimensions[r].height = 16

# tintes por grupo + escala de color en las columnas que varian
col = COL0
for nombre, cols, color, tinte in GRUPOS:
    ini, fin = col, col + len(cols) - 1
    for j in range(ini, fin + 1):
        f = feats[j - COL0]
        for r in range(5, 5 + len(X)):
            ws.cell(row=r, column=j).fill = PatternFill("solid", fgColor=tinte)
        ws.cell(row=4, column=j).fill = PatternFill("solid", fgColor=color)
        ws.cell(row=4, column=j).font = Font(name="Calibri", size=8.5, bold=True, color="FFFFFF")
        # borde izquierdo de grupo
        for r in range(3, 5 + len(X)):
            celda = ws.cell(row=r, column=j)
            celda.border = Border(left=medio if j == ini else thin, right=thin,
                                  top=thin, bottom=thin)
        if f == "horizon":
            rango = f"{get_column_letter(j)}5:{get_column_letter(j)}{4 + len(X)}"
            ws.conditional_formatting.add(
                rango,
                ColorScaleRule(start_type="min", start_color="FFFFFF",
                               end_type="max", end_color="1F3A5F"))
        elif f not in CONSTANTES:
            rango = f"{get_column_letter(j)}5:{get_column_letter(j)}{4 + len(X)}"
            ws.conditional_formatting.add(
                rango,
                ColorScaleRule(start_type="min", start_color="1D4ED8",
                               mid_type="percentile", mid_value=50, mid_color="FFFFFF",
                               end_type="max", end_color="DC2626"))
        else:
            ws.cell(row=4, column=j)
    col = fin + 1

ws.column_dimensions["A"].width = 17
for j in range(COL0, LAST + 1):
    ws.column_dimensions[get_column_letter(j)].width = 7.2

ws.freeze_panes = "B5"

nota = 5 + len(X) + 1
ws.merge_cells(start_row=nota, start_column=1, end_row=nota, end_column=LAST)
c = ws.cell(row=nota, column=1,
            value="Constante en las 24 filas = identifica el origen, no la hora objetivo.   "
                  "Las columnas con degradado azul-rojo varian hora a hora; "
                  "las de color plano son fijas en esta matriz.")
c.font = Font(name="Calibri", size=9, color="475569")
c.alignment = Alignment(vertical="center")
ws.row_dimensions[nota].height = 20
# =====================================================================
# HOJA 2: FLUJO
# =====================================================================
ws2 = wb.create_sheet("Flujo")
ws2.sheet_view.showGridLines = False

ws2.merge_cells(start_row=1, start_column=1, end_row=1, end_column=11)
c = ws2.cell(row=1, column=1, value="DEL PRONOSTICO AL RESUMEN:  y_hat = c(h, w) + g(x)")
c.font = Font(name="Calibri", size=15, bold=True, color=NAVY)
ws2.row_dimensions[1].height = 26

ws2.merge_cells(start_row=2, start_column=1, end_row=2, end_column=11)
c = ws2.cell(row=2, column=1,
             value="c: tabla de 48 celdas (hora x tipo de dia).   g: GBM sobre el residuo.   "
                   "Banda al 80 % con z = 1.2816.")
c.font = Font(name="Calibri", size=10, italic=True, color="475569")

cabeceras = ["hora", "k", "tipo", "c(h, w)", "g(x)", "y_hat", "sigma", "lower", "upper",
             "real", "error"]
for i, txt in enumerate(cabeceras, start=1):
    cell = ws2.cell(row=4, column=i, value=txt)
    cell.font = Font(name="Calibri", size=9.5, bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = borde
ws2.row_dimensions[4].height = 24

for r in range(len(fc)):
    fila = fc.iloc[r]
    valores = [
        f"{fila['target']:%H:%M}",
        int(fila["target"].hour) + 1,
        "finde/feriado" if int(fila["target"].weekday()) >= 5 else "laboral",
        float(fila["P_clim"]),
        float(fila["resid_hat"]),
        float(fila["P_hat"]),
        float(fila["sigma"]),
        float(fila["lower"]),
        float(fila["upper"]),
        float(real.iloc[r]) if not pd.isna(real.iloc[r]) else None,
        float(fila["P_hat"]) - float(real.iloc[r]) if not pd.isna(real.iloc[r]) else None,
    ]
    for i, v in enumerate(valores, start=1):
        cell = ws2.cell(row=5 + r, column=i, value=v)
        cell.border = borde
        cell.font = Font(name="Calibri", size=9)
        cell.alignment = Alignment(horizontal="center")
        if i >= 4:
            cell.number_format = "0.000"
    ws2.cell(row=5 + r, column=6).font = Font(name="Calibri", size=9, bold=True, color="0F172A")
    ws2.cell(row=5 + r, column=6).fill = PatternFill("solid", fgColor="EAF6EF")

resumen = F.summary_forecast(fc)
base = 5 + len(fc) + 1
ws2.merge_cells(start_row=base, start_column=1, end_row=base, end_column=11)
c = ws2.cell(row=base, column=1, value="RESUMEN DEL DIA")
c.font = Font(name="Calibri", size=11, bold=True, color=NAVY)

filas_res = [
    ("Energia (kWh)", round(resumen["energia_kwh"], 2)),
    ("Pico (kW)", round(resumen["pico_kw"], 2)),
    ("Hora del pico", f"{pd.Timestamp(resumen['hora_pico']):%H:%M}"),
    ("Real (kWh)", round(float(real.sum()), 2)),
    ("Error (kWh)", round(resumen["energia_kwh"] - float(real.sum()), 2)),
    ("Error (%)", round((resumen["energia_kwh"] - float(real.sum())) / float(real.sum()) * 100, 2)),
]
for i, (etiqueta, valor) in enumerate(filas_res):
    a = ws2.cell(row=base + 1 + i, column=1, value=etiqueta)
    a.font = Font(name="Calibri", size=10, bold=True, color="334155")
    a.fill = PatternFill("solid", fgColor="F1F5F9")
    a.border = borde
    b_ = ws2.cell(row=base + 1 + i, column=3, value=valor)
    b_.font = Font(name="Calibri", size=10, bold=True)
    b_.alignment = Alignment(horizontal="center")
    b_.border = borde

for j, w in zip(range(1, 12), [9, 5, 14, 10, 9, 10, 8, 9, 9, 9, 9]):
    ws2.column_dimensions[get_column_letter(j)].width = w
ws2.freeze_panes = "A5"

ch = LineChart()
ch.height = 10.5
ch.width = 23
ch.style = 2
datos = Reference(ws2, min_col=6, max_col=6, min_row=4, max_row=4 + len(fc))
datos_c = Reference(ws2, min_col=4, max_col=4, min_row=4, max_row=4 + len(fc))
datos_r = Reference(ws2, min_col=10, max_col=10, min_row=4, max_row=4 + len(fc))
cats = Reference(ws2, min_col=1, min_row=5, max_row=4 + len(fc))
ch.add_data(datos, titles_from_data=True)
ch.add_data(datos_c, titles_from_data=True)
ch.add_data(datos_r, titles_from_data=True)
ch.set_categories(cats)

ch.x_axis.delete = False
ch.y_axis.delete = False
ch.x_axis.tickLblSkip = 2
ch.x_axis.tickMarkSkip = 2
ch.y_axis.scaling.min = 10.4
ch.y_axis.scaling.max = 13.6
ch.y_axis.majorUnit = 0.5
ch.y_axis.number_format = "0.0"

colores = ["2563EB", "94A3B8", "2E8B57"]
estilos = [None, "dash", None]
grosores = [28000, 20000, 22000]
for i, s in enumerate(ch.series):
    s.graphicalProperties.line.solidFill = colores[i]
    s.graphicalProperties.line.width = grosores[i]
    if estilos[i]:
        s.graphicalProperties.line.dashStyle = estilos[i]
    s.smooth = False
ch.legend.position = "t"
titulo = ws2.cell(row=3, column=13,
                  value="27-11: pronostico (azul) vs climatologia (gris) vs real (verde), kW")
titulo.font = Font(name="Calibri", size=10.5, bold=True, color=NAVY)
ws2.add_chart(ch, "M4")

# =====================================================================
# HOJA 3: FEATURES
# =====================================================================
ws3 = wb.create_sheet("Features")
ws3.sheet_view.showGridLines = False
ws3.merge_cells(start_row=1, start_column=1, end_row=1, end_column=5)
c = ws3.cell(row=1, column=1, value="LAS 27 FEATURES")
c.font = Font(name="Calibri", size=15, bold=True, color=NAVY)
ws3.row_dimensions[1].height = 26

for i, txt in enumerate(["#", "feature", "grupo", "en el ejemplo", "que representa"], start=1):
    cell = ws3.cell(row=3, column=i, value=txt)
    cell.font = Font(name="Calibri", size=9.5, bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    cell.border = borde

r = 4
for nombre, cols, color, tinte in GRUPOS:
    for f in cols:
        ws3.cell(row=r, column=1, value=r - 3).alignment = Alignment(horizontal="center")
        ws3.cell(row=r, column=2, value=f).font = Font(name="Calibri", size=9.5, bold=True)
        g = ws3.cell(row=r, column=3, value=nombre)
        g.font = Font(name="Calibri", size=9, color=color, bold=True)
        est = "constante" if f in CONSTANTES else "varia con k"
        ws3.cell(row=r, column=4, value=est).font = Font(name="Calibri", size=9, italic=True)
        ws3.cell(row=r, column=5, value=DESCRIPCIONES[f]).font = Font(name="Calibri", size=9)
        for j in range(1, 6):
            celda = ws3.cell(row=r, column=j)
            celda.border = borde
            celda.fill = PatternFill("solid", fgColor=tinte)
        r += 1

for j, w in zip(range(1, 6), [5, 26, 30, 15, 62]):
    ws3.column_dimensions[get_column_letter(j)].width = w
ws3.freeze_panes = "A4"

# preparar impresion de todas las hojas
for hoja in (ws, ws2, ws3):
    hoja.page_setup.orientation = "landscape"
    hoja.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    hoja.page_setup.fitToWidth = 1
    hoja.page_setup.fitToHeight = 1
    hoja.page_margins.left = 0.3
    hoja.page_margins.right = 0.3
    hoja.page_margins.top = 0.4
    hoja.page_margins.bottom = 0.4

salida = ROOT / "reports" / "tables" / "12_matriz_24x27.xlsx"
wb.save(salida)
print("Guardado:", salida)
print("Hojas:", wb.sheetnames)
print("Matriz:", X.shape, "| celdas datos:", len(X) * n_f)
