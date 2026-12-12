"""Construye la presentacion PPTX del proyecto de pronóstico 24 h.

Lee las figuras y tablas ya generadas por el pipeline y arma un deck 16:9
de 20 diapositivas con notas del orador.
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
OUT = ROOT / "reports" / "slides" / "presentacion_potencia_24h.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x2E, 0x8B, 0x57)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
GRAY = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.72)

prs = Presentation()
prs.slide_width = W
prs.slide_height = H
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def box(s, x, y, w, h):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def text(tf, txt, size=16, color=INK, bold=False, italic=False, space=6,
         align=PP_ALIGN.LEFT, first=False, font="Calibri"):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space)
    r = p.add_run()
    r.text = txt
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = font
    return p


def rich(tf, parts, size=16, space=6, first=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space)
    for txt, opts in parts:
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", False)
        r.font.color.rgb = opts.get("color", INK)
        r.font.name = "Calibri"
    return p


def header(s, kicker, title, sub=None):
    tf = box(s, M, Inches(0.42), W - 2 * M, Inches(0.35))
    text(tf, kicker.upper(), size=11, color=BLUE, bold=True, first=True, space=0)
    tf = box(s, M, Inches(0.72), W - 2 * M, Inches(0.62))
    text(tf, title, size=27, color=NAVY, bold=True, first=True, space=0)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(1.40), Inches(1.15), Pt(3))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    if sub:
        tf = box(s, M, Inches(1.55), W - 2 * M, Inches(0.4))
        text(tf, sub, size=13.5, color=MUTED, italic=True, first=True, space=0)


def footer(s, n):
    tf = box(s, M, H - Inches(0.42), Inches(8), Inches(0.28))
    text(tf, "Pronóstico de potencia activa 24 h  ·  TAM  ·  Universidad Nacional, sede Manizales",
         size=8.5, color=RGBColor(0x94, 0xA3, 0xB8), first=True, space=0)
    tf = box(s, W - M - Inches(0.8), H - Inches(0.42), Inches(0.8), Inches(0.28))
    text(tf, str(n), size=9, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.RIGHT,
         first=True, space=0)


def bullets(s, items, x, y, w, h, size=15.5, gap=9):
    tf = box(s, x, y, w, h)
    for i, it in enumerate(items):
        if isinstance(it, tuple):
            lead, rest = it
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            r = p.add_run()
            r.text = "•  "
            r.font.size = Pt(size)
            r.font.color.rgb = BLUE
            r.font.bold = True
            r.font.name = "Calibri"
            r2 = p.add_run()
            r2.text = lead
            r2.font.size = Pt(size)
            r2.font.bold = True
            r2.font.color.rgb = INK
            r2.font.name = "Calibri"
            r3 = p.add_run()
            r3.text = rest
            r3.font.size = Pt(size)
            r3.font.color.rgb = MUTED
            r3.font.name = "Calibri"
        else:
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            r = p.add_run()
            r.text = "•  "
            r.font.size = Pt(size)
            r.font.color.rgb = BLUE
            r.font.bold = True
            r.font.name = "Calibri"
            r2 = p.add_run()
            r2.text = it
            r2.font.size = Pt(size)
            r2.font.color.rgb = INK
            r2.font.name = "Calibri"


def picture(s, name, x, y, max_w, max_h, border=False):
    path = FIG / name
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    w, h = max_w, int(max_w / ar)
    if h > max_h:
        h, w = max_h, int(max_h * ar)
    left = x + int((max_w - w) / 2)
    top = y + int((max_h - h) / 2)
    pic = s.shapes.add_picture(str(path), left, top, width=int(w), height=int(h))
    if border:
        pic.line.color.rgb = RGBColor(0xD8, 0xDE, 0xE9)
        pic.line.width = Pt(0.75)
    return pic


def caption(s, txt, x, y, w):
    tf = box(s, x, y, w, Inches(0.3))
    text(tf, txt, size=10, color=RGBColor(0x94, 0xA3, 0xB8), italic=True, first=True, space=0)


def kpis(s, items, y, h=Inches(1.25), gap=Inches(0.18)):
    n = len(items)
    total = W - 2 * M - gap * (n - 1)
    w = int(total / n)
    for i, (value, label, color) in enumerate(items):
        x = M + i * (w + gap)
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
        card.adjustments[0] = 0.10
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT
        card.line.fill.background()
        stripe = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, Pt(4), h)
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = color
        stripe.line.fill.background()
        tf = box(s, x + Inches(0.18), y + Inches(0.16), w - Inches(0.3), Inches(0.55))
        text(tf, value, size=25, color=color, bold=True, first=True, space=0)
        tf = box(s, x + Inches(0.18), y + Inches(0.72), w - Inches(0.3), Inches(0.45))
        text(tf, label, size=10.5, color=MUTED, first=True, space=0)


def table(s, data, x, y, w, col_ratios=None, size=12, header_size=11.5,
          row_h=Inches(0.34), align=None, highlight=None):
    rows, cols = len(data), len(data[0])
    shape = s.shapes.add_table(rows, cols, x, y, w, row_h * rows)
    tbl = shape.table
    tbl.first_row = True
    tbl.horz_banding = False
    if col_ratios:
        total = sum(col_ratios)
        for i, r in enumerate(col_ratios):
            tbl.columns[i].width = Emu(int(w * r / total))
    for r in range(rows):
        tbl.rows[r].height = row_h
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight and r == highlight:
                cell.fill.fore_color.rgb = RGBColor(0xEA, 0xF6, 0xEF)
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (align[c] if align else
                           (PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER))
            run = p.add_run()
            run.text = str(data[r][c])
            run.font.size = Pt(header_size if r == 0 else size)
            run.font.bold = r == 0 or (highlight is not None and r == highlight)
            run.font.color.rgb = WHITE if r == 0 else INK
            run.font.name = "Calibri"
    return tbl


def band(s, txt, y=Inches(6.28), h=Inches(0.62), size=12):
    rect = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, M, y, W - 2 * M, h)
    rect.adjustments[0] = 0.18
    rect.fill.solid()
    rect.fill.fore_color.rgb = LIGHT
    rect.line.fill.background()
    tf = box(s, M + Inches(0.22), y + Inches(0.10), W - 2 * M - Inches(0.44), h - Inches(0.14))
    text(tf, txt, size=size, color=MUTED, italic=True, first=True, space=0)

def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


# =====================================================================
# 1. Portada
# =====================================================================
s = slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(2.02), Inches(1.5), Pt(4))
accent.fill.solid()
accent.fill.fore_color.rgb = AMBER
accent.line.fill.background()

tf = box(s, M, Inches(1.18), Inches(10.5), Inches(0.4))
text(tf, "TEORÍA DEL APRENDIZAJE DE MÁQUINA", size=12, color=RGBColor(0x93, 0xC5, 0xFD),
     bold=True, first=True, space=0)

tf = box(s, M, Inches(2.38), Inches(11.4), Inches(1.9))
text(tf, "Pronóstico de potencia activa", size=46, color=WHITE, bold=True, first=True, space=2)
text(tf, "a 24 horas", size=46, color=RGBColor(0x93, 0xC5, 0xFD), bold=True, space=0)

tf = box(s, M, Inches(4.55), Inches(9.6), Inches(0.9))
text(tf, "Edificio 200 · Universidad Nacional de Colombia, sede Manizales", size=17,
     color=RGBColor(0xCB, 0xD5, 0xE1), first=True, space=4)
text(tf, "Un modelo híbrido de climatología y boosting, y el producto que lo usa todos los días",
     size=13.5, color=RGBColor(0x94, 0xA3, 0xB8), italic=True, space=0)

tf = box(s, M, H - Inches(1.15), Inches(9), Inches(0.6))
text(tf, "Sebastian Tovar", size=13, color=WHITE, bold=True, first=True, space=2)
text(tf, "Manizales · 2026", size=11, color=RGBColor(0x94, 0xA3, 0xB8), space=0)
notes(s, "Saludo y una frase de apertura: 'Esto responde una pregunta concreta: cuanta potencia va a "
         "consumir el edificio en cada una de las proximas 24 horas'. Aclarar que todo lo que se "
         "muestra esta en el repositorio y es reproducible.")

# =====================================================================
# 2. Recorrido
# =====================================================================
s = slide()
header(s, "Recorrido", "Qué vamos a ver", "Seis bloques, de los datos al producto.")
items = [
    ("1. Problema y datos. ", "Qué se quiere estimar y con qué serie se cuenta."),
    ("2. Variables exógenas. ", "Por que la ocupación manda y el clima no."),
    ("3. El modelo. ", "Climatología de 48 celdas más un GBM sobre el residuo."),
    ("4. Validación. ", "Cinco folds temporales, sin fuga, por día de origen."),
    ("5. Resultados. ", "MAE, tolerancias, backtest diario y feriados."),
    ("6. Producto y límites. ", "Dashboard, bot de Telegram, RAG y lo que falta."),
]
bullets(s, items, M, Inches(1.95), Inches(7.4), Inches(4.4), size=15, gap=14)
picture(s, "05_flujo_proyecto.png", Inches(8.30), Inches(1.80), Inches(4.5), Inches(4.75))
footer(s, 2)
notes(s, "No leer la lista: decir que el hilo es 'de donde salen los datos, que aprendio el modelo, "
         "como se comprobo y que se entrega'. Avisar que hay una seccion de límites al final.")

# =====================================================================
# 3. Problema
# =====================================================================
s = slide()
header(s, "01 · Problema", "Estimar la curva del día siguiente, no un número suelto",
       "Potencia activa media por hora, en kW, para las proximas 24 horas.")
bullets(s, [
    ("Qué se pide: ", "la curva horaria P(t+1) ... P(t+24), y de ahí la energía del día, el pico y la hora del pico."),
    ("Para qué: ", "planificacion de carga, avisos al personal y decisiones de encendido."),
    ("Restricción central: ", "nada del futuro puede entrar al modelo. Ni el clima observado, ni el consumo del día que se predice."),
    ("Dificultad: ", "dos ciclos superpuestos, día y semana, más un calendario de feriados que cambia el perfil entero."),
], M, Inches(1.98), Inches(7.3), Inches(4.2), size=15)
picture(s, "01_serie_horaria.png", Inches(8.35), Inches(1.90), Inches(4.3), Inches(3.9))
caption(s, "Serie horaria corregida, oct-2026 a dic-2026", Inches(8.35), Inches(5.95), Inches(4.3))
footer(s, 3)
notes(s, "Enfatizar la restricción de no fuga: es lo que ordena todo el diseno experimental. "
         "El resultado es una curva, no un escalar: por eso se puede hablar de pico y de hora.")

# =====================================================================
# 4. Datos
# =====================================================================
s = slide()
header(s, "02 · Datos", "De 1 minuto a 1 hora: corregir antes de modelar",
       "El medidor 200 entrega potencia cada minuto; el factor de potencia estaba mal medido.")
bullets(s, [
    ("Agregación: ", "promedio horario en hora local. Una hora con menos de 30 min queda faltante: no se imputa."),
    ("Corrección: ", "P = S x 0,99. El P original venia sesgado por el factor de potencia."),
    ("Dataset supervisado: ", "una fila por (origen, horizonte): 14.878 filas y 27 features."),
    ("Serie de trabajo: ", "182 horas completadas por remuestreo de días reales, con respaldo y mapa para auditar."),
], M, Inches(1.98), Inches(6.6), Inches(4.1), size=14.5)
kpis(s, [
    ("814 h", "válidas", BLUE),
    ("25", "días completos", GREEN),
    ("14.878", "filas del dataset", AMBER),
    ("27", "features", NAVY),
], Inches(5.05), h=Inches(1.10))
tf = box(s, M, Inches(6.35), Inches(11.9), Inches(0.5))
text(tf, "La cobertura es la limitacion principal: 42 días con algun dato y un solo feriado observado.",
     size=11.5, color=RGBColor(0xB9, 0x1C, 0x1C), italic=True, first=True, space=0)
footer(s, 4)
notes(s, "Si preguntan por la corrección: el analizador nuevo permitio estimar el PF real; con 0,99 "
         "la serie queda consistente. Aclarar que las 182 horas rellenadas no son reales y están "
         "marcadas en el respaldo; el 8-12 no se relleno a proposito.")

# =====================================================================
# 5. Perfil
# =====================================================================
s = slide()
header(s, "03 · Análisis exploratorio", "Dos ciclos: el día y la semana",
       "El perfil horario se repite; el tipo de día decide el nivel.")
picture(s, "01_perfil_diario.png", M, Inches(1.92), Inches(7.0), Inches(4.55))
picture(s, "01_acf.png", Inches(7.95), Inches(1.92), Inches(4.6), Inches(4.55))
bullets(s, [
    ("Doble pico: ", "subida a las 7-8, meseta de 9 a 16, caida después de las 18."),
    ("Finde y feriado: ", "plano, cerca de 11 kW todo el día."),
    ("ACF: ", "picos en 24 y 48 h, y memoria semanal en 168 h."),
], M, Inches(6.30), Inches(11.9), Inches(0.9))
footer(s, 5)
notes(s, "Esta lamina justifica la climatología por hora y tipo de día: si el perfil se repite, "
         "promediar por celda ya es un modelo decente. La ACF justifica usar lags de 24 y 168.")

# =====================================================================
# 6. Exógenas
# =====================================================================
s = slide()
header(s, "04 · Variables exógenas", "La ocupación manda; el clima es un descriptor",
       "Lo que sobrevive al control por hora es lo que entra al modelo.")
picture(s, "08_ocupacion.png", M, Inches(1.85), Inches(7.35), Inches(4.35))
bullets(s, [
    ("Ocupación: ", "r = 0,920 con oficinas activas; 0,78 dentro de la misma hora."),
    ("Efecto: ", "+1,31 kW (+12 %) en las horas con oficinas activas."),
    ("Clima: ", "r = 0,567 crudo, pero 0,012 al controlar por hora. No mejora el MAE."),
    ("Conclusión: ", "el bloque es de ocupación, no térmico."),
], Inches(8.45), Inches(1.95), Inches(4.25), Inches(4.2), size=14, gap=10)
footer(s, 6)
notes(s, "La clave esta en la columna 'dentro de la misma hora': el clima correlaciona porque ambos "
         "siguen el ciclo diario, no porque lo explique. La ocupación si sobrevive. Decir que el "
         "clima se probo como feature y empeoro el MAE de 0,224 a 0,233.")

# =====================================================================
# 7. Feriado
# =====================================================================
s = slide()
header(s, "05 · Feriados", "Un feriado no es un día laboral flojo: es un domingo",
       "La variable exógena que manda, 30 veces más que el clima.")
kpis(s, [
    ("282,5 kWh", "laboral (13 días)", NAVY),
    ("263,2 kWh", "fin de semana (11)", BLUE),
    ("262,9 kWh", "feriado 16-11", AMBER),
    ("-19,6 kWh", "-6,9 % vs laboral", RGBColor(0xB9, 0x1C, 0x1C)),
], Inches(1.90), h=Inches(1.35))
bullets(s, [
    ("Regla del modelo: ", "si el día es feriado, se usa la celda de fin de semana y la corrección del GBM se anula (g = 0)."),
    ("Por que: ", "no hay ocupación laboral programada, así que el driver desaparece."),
    ("Efecto medido: ", "el 16-11 se pronóstico en 263,34 kWh contra 262,91 reales: 0,43 kWh, 0,16 %."),
    ("Cobertura: ", "un solo feriado observado. Es la regla más frágil del modelo."),
], M, Inches(3.65), Inches(11.9), Inches(2.6), size=15)
band(s, "El 8-12 se pronosticó con la misma regla antes de ver su dato: 263,3 kWh, pico 11,10 kW a las 10:00.")
footer(s, 7)
notes(s, "Contar la anecdota: en la primera versión el modelo sobreestimaba el 16-11 en 41 kWh "
         "(31 %) porque era lunes. Se diagnóstico como feriado, no como fallo. De ahí sale la regla, "
         "que después se aplico al 8-12.")

# =====================================================================
# 8. Formulación
# =====================================================================
s = slide()
header(s, "06 · Formulación", "Regresión directa multihorizonte, con el horizonte como feature",
       "Una fila por (origen, horizonte); 24 predicciones independientes desde el mismo t0.")
picture(s, "12_matriz_y_flujo.png", M, Inches(1.78), Inches(8.9), Inches(5.05))
bullets(s, [
    ("Directo, no recursivo: ", "la predicción de las 5 no alimenta la de las 6."),
    ("Un solo modelo: ", "el horizonte k entra como feature; no son 24 modelos."),
    ("Sin fuga: ", "lags, medias móviles y calendario se congelan en t0."),
    ("24 filas = 24 recorridos: ", "una sola llamada a predict."),
], Inches(9.55), Inches(1.95), Inches(3.2), Inches(4.3), size=13, gap=10)
footer(s, 8)
notes(s, "Si hay una sola lamina que explicar bien, es esta. La matriz 24x27 se arma una vez; "
         "las filas no se hablan entre si. La validación se hace por día de origen justamente "
         "porque la misma hora objetivo aparece en hasta 24 filas.")

# =====================================================================
# 9. Climatología
# =====================================================================
s = slide()
header(s, "07 · El modelo, parte 1", "La climatología: 48 promedios, no un modelo",
       "c(h, w) = promedio de la potencia observada en esa hora y ese tipo de día.")
clim = pd.read_csv(TAB / "12_flujo_prediccion.csv")  # solo para tamaños
b = None
import joblib
b = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
c48 = b["clim"].unstack()
data = [["hora", "laboral", "finde / feriado"]]
for h in range(24):
    data.append(["{:02d}:00".format(h),
                 "{:.2f}".format(c48.loc[h, 0]).replace(".", ","),
                 "{:.2f}".format(c48.loc[h, 1]).replace(".", ",")])
tbl = table(s, data, M, Inches(1.86), Inches(4.5), col_ratios=[1.0, 1.3, 1.5],
            size=9.5, header_size=9.5, row_h=Inches(0.185),
            align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
bullets(s, [
    ("Es un promedio, no un ajuste: ", "no hay optimizacion ni pesos."),
    ("48 celdas: ", "24 horas x 2 tipos de día, estimadas con ~15 días efectivos cada una."),
    ("El tipo de día decide: ", "a las 11:00 el laboral vale 13,16 kW y el finde 11,03 kW."),
    ("El feriado entra en la columna derecha ", "y la corrección del GBM se apaga."),
    ("Su límite: ", "acierta el promedio, pero un martes cualquiera se desvia +/- 0,86 kW."),
], Inches(5.65), Inches(1.92), Inches(7.0), Inches(4.6), size=14, gap=12)
footer(s, 9)
notes(s, "Insistir en que no es un modelo entrenado: es un groupby. Eso explica por qué es robusto "
         "y por qué no alcanza solo. El desvio de 0,86 kW dentro de la celda es la justificacion "
         "del GBM que viene en la lamina siguiente.")

# =====================================================================
# 10. GBM
# =====================================================================
s = slide()
header(s, "08 · El modelo, parte 2", "El GBM corrige el residuo, no la curva",
       "150 árboles de profundidad 3 sobre y - c, con tasa de aprendizaje 0,03.")
picture(s, "13_gbm_arboles.png", M, Inches(1.80), Inches(8.3), Inches(5.0))
bullets(s, [
    ("y_hat = c + g: ", "la tabla pone la forma, el árbol el nivel."),
    ("El primer árbol ", "separa noche de día con un solo corte: salas programadas."),
    ("150 árboles, 0,03: ", "pasos chicos que se suman; ninguno mueve la curva solo."),
    ("El GBM no ve el feriado: ", "no es feature; la regla se aplica afuera."),
], Inches(8.95), Inches(1.95), Inches(3.75), Inches(4.5), size=13, gap=10)
footer(s, 10)
notes(s, "Decir que el árbol no dibuja la curva: corrige la tabla. En el ejemplo, la climatología "
         "propone 13,16 y el árbol resta 0,24. Si el GBM se equivoca, se equivoca en décimas, "
         "no en los 13 kW.")

# =====================================================================
# 11. Cuántos árboles
# =====================================================================
s = slide()
header(s, "09 · El modelo, parte 3", "Cuántos árboles: 150 está en la meseta",
       "Más árboles no mejoran el test; el optimo mediano esta cerca de 100.")
picture(s, "14_arboles_curva.png", M, Inches(1.86), Inches(7.6), Inches(3.65))
bullets(s, [
    ("Mediana de 5 folds: ", "0,213 en 100 árboles; 0,215 en 150."),
    ("Menos de 25: ", "0,228-0,236; subajuste."),
    ("Más de 300: ", "0,221-0,229; sobreajuste."),
    ("Cuidado con el early stopping: ", "su 10 % se sortea por fila y esta contaminado."),
], Inches(8.35), Inches(1.95), Inches(4.35), Inches(3.2), size=13.5, gap=10)
tf = box(s, M, Inches(5.72), Inches(11.9), Inches(0.9))
rich(tf, [("Lectura: ", {"bold": True, "color": NAVY, "size": 13}),
          ("150 no es un optimo encontrado, es un presupuesto que cae dentro de la meseta. "
           "Se verifica después, no se asume.", {"color": MUTED, "size": 13})], size=13, first=True)
footer(s, 11)
notes(s, "Aquí se puede mencionar el GIF: muestra la curva moviendose árbol a árbol. Si preguntan "
         "por qué no 600, la respuesta es la curva: en la mediana empeora y en un día suelto "
         "mejora centesimas, o sea ruido.")

# =====================================================================
# 12. Validación
# =====================================================================
s = slide()
header(s, "10 · Validación", "Cinco bloques de días, sin barajar y sin fuga",
       "Rolling-origin: cada fold entrena con el pasado y evalua con el bloque siguiente.")
data = [
    ["Fold", "Días train", "Días test", "Filas train", "Filas test", "Ventana de test"],
    ["1", "7", "7", "1.950", "2.721", "18-10 a 23-10"],
    ["2", "14", "7", "4.671", "2.497", "24-10 a 28-10"],
    ["3", "21", "7", "7.168", "2.726", "29-10 a 04-11"],
    ["4", "28", "7", "9.894", "1.841", "05-11 a 13-11"],
    ["5", "34", "6", "11.735", "3.143", "14-11 a 29-11"],
]
table(s, data, M, Inches(1.92), Inches(7.5),
      col_ratios=[0.7, 1.1, 1.0, 1.2, 1.2, 1.8], size=11.5, header_size=11,
      row_h=Inches(0.47), align=[PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER,
                                 PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
bullets(s, [
    ("Por que por día: ", "cada hora objetivo aparece en hasta 24 filas; cortar por fila seria fuga."),
    ("Por que expansivo: ", "simula el despliegue: cada fold tiene más historia que el anterior."),
    ("Climatología por fold: ", "se recalcula solo con train."),
    ("Un borde honesto: ", "el último día de train solapa un día con test; se documenta."),
], Inches(8.55), Inches(1.95), Inches(4.15), Inches(4.3), size=13, gap=10)
band(s, "Sin shuffle: un split aleatorio daría un MAE optimista, porque cada hora objetivo aparece en hasta 24 filas.")
footer(s, 12)
notes(s, "Si preguntan por el 80/20: no existe, y es a proposito. Con rolling-origin cada fold "
         "tiene su tamano. El fold 1 tiene más test que train porque el bloque inicial tiene "
         "poca cobertura.")

# =====================================================================
# 13. Resultados
# =====================================================================
s = slide()
header(s, "11 · Resultados", "El error típico es de un décimo de kilovatio",
       "Híbrido con ocupación, mediana de 5 folds y holdout.")
kpis(s, [
    ("0,214 kW", "MAE mediano (horario)", BLUE),
    ("0,861", "R² fuera de muestra", GREEN),
    ("0,127 kW", "MAE horario fuera de muestra", AMBER),
    ("0,43 %", "error mediano de energía diaria", NAVY),
], Inches(1.90), h=Inches(1.35))
bullets(s, [
    ("Contra la climatología sola: ", "0,214 vs 0,234 de MAE mediano."),
    ("Energía diaria: ", "1,18 kWh de error mediano en 283 kWh; 1,66 kWh de media."),
    ("Por horizonte: ", "de 0,194 kW a 1 h hasta 0,209 kW a 24 h. Crece poco."),
    ("Holdout: ", "0,213 kW en el último bloque, el más difícil."),
], M, Inches(3.70), Inches(11.8), Inches(2.4), size=15)
band(s, "Con ocupación: 0,214 kW. Sin ocupación: 0,224. El aporte es real pero modesto: 0,010 kW de mediana.")
footer(s, 13)
notes(s, "Aclarar que 0,214 es la mediana por fold con ocupación; el resumen también reporta "
         "media 0,204 y holdout 0,213. No inflar: la mejora sobre climatología es de 0,02 kW.")

# =====================================================================
# 14. Tolerancias
# =====================================================================
s = slide()
header(s, "12 · Resultados", "No hay una 'exactitud' única: hay tolerancias",
       "Se reemplazo el 100 - MAPE por la fracción de horas dentro de cada error.")
data = [
    ["Tolerancia", "Horas dentro", "Qué significa"],
    ["+/- 0,1 kW", "54,3 %", "una de cada dos horas, casi exacta"],
    ["+/- 0,25 kW", "76,5 %", "tres de cada cuatro"],
    ["+/- 0,5 kW", "86,4 %", "el 86 % de las horas"],
    ["+/- 1,0 kW", "99,8 %", "prácticamente todas"],
]
table(s, data, M, Inches(1.95), Inches(7.6), col_ratios=[1.3, 1.2, 3.0],
      size=13.5, header_size=12, row_h=Inches(0.52),
      align=[PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
bullets(s, [
    ("Por que: ", "un MAPE de 1,2 % suena mejor de lo que es y esconde la cola."),
    ("La cola importa: ", "el 0,2 % fuera de +/-1 kW son las horas de transicion."),
    ("Como se usa: ", "para decidir cuánto margen dejar en una recomendación."),
], Inches(8.6), Inches(2.10), Inches(4.05), Inches(3.0), size=13.5, gap=12)
tf = box(s, M, Inches(4.85), Inches(7.6), Inches(1.2))
rich(tf, [("Loss de test (MSE): ", {"bold": True, "color": NAVY}),
          ("0,128 kW². Se reporta junto al MAE porque entrenar con MSE estima la media y "
           "evaluar con MAE mide la mediana: no son lo mismo.", {"color": MUTED})], size=12.5, first=True)
footer(s, 14)
notes(s, "Esta lamina responde a 'cual es la precisión'. Nunca dar un solo número: dar la curva "
         "de tolerancias. Si insisten, 0,214 kW de MAE horario y 0,43 % de energía diaria.")

# =====================================================================
# 15. Backtest y feriados
# =====================================================================
s = slide()
header(s, "13 · Pruebas fuera de muestra", "24 días de backtest y dos feriados",
       "Cada día se pronostica solo con historia anterior; el 8-12 se congelo antes de ver su dato.")
data = [
    ["Prueba", "Resultado"],
    ["Backtest rolling, 24 días", "mediana 1,18 kWh (0,43 %) · media 1,66 kWh (0,60 %)"],
    ["Pico diario", "error típico por debajo de 0,3 kW"],
    ["Feriado 16-11 (ya observado)", "263,34 vs 262,91 kWh · 0,43 kWh (0,16 %)"],
    ["Feriado 8-12 (congelado)", "263,3 kWh · pico 11,10 kW a las 10:00"],
    ["Serie de trabajo", "hasta el 7-12; el 8-12 no se relleno a proposito"],
]
table(s, data, M, Inches(1.95), Inches(8.3), col_ratios=[2.0, 3.6],
      size=12.5, header_size=12, row_h=Inches(0.62),
      align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
bullets(s, [
    ("El 8-12 ", "es la prueba prospectiva: se pronóstico sin ver el dato."),
    ("Queda pendiente ", "de que llegue la medicion real para cerrar el circulo."),
    ("Nada de esto usa ", "el día que se evalua."),
], Inches(9.35), Inches(2.20), Inches(3.3), Inches(3.2), size=13, gap=12)
footer(s, 15)
notes(s, "Decir que el 8-12 esta congelado y que no se toco después. Si preguntan si el modelo "
         "se reentreno con el 16-11: no, la regla es estructural.")

# =====================================================================
# 16. Comparacion
# =====================================================================
s = slide()
header(s, "14 · Comparación honesta", "El mejor no siempre es el que se despliega",
       "Mismos 5 folds y la misma regla de feriado para seis modelos.")
data = [
    ["Modelo", "MAE mediana", "MAE media", "Holdout", "Comportamiento en feriado"],
    ["rf_residuo", "0,214", "0,203", "0,214", "hereda la regla, estable"],
    ["xgb_residuo", "0,221", "0,208", "0,221", "hereda la regla, estable"],
    ["hibrido_gbm (desplegado)", "0,224", "0,209", "0,224", "hereda la regla, estable"],
    ["clim48", "0,234", "0,211", "0,240", "es la base de la regla"],
    ["rf_directo", "0,203", "0,236", "0,192", "se derrumba: 0,37 vs 0,12"],
]
table(s, data, M, Inches(1.95), Inches(8.6),
      col_ratios=[2.4, 1.1, 1.0, 1.0, 2.2], size=12, header_size=11,
      row_h=Inches(0.55), highlight=3,
      align=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
bullets(s, [
    ("Los directos ", "ganan la mediana y el holdout, pero no heredan la regla de feriado."),
    ("Las tres mejores alternativas ", "están dentro de 0,006 kW del desplegado."),
    ("Decisión: ", "se mantiene el híbrido por trazabilidad y robustez, no por ser el más preciso."),
], Inches(9.6), Inches(2.10), Inches(3.05), Inches(3.4), size=12.5, gap=12)
band(s, "El fold del feriado rompe el empate: los directos suben a 0,37-0,39 y los residuales se quedan en 0,12.")
footer(s, 16)
notes(s, "Aquí hay que ser frontal: el RF directo tiene mejor mediana. Se eligio el híbrido porque "
         "el feriado es un caso de uso real y el directo se cae ahí. Si el jurado valora solo MAE, "
         "aceptar la critica y explicar el trade-off.")

# =====================================================================
# 17. Banda
# =====================================================================
s = slide()
header(s, "15 · Incertidumbre", "La banda no es decorativa: cambia por hora",
       "Sigma estimada del error rolling, encogida por hora, con z = 1,2816 (80 %).")
kpis(s, [
    ("+/- 0,17 kW", "madrugada (sigma 0,136)", BLUE),
    ("+/- 0,41 kW", "mediodia (sigma 0,319)", AMBER),
    ("+/- 0,64 kW", "17:00 (sigma 0,499)", RGBColor(0xB9, 0x1C, 0x1C)),
], Inches(1.90), h=Inches(1.25))
bullets(s, [
    ("Cómo se estima: ", "desvio del error fuera de muestra por hora, encogido hacia la sigma global (k = 10)."),
    ("Por que encoger: ", "a las 7:00 hay pocas horas y la sigma cruda es inestable."),
    ("Lo que NO es: ", "no es un intervalo con garantia formal. Es una banda empirica, al 80 %."),
    ("El pico no tiene banda: ", "se publica el máximo de la curva media, no un cuantil."),
], M, Inches(3.55), Inches(11.8), Inches(2.6), size=15)
footer(s, 17)
notes(s, "Ser explicito con el límite: la banda no garantiza cobertura. Y el pico es el máximo de "
         "la media; si se necesita el pico con confianza hay que modelar cuantiles.")

# =====================================================================
# 18. Producto
# =====================================================================
s = slide()
header(s, "16 · Producto", "El modelo no vive en un notebook",
       "Tres piezas que lo usan todos los días.")
cols = [
    ("Dashboard", "4 pestañas", [
        "Pronóstico 24 h con banda y real",
        "Validación: backtest de 24 días",
        "Análisis: exógenas y benchmark",
        "Modelo: ecuaciones y límites",
        "Cada tabla descargable en CSV",
    ], BLUE, "streamlit run dashboard.py"),
    ("Bot de Telegram", "07:00 diario", [
        "Energía, pico y hora del pico",
        "P90 y máximo histórico del tipo",
        "Recomendaciones del RAG con enlace",
        "Aviso si supera el máximo (+2 % / +5 %)",
        "Alerta si la serie está vieja",
    ], GREEN, "Task Scheduler: PotenciaBot"),
    ("RAG documental", "3 PDFs UPME", [
        "PGEE, PROURE y PEN 2025-2055",
        "967 fragmentos, TF-IDF",
        "Generación extractiva: todo citado",
        "Sin LLM: cero invención",
        "Cita con institución y página",
    ], AMBER, "rag/suggest.py"),
]
w = int((W - 2 * M - Inches(0.36)) / 3)
for i, (title, sub, items, color, foot) in enumerate(cols):
    x = M + i * (w + Inches(0.18))
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.95), w, Inches(3.55))
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    head = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.95), w, Inches(0.10))
    head.fill.solid()
    head.fill.fore_color.rgb = color
    head.line.fill.background()
    tf = box(s, x + Inches(0.22), Inches(2.22), w - Inches(0.44), Inches(0.4))
    text(tf, title, size=17, color=NAVY, bold=True, first=True, space=0)
    tf = box(s, x + Inches(0.22), Inches(2.62), w - Inches(0.44), Inches(0.3))
    text(tf, sub, size=10.5, color=color, bold=True, first=True, space=0)
    tf = box(s, x + Inches(0.22), Inches(3.05), w - Inches(0.44), Inches(2.2))
    for j, it in enumerate(items):
        p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        r = p.add_run()
        r.text = "· "
        r.font.size = Pt(11.5)
        r.font.color.rgb = color
        r.font.bold = True
        r2 = p.add_run()
        r2.text = it
        r2.font.size = Pt(11.5)
        r2.font.color.rgb = INK
        r2.font.name = "Calibri"
    tf = box(s, x + Inches(0.22), Inches(4.95), w - Inches(0.44), Inches(0.35))
    text(tf, foot, size=9, color=GRAY, italic=True, first=True, space=0)
band(s, "Todo corre en local: Streamlit para el dashboard, el Programador de tareas para el bot y el RAG sin servicios externos.", y=Inches(5.95))
footer(s, 18)
notes(s, "Si hay tiempo, mostrar el dashboard en vivo. El bot es un comando programado, no un "
         "servidor: eso simplifica el despliegue. El RAG es extractivo a proposito: cada "
         "recomendación tiene institución, página y enlace.")

# =====================================================================
# 19. Límites
# =====================================================================
s = slide()
header(s, "17 · Límites y trabajo futuro", "Qué no prueba este trabajo",
       "Los límites son parte del resultado, no una nota al pie.")
bullets(s, [
    ("Poca historia: ", "25 días completos y un solo feriado observado. Las diferencias menores a 0,01 kW no son significativas."),
    ("El pico no esta garantizado: ", "se publica el máximo de la curva media, no un cuantil."),
    ("La banda es empirica: ", "no tiene garantia formal de cobertura."),
    ("La ocupación cubre hasta el 9-12: ", "fuera de ese rango se usa la media por hora y tipo de día."),
    ("El 8-12 sigue sin dato real: ", "la prueba prospectiva queda abierta."),
], M, Inches(1.95), Inches(7.3), Inches(4.4), size=14, gap=12)
tf = box(s, Inches(8.35), Inches(1.95), Inches(4.3), Inches(4.4))
text(tf, "Qué sigue", size=15, color=NAVY, bold=True, first=True, space=8)
text(tf, "1. Confirmar el 8-12 con la medicion real.", size=12.5, color=INK, space=6)
text(tf, "2. Sumar historia y más feriados para estimar la celda de feriado.", size=12.5, color=INK, space=6)
text(tf, "3. Modelar cuantiles si se necesita el pico con confianza.", size=12.5, color=INK, space=6)
text(tf, "4. Revisar si el clima aporta cuando haya más días.", size=12.5, color=INK, space=6)
text(tf, "5. Automatizar el reentrenamiento con el mismo protocolo.", size=12.5, color=INK, space=0)
band(s, "Todos los límites están cuantificados en el repositorio: RESUMEN.md, sección Límites.")
footer(s, 19)
notes(s, "No esconder los límites: enumerarlos primero genera credibilidad. El compromiso es que "
         "cada uno esta cuantificado en el repositorio.")

# =====================================================================
# 20. Cierre
# =====================================================================
s = slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(1.62), Inches(1.2), Pt(4))
accent.fill.solid()
accent.fill.fore_color.rgb = AMBER
accent.line.fill.background()

tf = box(s, M, Inches(1.95), Inches(11.2), Inches(2.2))
text(tf, "El consumo del bloque es de ocupación, no térmico.", size=27, color=WHITE,
     bold=True, first=True, space=10)
text(tf, "Un híbrido de calendario y ocupación estima la energía del día con un error típico "
         "de 0,43 % y acierta el feriado dentro de 0,16 %.", size=17,
     color=RGBColor(0xCB, 0xD5, 0xE1), space=0)

line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(4.55), Inches(11.9), Pt(1))
line.fill.solid()
line.fill.fore_color.rgb = RGBColor(0x33, 0x51, 0x7A)
line.line.fill.background()

tf = box(s, M, Inches(4.85), Inches(7.5), Inches(1.2))
text(tf, "Gracias", size=20, color=WHITE, bold=True, first=True, space=4)
text(tf, "Preguntas", size=13, color=RGBColor(0x94, 0xA3, 0xB8), space=0)
tf = box(s, Inches(8.2), Inches(4.90), Inches(4.4), Inches(1.2))
text(tf, "Repositorio", size=10, color=RGBColor(0x94, 0xA3, 0xB8), first=True, space=3)
text(tf, "Proyecto/potencia_activa", size=12, color=WHITE, space=2)
text(tf, "15 tests · run_all.ps1", size=11, color=RGBColor(0x94, 0xA3, 0xB8), space=0)
notes(s, "Cerrar con la frase y quedarse callado. Las preguntas previsibles: por qué no un LSTM, "
         "por qué no clima, por qué 150 árboles, que pasa con el pico.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("Guardado:", OUT)
print("Diapositivas:", len(prs.slides.__iter__.__self__._sldIdLst))
