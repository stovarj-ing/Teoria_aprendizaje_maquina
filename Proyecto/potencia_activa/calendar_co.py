"""Calendario de festivos de Colombia (2026).

Los festivos se listan con la fecha observada (Ley Emiliani ya aplicada).
Para años posteriores hay que actualizar el diccionario.
"""

from datetime import date

HOLIDAYS_2026 = {
    date(2026, 1, 1): "Año Nuevo",
    date(2026, 1, 12): "Reyes Magos",
    date(2026, 3, 23): "Día de San José",
    date(2026, 4, 2): "Jueves Santo",
    date(2026, 4, 3): "Viernes Santo",
    date(2026, 5, 1): "Día del Trabajo",
    date(2026, 5, 18): "Ascensión de Jesús",
    date(2026, 6, 8): "Corpus Christi",
    date(2026, 6, 15): "Sagrado Corazón de Jesús",
    date(2026, 6, 29): "San Pedro y San Pablo",
    date(2026, 7, 13): "Virgen de Chiquinquirá",
    date(2026, 7, 20): "Día de la Independencia",
    date(2026, 8, 7): "Batalla de Boyacá",
    date(2026, 8, 17): "Asunción de la Virgen",
    date(2026, 10, 12): "Día de la Raza",
    date(2026, 11, 2): "Todos los Santos",
    date(2026, 11, 16): "Independencia de Cartagena",
    date(2026, 12, 8): "Inmaculada Concepción",
    date(2026, 12, 25): "Navidad",
}

# Calendario 2027 (Ley Emiliani ya aplicada). Fuente: festivos.com.co/2027.
HOLIDAYS_2027 = {
    date(2027, 1, 1): "Año Nuevo",
    date(2027, 1, 11): "Reyes Magos",
    date(2027, 3, 22): "Día de San José",
    date(2027, 3, 25): "Jueves Santo",
    date(2027, 3, 26): "Viernes Santo",
    date(2027, 5, 1): "Día del Trabajo",
    date(2027, 5, 10): "Ascensión de Jesús",
    date(2027, 5, 31): "Corpus Christi",
    date(2027, 6, 7): "Sagrado Corazón de Jesús",
    date(2027, 7, 5): "San Pedro y San Pablo",
    date(2027, 7, 12): "Virgen de Chiquinquirá",
    date(2027, 7, 20): "Día de la Independencia",
    date(2027, 8, 7): "Batalla de Boyacá",
    date(2027, 8, 16): "Asunción de la Virgen",
    date(2027, 10, 18): "Día de la Raza",
    date(2027, 11, 1): "Todos los Santos",
    date(2027, 11, 15): "Independencia de Cartagena",
    date(2027, 12, 8): "Inmaculada Concepción",
    date(2027, 12, 25): "Navidad",
}

HOLIDAYS = {**HOLIDAYS_2026, **HOLIDAYS_2027}

_DOW = ["lun", "mar", "mie", "jue", "vie", "sab", "dom"]


def _as_date(value):
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def is_holiday(value):
    return _as_date(value) in HOLIDAYS


def holiday_name(value):
    return HOLIDAYS.get(_as_date(value), "")


def holidays_for_year(year):
    return {d: n for d, n in HOLIDAYS.items() if d.year == year}


def day_type(value):
    """Tipo de día para mostrar: lun..dom o feriado."""
    d = _as_date(value)
    if d in HOLIDAYS:
        return "feriado"
    return _DOW[d.weekday()]


def model_type(value):
    """Tipo de día para la climatología del modelo de 24 h.

    Con 15-20 días, estimar 7 medias diarias es sobreajuste. Se usa
    laboral / sábado / domingo / feriado.
    """
    d = _as_date(value)
    if d in HOLIDAYS:
        return "feriado"
    if d.weekday() == 5:
        return "sab"
    if d.weekday() == 6:
        return "dom"
    return "laboral"


if __name__ == "__main__":
    for d, name in sorted(HOLIDAYS_2026.items()):
        print(d, name, day_type(d))
