# Datos

## Cadena

```text
ZIP del analizador + serie vieja de 1 min
        |
        v
medidor200_1min_corregido.csv        (1 min, PF corregido)
        |
        v
potencia_horaria_corregida.csv       (1 h, serie real)
        |
        v
potencia_horaria_simulada.csv        (serie de trabajo, continua)
```

## Archivos

| Archivo | Qué es | ¿Versionado? |
|---|---|---|
| `../Proyecto/data/processed/medidor200_1min.csv` | Serie vieja de 1 min del medidor 200 | Sí |
| `../../S1_ 2.txt` (raíz de TAM) | Export del analizador nuevo | No |
| `../../Edificio S1 Red normal.txt` (raíz de TAM) | Export del analizador nuevo | No |
| `data/processed/medidor200_1min_corregido.csv` | Serie de 1 min corregida | Sí |
| `data/processed/potencia_horaria_corregida.csv` | Serie horaria real | Sí |
| `data/processed/potencia_horaria_simulada.csv` | Serie de trabajo (real + relleno) | Sí |
| `data/processed/potencia_horaria_simulada_flag.csv` | Respaldo con las 182 horas marcadas | Sí |
| `data/recursos/horarios_s1_lelect.csv` | Ocupación horaria de las salas | Sí |
| `data/recursos/horarios_s1_lelect.json` | Horario recurrente, excepciones y reservas | Sí |
| `data/processed/clima_horario.csv` | Caché de Open-Meteo | Sí |

Los ZIP crudos (`analizador 200.zip`, `analizador 201.zip`, `data_zip.zip`) están en `../` y **no se versionan** (`.gitignore` excluye `*.zip`). Los PDFs del RAG tampoco: se descargan a `rag/cache/`.

## Cómo actualizar con datos nuevos

1. **Exportar** del analizador y descomprimir los TXT en la raíz de TAM:
   - `S1_ 2.txt`
   - `Edificio S1 Red normal.txt`

2. **Reconstruir la serie corregida**:

```powershell
python analysis\build_corrected_series.py
```

3. **Regenerar el relleno** (o borrar `potencia_horaria_simulada*.csv` si ya no hay hueco):

```powershell
python analysis\simulate_gap.py
```

4. **Reentrenar el bundle** (climatología, GBM con ocupación y banda por hora):

```powershell
python analysis\build_corrected_24h_bundle.py
```

5. **Verificar**:

```powershell
python -m pytest
```

O correr todo de una:

```powershell
.\run_all.ps1            # núcleo: serie, relleno, bundle, backtest, tests
.\run_all.ps1 -Full      # además: análisis, benchmark, notebook, RAG
```

## Ocupación

`data/recursos/horarios_s1_lelect.csv` lo genera el equipo a partir de
`horarios_s1_lelect.json` (horario recurrente del semestre 2026-S2, excepciones
como las pruebas Oxford y reservas puntuales). Si cambia el horario, se
regenera el CSV y el modelo lo toma sin reentrenar: `occupancy.py` lo lee en
cada pronóstico.

## Clima

`clima_horario.csv` es el caché de Open-Meteo para el campus (5,0296 N,
−75,4720 W). Se regenera con `analysis/exogenous_weather.py`. No entra al
modelo; se usa en el análisis de variables exógenas.
