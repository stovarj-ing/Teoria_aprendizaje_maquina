param([switch]$Full)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"

function Paso($nombre, $comando) {
    Write-Host ""
    Write-Host "=== $nombre ===" -ForegroundColor Cyan
    iex $comando
    if ($LASTEXITCODE -ne 0) { throw "Falló: $nombre" }
}

$tam = (Resolve-Path "$PSScriptRoot\..\..\..").Path
$vieja = Join-Path $PSScriptRoot "..\data\processed\medidor200_1min.csv"
$txt1 = Join-Path $tam "S1_ 2.txt"
$txt2 = Join-Path $tam "Edificio S1 Red normal.txt"

if ((Test-Path $vieja) -and (Test-Path $txt1) -and (Test-Path $txt2)) {
    Paso "1. Serie corregida (PF)" "python analysis\build_corrected_series.py"
} else {
    Write-Host ""
    Write-Host "Se omite la reconstrucción de la serie: faltan los crudos." -ForegroundColor Yellow
    Write-Host "  necesidad: $vieja, $txt1, $txt2"
}

Paso "2. Relleno del hueco" "python analysis\simulate_gap.py"
Paso "3. Bundle 24 h (climatología + GBM + ocupación + banda)" "python analysis\build_corrected_24h_bundle.py"
Paso "3b. Dataset supervisado completo" "python analysis\export_dataset.py"
Paso "4. Backtest rolling diario" "python analysis\backtest_daily_rolling.py"

if ($Full) {
    Paso "5. Clima (Open-Meteo)" "python analysis\exogenous_weather.py"
    Paso "6. Índice de consumo" "python analysis\consumption_index.py"
    Paso "7. Ocupación: modelo" "python analysis\occupancy_check.py"
    Paso "8. Ocupación: análisis y horario de oficina" "python analysis\occupancy_analysis.py"
    Paso "9. Importancia del bundle" "python analysis\importance_bundle.py"
    Paso "10. Benchmark RF / híbrido / XGBoost" "python analysis\model_benchmark.py"
    Paso "11. Selección de 11 modelos (lento)" "python analysis\model_selection_corrected.py"
    Paso "12. Feriado 8-12" "python analysis\forecast_holiday_dec8.py"
    Paso "13. RAG: índice de documentos oficiales" "python -m rag.ingest"
    Paso "14. Notebook ejecutado" "python build_notebook.py"
    Paso "15. Diagramas" "python analysis\draw_flow.py"
    Paso "16. Diagrama del proyecto" "python analysis\draw_project_flow.py"
    Paso "17. GIF del proceso de predicción" "python analysis\draw_animation.py"
    Paso "18. Matriz de un día y flujo" "python analysis\draw_matrix.py"
    Paso "19. Matriz en Excel" "python analysis\export_matrix_excel.py"
    Paso "20. Diagrama del GBM" "python analysis\draw_gbm.py"
    Paso "21. Curva de arboles" "python analysis\boosting_curve.py"
    Paso "22. GIF del boosting" "python analysis\draw_boosting_gif.py"
    Paso "23. GIF hasta 600 arboles" "python analysis\draw_boosting_long.py"
    Paso "24. Presentacion PPTX" "python analysis\build_presentation.py"
}

Paso "17. Pruebas" "python -m pytest"

Write-Host ""
Write-Host "Listo. Dashboard:  streamlit run dashboard.py" -ForegroundColor Green
