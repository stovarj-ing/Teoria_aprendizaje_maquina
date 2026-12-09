# RAG de recomendaciones con documentos oficiales

Cuando el pronóstico anticipa un consumo alto, el bot y el dashboard agregan **medidas documentadas** con su fuente y página. La recuperación se hace sobre documentos oficiales de la UPME; la generación es **extractiva y con cita**, no un modelo de lenguaje inventando texto.

## Fuentes

| Documento | Institución | Qué aporta |
|---|---|---|
| Guía para la formulación e implementación de Planes de Gestión Eficiente de la Energía en Entidades Públicas (PGEE) | UPME | Buenas prácticas de iluminación, climatización, equipos de oficina y mantenimiento |
| Plan de Acción Indicativo PROURE | UPME | Medidas y metas de eficiencia por sector |
| Plan Estratégico de Eficiencia Energética (PEN 2025-2055, Tomo I) | UPME | Política y medidas de eficiencia |

Los PDFs se descargan de `docs.upme.gov.co` al construir el índice y **no se versionan** (`rag/cache/`). El índice de fragmentos sí queda en `rag/index/chunks.json` para que la recuperación funcione sin red.

## Cómo funciona

```text
ingest    -> descarga los PDFs, extrae texto por página, corta en fragmentos de ~600 caracteres
retrieve  -> TF-IDF (unigramas y bigramas, sin acentos) sobre 967 fragmentos
suggest   -> arma la consulta según el tipo de aviso, recupera 25 candidatos,
             reordena por relevancia + densidad de medidas y extrae la ventana
             con más acciones concretas
```

Cada recomendación sale como una lista numerada, con la fuente enlazada:

```text
📚 Recomendaciones (documentos oficiales):
1) Configurar los equipos ofimáticos en modos stand by e hibernación (UPME, p. 39)
2) Sistemas de control de iluminación (sensores fotoeléctricos) … (UPME, p. 37)
3) Establecer horarios de operación del aire acondicionado … (UPME, p. 38)

Acción inmediata: verificar equipos que queden encendidos.
```

En Telegram la cita es un enlace al PDF en la página citada (se envía con `parse_mode=HTML`). En el dashboard el enlace abre la fuente. La cita incluye institución y página, y el texto está en la fuente: no hay resumen libre.

## Por qué extractivo

El entorno no tiene un modelo de lenguaje conectado. Un generador libre inventaría medidas que no están en los documentos, que es exactamente lo que este proyecto evita. Si más adelante se conecta un LLM, el cambio es una función: los fragmentos recuperados ya vienen con su cita y el prompt solo tendría que resumirlos sin agregar nada.

## Uso

```powershell
python -m rag.ingest     # descarga y construye el índice (una vez)
python alerts.py --dry-run
```

El bot agrega las medidas cuando el nivel es `critica`, `info` o `feriado`. El dashboard las muestra en la pestaña de 24 h, en el desplegable "Recomendaciones (documentos oficiales)".

## Límites

- Es recuperación **léxica**: no entiende sinónimos que no compartan palabras.
- Los documentos son de política pública; las tablas se extraen como listas y a veces arrastran encabezados. El texto es legible, no perfecto.
- Las medidas son generales para edificaciones públicas, no específicas de este bloque. La sugerencia operativa sigue siendo la del modelo (revisar HVAC, iluminación y equipos).
- El corpus cubre eficiencia energética, no seguridad eléctrica ni mantenimiento de equipos específicos.

## Archivos

| Archivo | Qué es |
|---|---|
| `rag/sources.json` | Documentos oficiales, institución y URL |
| `rag/ingest.py` | Descarga, extracción y fragmentación |
| `rag/retrieve.py` | Índice TF-IDF y búsqueda |
| `rag/suggest.py` | Consulta, extracción de medidas y formato con cita |
| `rag/index/chunks.json` | Fragmentos indexados (967) |
| `rag/cache/` | PDFs descargados (no versionado) |
