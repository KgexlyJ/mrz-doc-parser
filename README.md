# ID Parsing Tool (100% Local & Privacy-First)

Набор инструментов на Python для локального распознавания и структурированного извлечения данных с фотографий первых страниц **загранпаспортов** (ICAO 9303 TD3) и **удостоверений личности ЕС** (ICAO 9303 TD1 / TD2).

## Ключевые особенности
- **Максимальная конфиденциальность:** 100% локальная обработка, без отправки изображений и персональных данных во внешние облачные API (разрешены только `localhost` / `127.0.0.1`).
- **Извлекаемые поля:**
  - ФИО (`full_name`, `surname`, `given_names`, `patronymic`)
  - Дата рождения (`date_of_birth` в формате `YYYY-MM-DD`)
  - Серия и номер паспорта (`document_series`, `document_number`, `full_document_number`)
  - Машиночитаемая зона (`mrz_raw` + разобранная структура ICAO 9303 с проверкой контрольных сумм)
- **Стек (Подход B):**
  - Компьютерное зрение: `OpenCV` + `Pillow` (EXIF-ориентация, поиск границ документа, выравнивание наклона, CLAHE-улучшение контраста)
  - Локальный OCR и MRZ: `FastMRZ` + `RapidOCR` (ONNX Runtime) + строгий парсер/валидатор контрольных сумм ICAO Doc 9303 (`TD1`, `TD2`, `TD3`)
  - Семантическая валидация: локальная модель через `Ollama` (с автоматическим детерминированным fallback, если модель не запущена)

## Установка

Рекомендуется Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Опционально: локальная модель через Ollama
Для дополнительной валидации и исправления опечаток OCR можно использовать локальную модель (например, `qwen2.5:3b`):

```powershell
ollama pull qwen2.5:3b
```

## Использование

Проверить доступность локального Ollama:
```powershell
.\.venv\Scripts\python.exe main.py --check-ollama
```

Распознать одно изображение (с локальной LLM-валидацией или автоматическим fallback):
```powershell
.\.venv\Scripts\python.exe main.py data/samples/passport.jpg
```

Распознать папку `data/samples/` без LLM и выгрузить таблицу в CSV (фамилия, имя, гражданство, номер паспорта/ID):
```powershell
.\.venv\Scripts\python.exe main.py data/samples/ --no-llm --csv outputs/results.csv
```
*(Можно также указать только `--csv`, тогда по умолчанию будет обработана папка `data/samples`.)*

Распознать папку изображений с сохранением в JSON:
```powershell
.\.venv\Scripts\python.exe main.py data/samples/ --no-llm -o outputs/result.json
```

Сохранить промежуточные этапы предобработки OpenCV:
```powershell
.\.venv\Scripts\python.exe main.py data/samples/passport.jpg --save-debug debug_output/
```

## Тестирование

```powershell
.\.venv\Scripts\pytest.exe -v
```
