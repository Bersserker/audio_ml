# Классификация звуков животных Пантанала

Задание — в [task.md](task.md). Самостоятельный код экспериментов — в `scripts/experiment.py`, его определения целиком включены в `bird_audio.ipynb`: ноутбук не требует импорта локального модуля и подходит для переноса в Kaggle.

## Среда uv

Используется Python 3.12 и PyTorch с CUDA 12.4. RTX 3060 доступна вне песочницы, ограничивающей устройства /dev/nvidia*. Драйвер исправен; его переустановка не требуется. Зависимости описаны в **`pyproject.toml`** (стандартное название файла), точные версии зафиксированы в `uv.lock`.

```bash
UV_CACHE_DIR=/tmp/audio-ml-uv-cache uv sync --frozen
source .venv/bin/activate
jupyter lab bird_audio.ipynb
```

На Kaggle можно использовать установленный там CUDA PyTorch; локальный `pyproject.toml` также настроен на CUDA-сборки. Остальные зависимости доступны в типичном Kaggle Python image; проверить их по `artifacts/versions.json`.

## Воспроизведение

Данные должны лежать в `data/`, как указано в задании. Альтернативный путь задаётся переменной `AUDIO_DATA_DIR`. В Kaggle директория определяется по `train.csv`, если найден ровно один кандидат.

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/python scripts/execute_notebook.py
.venv/bin/python scripts/audit.py
```

Перед запуском проверить GPU: `.venv/bin/python scripts/check_gpu.py`. Скрипт обучения по умолчанию требует CUDA и прекращает запуск, если она недоступна; для намеренного CPU-запуска задать `AUDIO_DEVICE=cpu`.

**Генератор перезаписывает ноутбук и удаляет сохранённые выводы.** Для просмотра готовой работы открывать существующий `.ipynb`; для повторного выполнения без пересоздания достаточно второй команды. Полный цикл заново обучает три модели. `execute_notebook.py` сохраняет результаты после каждой ячейки; для Jupyter нужны локальные сокеты. В ограниченной песочнице это может потребовать разрешения среды выполнения.

Основное сравнение: до 100 исходных записей на primary вид; seed=42; GroupShuffleSplit по автору до нарезки; один центральный пятисекундный фрагмент на запись; 8 эпох. Primary и secondary labels объединяются. Все модели получают одинаковые записи и targets. CNN сохраняет восемь частотных позиций при усреднении по времени. Все модели используют один и тот же BCEWithLogitsLoss с pos_weight=sqrt(N_negative/N_positive), ограниченным сверху 10 и рассчитанным только по train; для отсутствующих классов вес 1. CNN с нуля сравнивается отдельно с той же CNN + SpecAugment/mixup и с замороженным EfficientNet-B0 ImageNet + линейной головой. Разные архитектуры ограничивают причинную интерпретацию сравнения. Все числа в отчёте формируются по реальным результатам.

Артефакты:

- `bird_audio.ipynb` — полный ноутбук с сохранёнными выводами;
- `artifacts/results.csv` — параметры, время, validation AUC и Public score при наличии;
- `artifacts/*_history.csv`, `artifacts/figures/` — история и графики;
- `artifacts/split.csv`, `artifacts/split.sha256` — фиксированное разбиение;
- `artifacts/checkpoints/` — лучшие веса;
- `artifacts/submission_baseline.csv`, `submission_augmented.csv`, `submission_pretrained.csv`, `submission_best.csv` — предсказания (все в `artifacts/`);
- `artifacts/species_analysis.csv`, `error_example.json`, `analysis.txt` — разбор результатов;
- `artifacts/audit.json` — независимая проверка после завершения;
- `artifacts/execution.log` — журнал выполнения.

Кэш mel и признаков экономит время, но действителен только при прежних параметрах. При изменении параметров предобработки изменить `Config.version` или удалить соответствующие файлы `artifacts/cache/*.npy`. Время общего mel-кэша выводится отдельно, время ImageNet-энкодера включено в `total_seconds` соответствующей модели.

## Kaggle

Нужны точный slug **учебного** соревнования, username и настроенный локально API-доступ. Разметка BirdCLEF+ 2026 запрещена и кодом не читается. Не следует угадывать учебное соревнование по названию исходного набора данных.

Принять правила в браузере, затем указать `KAGGLE_USERNAME` и `KAGGLE_COMPETITION` в окружении либо изменить первую ячейку ноутбука. Секреты не помещать в ноутбук или репозиторий.

```bash
.venv/bin/python scripts/kaggle_submit.py --competition COMPETITION_SLUG --submit
.venv/bin/python scripts/kaggle_submit.py --competition COMPETITION_SLUG --refresh-scores
.venv/bin/python scripts/kaggle_submit.py --competition COMPETITION_SLUG --username YOUR_USERNAME --prepare-notebook
.venv/bin/python scripts/kaggle_submit.py --competition COMPETITION_SLUG --username YOUR_USERNAME --push-notebook
```

`--prepare-notebook` готовит приватный Kaggle Notebook с GPU и подключённым соревнованием, `--push-notebook` отправляет его в Kaggle. Проверьте соответствие версии данных учебного соревнования локальной. `--submit` отправляет базовую и лучшую модель; если лучшей оказалась базовая, второй отправляется лучшая улучшенная. Повторный запуск пропускает уже отправленное содержимое по SHA256; новые предсказания с прежним именем файла допускаются. `--refresh-scores` сохраняет настоящие оценки в `artifacts/kaggle_scores.csv` и обновляет таблицу. Затем выполнить `.venv/bin/python scripts/refresh_report.py`, чтобы пересчитать таблицу и анализ с фактическими Public score и сохранить их в выводах ноутбука без повторного обучения.

Перед дедлайном выбрать итоговые отправки в Kaggle. Private score заполнять только после публикации. Самостоятельно прослушать три сохранённых аудиопримера, дополнить описание слышимого своими словами и загрузить `.ipynb` на учебную платформу. Эти действия нельзя считать выполненными по одному лишь локальному обучению.

Первый завершённый CPU-прогон на меньшей подвыборке сохранён в `artifacts/cpu_run/`. Его числа не входят в итоговое сравнение трёх CUDA-прогонов.
