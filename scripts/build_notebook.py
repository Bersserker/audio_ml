"""Build a self-contained notebook from original experiment source."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = nb.cells

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

code('''import os
KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "НЕ_УКАЗАН")
COMPETITION = os.environ.get("KAGGLE_COMPETITION", "НЕ_УКАЗАНО")
print("Kaggle username:", KAGGLE_USERNAME)
print("Competition:", COMPETITION)''')
md('''# Классификация звуков животных Пантанала

**Вопрос:** что помогает больше — аугментации или предобученный энкодер?

В ноутбуке три сопоставимых прогона: CNN с нуля, та же CNN со SpecAugment и mixup, замороженный EfficientNet-B0 ImageNet с обучаемой линейной головой. Одинаковые записи, seed=42, разбиение по авторам, 8 эпох. Обучение выполняется на CUDA GPU. Для ограничения времени эксперимента используется до 100 исходных записей на вид (15 443 записи). Это сравнение практических подходов; разные архитектуры ограничивают причинную интерпретацию эффекта предобучения.

Первая ячейка честно показывает отсутствие username, если он ещё не передан. Принятие правил, публикация Kaggle Notebook с GPU и отправки требуют доступа к аккаунту и конкретному учебному соревнованию.

Разметка теста не используется. `train_soundscapes_labels.csv` не читается. Метка primary и secondary относится ко всей записи: нужного голоса может не быть в выбранных 5 секундах.''')
source = (root / 'scripts/experiment.py').read_text()
for section in source.split('# %% ')[1:]:
    title, body = section.split('\n', 1)
    md('## ' + title)
    code(body)
md('''## Исследование данных

Длительности считаются по заголовкам всех train-файлов, а не только подвыборки. Число и порядок 234 классов берутся из `sample_submission.csv`.''')
code('metadata, sample, species, test_files = inspect_data()')
md('''## Два акустических домена

Показаны целая первая обучающая запись и целая первая минутная тестовая запись. Плееры позволяют прослушать их перед сдачей. Амплитуды плееров автоматически нормализуются браузером; сравнение исходной громкости делается по RMS в выводе.

Параметры: **32 кГц**, окно **1024 отсчёта = 32 мс**, шаг **320 отсчётов = 10 мс**, **128 mel-полос**, диапазон 20–16000 Гц, логарифм мощности с ограничением динамического диапазона 80 дБ. 32 кГц сохраняет высокие сигналы птиц и насекомых до 16 кГц, окно даёт номинальный шаг FFT 31,25 Гц и различает тональные полосы; шаг 10 мс показывает короткие импульсы. 128 полос — компромисс детализации и вычислительного бюджета. Для CNN полная картинка интерполируется в 128×256; это дополнительно уменьшает временную детализацию, при этом ни одно окно не обрезается.

ImageNet-энкодер получает RGB-копии картинки, пространственный размер 224×224 и нормализацию mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]. Применён resize всей спектрограммы вместо стандартного центрального crop фотографии, чтобы сохранить всё время и частоты. Спектрограммы всё равно отличаются от фотографий предобучения.''')
code('''train_example = metadata.iloc[0]
train_wave = read_audio(DATA / 'train_audio' / train_example.filename)
test_wave = read_audio(test_files[0])
audio_summaries = [
    show_audio(train_wave, f"Train: {train_example.filename} ({train_example.common_name})", 'train_spectrogram.png'),
    show_audio(test_wave, f"Test: {test_files[0].name}", 'test_spectrogram.png'),
]''')
md('''**Наблюдения по спектрограммам.** Train-пример длится 18,024 с: видны полосы около 4–6 кГц и широкополосная энергия выше, заметное затухание примерно после 14 с. В тестовой минуте яркие полосы около 4–5 и 6–7 кГц продолжаются почти всю запись; присутствует широкополосный фон. Одновременные полосы сами по себе не доказывают присутствие нескольких видов: это могут быть гармоники одного сигнала. Исходный RMS теста 0,04381 против 0,01442 у train, примерно в 3,04 раза больше (9,65 дБ). Нормализованные плееры могут скрывать эту разницу. Выше 8 кГц находится 7,78% энергии train-примера и 0,63% тестового.

**Прослушивание.** Плееры сохраняются в ноутбуке. Перед сдачей самостоятельно описать слышимые голоса, шум и одновременность сигналов. По одной спектрограмме нельзя достоверно назвать звучащий вид; визуальный анализ не выдаётся за прослушивание.''')
md('''## Честное разбиение и общие фрагменты

Сначала ограничиваем каждый primary вид до 100 целых записей фиксированным seed, затем выполняем GroupShuffleSplit по нормализованному `author`, и только потом извлекаем центральный фрагмент каждой записи. Все отсутствующие авторы консервативно объединены в одну группу. Разбиение не подбирается по результату и сохраняется в `artifacts/split.csv` вместе с SHA256.

Primary и известные secondary labels объединяются в multi-hot target; неизвестные labels пропускаются. BCE считает все остальные классы отрицательными. Это приближение: secondary-разметка может быть неполной, а слабая метка целой записи может дать ложноположительную метку окна. Короткие записи дополняются нулями. Фиксированный центральный crop одинаков для всех моделей, чтобы отделить эффект аугментаций от выбора фрагмента.''')
code('''selected, train_idx, val_idx, fingerprint = make_split(metadata)
feature_start = time.perf_counter()
x, y = build_features(selected, species, fingerprint)
common_preprocessing_seconds = time.perf_counter() - feature_start
print('Features:', tuple(x.shape), 'targets:', tuple(y.shape), 'common preprocessing seconds:', common_preprocessing_seconds)
print('Validation species with positives:', int((y[val_idx].sum(0) > 0).sum()))
np.save(OUT / 'validation_targets.npy', y[val_idx].numpy())''')
md('''## Контроль метрики и формата

Проверяем поведение на известном примере с одним отсутствующим видом и на идеальном ранжировании. Это проверка определения macro AUC, а не точности модели.''')
code('''metric_y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
metric_p = np.array([[.9, .1, .2], [.1, .9, .3], [.8, .2, .4], [.2, .8, .5]])
check_auc, check_table = macro_auc(metric_y, metric_p, ['a', 'b', 'absent'])
assert check_auc == 1 and np.isnan(check_table.auc.iloc[2])
check_random, _ = macro_auc(metric_y, np.full_like(metric_p, .5), ['a', 'b', 'absent'])
assert check_random == .5
print('Metric checks passed; undefined classes excluded.')''')
md('''## Эксперимент 1 — базовая CNN

Случайные веса, 234 логита, BCEWithLogitsLoss; усреднение по времени сохраняет 8 частотных позиций. Для всех моделей одинаковый pos_weight = sqrt(N_negative/N_positive), ограниченный сверху 10 и рассчитанный только по train; для отсутствующих классов вес 1. Это уменьшает доминирование отрицательных меток при 234 выходах; sigmoid применяется один раз при оценке. Лучшая эпоха определяется по validation macro ROC-AUC. Все 8 эпох выполняются даже при отсутствии улучшений.''')
code('''seed_everything()
baseline, baseline_result = run_training('baseline', SmallCNN(), x, y, train_idx, val_idx, species)''')
md('''## Эксперимент 2 — две аугментации

Та же CNN с теми же начальными весами. SpecAugment маскирует частотные и временные полосы, mixup смешивает картинки и multi-hot targets с Beta(0.4,0.4). Они применяются только в train; validation остаётся исходной. Порядок обучающих записей задаёт отдельный torch.Generator с тем же seed.''')
code('''seed_everything()
augmented, augmented_result = run_training('augmented', SmallCNN(), x, y, train_idx, val_idx, species, augment=True)''')
md('''## Эксперимент 3 — предобученный энкодер

EfficientNet-B0 с открытыми ImageNet-1K весами torchvision. Энкодер заморожен и всегда в eval, признаки кэшируются; с нуля обучается только Linear(1280,234). Аугментаций нет. Таблица отдельно показывает полное/обучаемое число параметров и время извлечения признаков. Это вариант с фиксированным энкодером, а не полноценное дообучение всего энкодера.''')
code('''seed_everything()
encoder = FrozenEncoder()
embeddings, extraction_seconds = extract_embeddings(encoder, x, fingerprint)
seed_everything()
pretrained, pretrained_result = run_training('pretrained', nn.Linear(embeddings.shape[1], 234), embeddings, y,
    train_idx, val_idx, species, preprocessing_seconds=extraction_seconds,
    encoder_parameters=sum(p.numel() for p in encoder.parameters()))''')
md('## Все результаты и кривые обучения')
code('''results = [baseline_result, augmented_result, pretrained_result]
table, best, per_species, correlation = results_and_plots(results, selected, species)
print('Best on validation:', best)''')
md('''## Предсказания: 66 × 12 окон

Окна [0,5), [5,10), …, [55,60) секунд. Идентификатор содержит конец окна. Отдельно создаются файлы всех трёх моделей и копия лучшей по validation. Колонки и порядок строк проверяются по образцу.''')
code('''test_row_ids, test_x = test_features(test_files)
write_submission('baseline', predict(baseline, test_x), test_row_ids, sample)
write_submission('augmented', predict(augmented, test_x), test_row_ids, sample)
test_embeddings, test_extraction_seconds = extract_embeddings(encoder, test_x, 'test_' + fingerprint)
write_submission('pretrained', predict(pretrained, test_embeddings), test_row_ids, sample)
import shutil
shutil.copyfile(OUT / f'submission_{best}.csv', OUT / 'submission_best.csv')
print('Best submission:', best)
assert set(test_row_ids) == set(sample.row_id)''')
md('## Разбор конкретной ошибки validation')
code("error = examine_error(best, selected, val_idx, y, species)")
md('## Ответы на исследовательские вопросы по фактическим результатам')
code('analysis = render_analysis(table, best, per_species, correlation, error, audio_summaries)')
md('''## Воспроизводимость, источники и оставшиеся действия

Подготовка фрагментов, разбиение, метрика, CNN и цикл обучения написаны в этом проекте. Готовые решения BirdCLEF не использовались. Внешние размеченные аудиоданные не использовались. Предобучение — **EfficientNet-B0, torchvision, ImageNet-1K IMAGENET1K_V1**; исходный checkpoint проверяется по префиксу SHA256 `7f5810bc`.

Документация:

- [Настройка uv и PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [EfficientNet-B0 и нормализация весов](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.efficientnet_b0.html)
- [MelSpectrogram](https://docs.pytorch.org/audio/2.6.0/generated/torchaudio.transforms.MelSpectrogram.html)
- [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

До сдачи необходимо указать username и ссылку на учебное соревнование, принять правила, создать Kaggle Notebook с GPU, выполнить минимум две принятые отправки и внести фактический Public score. Скрипт `scripts/kaggle_submit.py` отправляет файлы после настройки доступа. Private score заполняется только после его публикации. Необходимо самостоятельно прослушать сохранённые примеры, дополнить наблюдения своими словами и загрузить этот `.ipynb` на учебную платформу.''')
code('''import importlib.metadata
versions = {p: importlib.metadata.version(p) for p in ['torch','torchvision','torchaudio','numpy','pandas','scikit-learn','soundfile','librosa','nbformat']}
(OUT / 'versions.json').write_text(json.dumps(versions, indent=2))
print(json.dumps(versions, indent=2))
print('All local experiment cells completed. Kaggle actions and listening notes require completion as stated above.')''')
nb.metadata = {'kernelspec': {'display_name': 'Python (audio-ml uv)', 'language': 'python', 'name': 'python3'},
               'language_info': {'name': 'python', 'version': '3.12.3'}}
nbf.write(nb, root / 'bird_audio.ipynb')
print('Created bird_audio.ipynb:', len(cells), 'cells')
