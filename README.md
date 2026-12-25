# Ossetian ASR

[Модель на Hugging Face](https://huggingface.co/tamerix/mms-ossetian-asr-e33) ·
[Инструкция воспроизведения](docs/reproduce.md) · [Зависимости релиза](requirements-release.txt)

Распознавание осетинской речи на базе MMS-1B-All с адаптером `oss`. Проект сравнивает дообучение CTC-адаптера на Common Voice и проверенных устных сегментах с декодированием через словесные модели KenLM.

**Итоговая конфигурация E3.3 + D3-clean** — **25,900% WER** и **7,763% CER** на 219 записях Test. Акустический чекпоинт выбран на эпохе 7 из 8 по Dev WER. После очистки корпуса параметры декодирования сохранены — beam 50, α = 0,6, β = 1,0.

[Итоги экспериментов](summary.md) · [Аудит пересечений](checkpoint2_audit.md) · [Качественный анализ](notebooks/asr_quality_review.ipynb)

[Контрольная матрица CV Test от 24.12.2026](CV_CONTROLS_RESULTS.md): семь оценок E0/E3.3, S/D/I, per-speaker и парные bootstrap-интервалы.

## Релиз акустической модели

[Опубликованная модель и Model Card](https://huggingface.co/tamerix/mms-ossetian-asr-e33) · [Сборка и публикация](docs/hf_release.md) ·
[Colab для релиза](notebooks/hf_release.ipynb).
Акустический E3.3 с Greedy: **48,722% WER / 11,751% CER** на историческом CV Test.
Результат **25,900% WER** относится к системе с внешней D3-clean, которая не входит
в пакет модели. MMS/адаптер имеют ограничение CC-BY-NC-4.0; отдельные права на
распространение Oral-derived весов не подтверждены специальным соглашением
([проверка компонентов](hf/DATA_PROVENANCE.md)). Публичный негейтированный релиз:
`tamerix/mms-ossetian-asr-e33`, commit `b05b0c8537fd370a476d4cb8a427a61d75c5ecca`.
Проверены анонимное скачивание, SHA-256 всех 13 файлов манифеста и запись
успешного CUDA smoke test. Публикационный процесс также повторно загрузил
пакет с закреплённого HF commit перед открытием публичного доступа.

Воспроизводимый запуск опубликованного релиза:

```bash
git clone https://github.com/tamerix-al/ossetian-asr.git
cd ossetian-asr
python -m pip install -e ".[release]"
python -m ossetian_asr.hub_inference --model tamerix/mms-ossetian-asr-e33 --revision b05b0c8537fd370a476d4cb8a427a61d75c5ecca speech.wav
```

[Оценка новых WAV](docs/hf_release.md) сравнивает E0 и E3.3 с одинаковым Greedy;
CSV-шаблон — `examples/new_audio_manifest.csv`. Завершено
[диагностическое сравнение](docs/final_audio_eval.md) на 144 новых записях
(93 собственные, 51 CV; 11,70 мин): E3.3 Greedy — **35,51% WER / 6,69% CER**,
E3.3 + D3-clean — **11,84% WER / 2,71% CER**. Исходные фразы не проверены
по аудио, поэтому независимый вручную размеченный benchmark не заявляется.
Пересечения этих фраз с обучающими текстами KenLM не исключены.
Полные контрольные сравнения с baseline сохранены в отчётах; снижение
E3.3 Greedy → E3.3 + KenLM характеризует эффект декодирования с LM.

## Быстрый запуск без Google Drive

Проверенное окружение — Python 3.13. Создайте виртуальное окружение и активируйте
его: `source .venv/bin/activate` (Linux/macOS) или `.venv\Scripts\Activate.ps1`
(Windows PowerShell). HF-токен для публичной модели не требуется.

```bash
git clone https://github.com/tamerix-al/ossetian-asr.git
cd ossetian-asr
python -m venv .venv
# Активируйте окружение перед следующими командами.
python -m pip install -r requirements-release.txt
python -m pip install --no-deps -e .
python -m ossetian_asr.hub_inference --model tamerix/mms-ossetian-asr-e33 --revision b05b0c8537fd370a476d4cb8a427a61d75c5ecca --device cpu speech.wav
```

Замените `speech.wav` своим WAV. Команда печатает JSON с текстом распознавания.
Для GPU используйте `--device cuda` и подходящую CUDA-сборку PyTorch. Первый
запуск скачивает базовую MMS (несколько ГБ); только FP32-веса занимают около
4 ГБ памяти, дополнительно нужна память для вычислений. Произвольный WAV
приводится к mono 16 kHz; файлы длиннее 20 секунд разбиваются на части.
Этот запуск использует Greedy: KenLM в публичный релиз не включена.

## Результаты

| Конфигурация | Dev WER | Dev CER | Test WER | Test CER |
|---|---:|---:|---:|---:|
| E0 · исходная MMS, Greedy | 61,664% | 14,192% | 60,105% | 14,892% |
| E0 · Beam 50 без LM | — | — | 59,582% | 14,729% |
| E0 + D3-clean 5-gram | — | — | 28,862% | 8,868% |
| E1.2 · Common Voice, Greedy | 50,952% | 11,088% | 51,161% | 12,193% |
| E2 · Common Voice + Oral, Greedy | 50,245% | 10,529% | 48,955% | 11,875% |
| E3.3 · Common Voice + Oral v2, Greedy | 48,885% | 10,366% | 48,722% | 11,751% |
| E3.3 · Beam 50 без LM | — | — | 48,722% | 11,789% |
| E3.3 + фиксированный D2 | 36,596% | 8,300% | 38,153% | 9,656% |
| E3.3 + D3 5-gram | 23,328% | 5,494% | 24,681% | 7,542% |
| **E3.3 + D3-clean 5-gram** | **24,089%** | **5,693%** | **25,900%** | **7,763%** |

Прочерк означает отсутствие сохранённой оценки. WER и CER рассчитываются по суммарному числу ошибок и суммарной длине эталонов. CER учитывает пробелы.

Аудит исходного D3 выявил совпадения через границы строк и близкие варианты эталонов. При очистке удалили 107 строк и 1 113 слов. На Test все 21 дополнительные словесные ошибки после очистки пришлись на 41 клип с обнаруженным пересечением. На остальных 178 клипах гипотезы совпали. Параметры подбирались на Dev. Эталоны Dev и Test использовались при очистке, поэтому Test не был полностью скрытым. Common Voice Dev содержит записи только двух дикторов по доступным ID. [Подробности проверки](checkpoint2_audit.md).

## Данные и этапы

- **Common Voice 27.0 Ossetian** — 414 клипов Train, 252 Dev и 219 Test.
- **Oral v2** — 551 проверенный устный сегмент. Вместе с Common Voice Train использовано 965 сегментов. В E3.3 отношение весов CTC-потерь Common Voice к Oral составляет 2:1. [Подготовка устного корпуса](docs/oral_corpus.md).
- **D1 → D3-clean** — от CTC beam search без языковой модели до KenLM на Common Voice, Tatoeba, осетинских данных Community‑OSCAR, lid-oss и Википедии. В очищенном D3 осталось 879 678 строк. [Протокол D2](docs/e2_d2.md) · [Подготовка D3](docs/e3_d3.md).

## Посмотреть и воспроизвести

| Задача | С чего начать |
|---|---|
| Прослушать записи, сравнить гипотезы и оставить комментарии | [Качественный анализ в Colab CPU](notebooks/asr_quality_review.ipynb) |
| Повторить акустические эксперименты | [E0](notebooks/e0_baseline.ipynb) · [E1](notebooks/e1_finetune.ipynb) · [E2](notebooks/e2_train.ipynb) · [E3](notebooks/e3_train.ipynb) |
| Повторить декодирование | [E3.3 и D3](notebooks/e3_final_decode.ipynb) · [D3-clean на CPU](notebooks/d3_clean.ipynb) |
| Посмотреть кривые обучения и параметры запусков | [Локальный MLflow UI](scripts/open-mlflow.ps1) · [Ноутбук импорта](notebooks/mlflow_tracking.ipynb) |

Ноутбуки Colab используют `MyDrive/ossetian_asr` со структурой `project/`, `data/` и `results/`. Для повторного CPU-декодирования нужны сохранённые logits в `results/d1/cache`, тексты, бинарники и манифесты языковых моделей. Для повторной обработки длинных записей восстановите оригинальные WAV по инструкции `data/oral_corpus/RAW_AUDIO_ARCHIVE.txt` на Google Drive. Акустическое обучение на готовых сегментах читает пути из манифестов. [Синхронизация проекта](docs/drive_sync.md) · [Инвентаризация хранилища](storage_audit.md).

На Windows запустите команду из корня проекта и откройте [127.0.0.1:5000](http://127.0.0.1:5000). Скрипт берёт свежую копию базы MLflow с Drive.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/open-mlflow.ps1
```

## Локальная разработка

Требуется Python 3.10 или новее. Тесты запускаются из корня проекта.

```bash
python -m pip install -e ".[test,asr]"
python -m pytest
```

`normalize_text` применяет Unicode NFC и `casefold()`, приводит латинское `æ` к кириллическому `ӕ` и нормализует пробелы. `phrase_error_rates` считает метрики по одной паре, `corpus_error_rates` суммирует ошибки и длины эталонов по корпусу.

Чтобы проверить локальный архив Common Voice или папку с распакованным корпусом, запустите аудит данных. Для чтения MP3 нужна сборка libsndfile с поддержкой MP3.

```bash
python -m ossetian_asr.audit --archive /path/to/corpus.tar.gz
```

Аудит проверяет состав Train/Dev/Test, доступность аудио, пустые транскрипции и пересечения ID дикторов. Отчёт сохраняется в `results/e0/data_audit.json`.

## Состав репозитория и условия использования

- `src/ossetian_asr/` — инференс, нормализация, метрики, обучение и декодирование.
- `notebooks/` — Colab-сценарии; исторические эксперименты требуют структуры Drive.
- `configs/`, `docs/`, `tests/` — настройки, протоколы и программные проверки.
- `hf/` — Model Card, лицензии и шаблон пакета модели.
- `data/`, `results/`, веса, WAV, CTC-кеши и база MLflow исключены из Git.

Код распространяется под [MIT](LICENSE). Веса MMS и адаптера — CC-BY-NC-4.0;
условия источников и ограничения описаны в [DATA_PROVENANCE](hf/DATA_PROVENANCE.md).
Отдельные права на распространение Oral-derived весов специальным соглашением
не подтверждены. Аудио, индивидуальные эталоны и LM не переиздаются в GitHub.
