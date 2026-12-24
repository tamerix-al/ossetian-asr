# Минимальный релиз E3.3 на Hugging Face

Публичный релиз: https://huggingface.co/tamerix/mms-ossetian-asr-e33 .
Commit: `b05b0c8537fd370a476d4cb8a427a61d75c5ecca`.
Релиз акустический, Greedy; D2/D3-clean и оригинальные датасеты исключены.
Подробные права и ограничения: [Model Card](../hf/README.md) и
[происхождение компонентов](../hf/DATA_PROVENANCE.md). Для Oral отдельно не
подтверждено право распространения обученных весов: найдено условие атрибуции,
но не специальное соглашение о весах. Публичность — явный выбор загрузчика.

Откройте `notebooks/hf_release.ipynb` в Colab GPU. Весь необходимый исходный код
встроен в ноутбук. Выполните ячейки 1–3, завершите скрытый ввод HF write-токена,
затем 4–6. Токен не передавать в чат, код, Git или Model Card. Пакет сначала
тестируется локально, загружается в приватный репозиторий, затем загружается
обратно с закреплённого HF commit и только после успеха становится публичным.

Эквивалентные команды из корня проекта в окружении с `[release]`:

```bash
hf auth login
python -m ossetian_asr.hf_release build --root /content/drive/MyDrive/ossetian_asr --output /content/hf-e33 --repo-id HF_USERNAME/mms-ossetian-asr-e33
python -m ossetian_asr.hf_release smoke --model /content/hf-e33 --audio /content/smoke.wav --device cuda
python -m ossetian_asr.hf_release publish --folder /content/hf-e33 --public --audio /content/smoke.wav --device cuda
```

В ноутбуке smoke.wav берётся из существующего CV Test и не публикуется. Его
содержимое и гипотеза не входят в smoke_test.json. Для пакета используются
только whitelist файлов. `release.json` содержит исходную ревизию MMS, хеши
активов, версию/эпоху и происхождение processor. Это native MMS adapter, не PEFT.

Рабочий пример после публикации:

```bash
python -m pip install -e ".[release]"
python -m ossetian_asr.hub_inference --model HF_USERNAME/mms-ossetian-asr-e33 --revision HF_COMMIT --device cpu speech.wav
```

Для новых записей заполните CSV по заголовку `examples/new_audio_manifest.csv`.
Используйте псевдонимы speaker_id, ручной reference и пути относительно CSV.
Аудио и эталоны держать вне Git (`data/` или отдельная приватная папка).
Отбор и границы фраз фиксировать до просмотра гипотез; новые записи не добавлять
в Train/LM и не использовать для настройки. Желательны новые люди/тексты/сессии;
если независимость неизвестна, отметить это в отчёте. При малом числе людей
результат диагностический; один speaker не даёт cluster CI.

```bash
python -m ossetian_asr.new_audio_eval --model HF_USERNAME/mms-ossetian-asr-e33 --revision HF_COMMIT --manifest data/new_audio/manifest.csv --output results/new_audio_eval/run1 --device cuda
```

Обе системы используют одну ревизию MMS, одинаковый processor, нормализацию,
Greedy и разбиение длинных WAV. Результаты: WER/CER, S/D/I, per-speaker,
гипотезы и парный bootstrap (если speakers >=2). Пока WAV/эталоны не готовы,
новая оценка считается отсутствующей, а не заменяется историческим Test.
