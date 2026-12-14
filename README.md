**Русский** · [English](README.en.md)

# PolyStrata — запуск Qwen4-35B-A3B на GTX 1060 6 GB (`sm_61`)

Форк [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) с готовым рецептом, конфигом и скриптом сборки `strata-poly` для старых карт **NVIDIA Pascal (`sm_61`)** на примере **GTX 1060 6 GB**.

На одной **GTX 1060 6 GB** + старом **Xeon E5649 (только SSE4.2, без AVX/AVX2)** + **17 GiB RAM** модель **Qwen4-35B-A3B (`AD-IQ2_XXS`, контекст 128K)** работает так:
- **Prefill (чтение промпта):** **~380 tok/s** на ~9K токенах (`23.7 s` вместо `47.0 s` в стоке — **×2 быстрее**), **315 tok/s** на ~25K, **187 tok/s** на коротких ~570 токенах
- **Decode (генерация):** **27–29 tok/s** на тёплом прогоне и **42–45 tok/s** на коротких дозаписях при контексте **80K–90K токенов**
- **VRAM кэш:** **4 459 / 10 496** экспертов в 6 GB (`dense requant q4_k` освобождает `386.8 MiB`)

> Почему так работает: в стоковой сборке нет `STRATA_POLY_MMQ`, поэтому на `sm_61` prefill идёт через медленный `by_blas()` (FP16-деквантизация + `cublasGemmEx`). Включение `-DSTRATA_POLY_MMQ=ON` с CUDA 12.x включает аппаратный `DP4A` на Pascal, а флаги `--stage-ahead 512 --cpu-share 0` и `--dense-requant q4_k` убирают сброс на старый CPU и расширяют кэш экспертов в 6 GB VRAM.

---

## Быстрый старт (как на GTX 1060)

1. **Собрать `strata-poly` с MMQ/DP4A** (нужна CUDA 12.x, т.к. CUDA 13 убрала `sm_61`):
   ```bash
   ./tools/build_sm61_mmq.sh --install
   ```
2. **Взять конфиг B6** из [`terminal/examples/strata-qwen4-gtx1060-b6.json`](terminal/examples/strata-qwen4-gtx1060-b6.json), прописать пути к своему GGUF, токенизатору и `expert-profile.txt`.
3. **Запустить сервер** (напрямую через `terminal/serve/server.py` или как `systemd`-сервис).

---

## Материалы в этом форке

- **Статья, замеры и полная пошаговая инструкция (включая `systemd`):** [`docs/GTX1060_QWEN4_MMQ.md`](docs/GTX1060_QWEN4_MMQ.md) ([English](docs/GTX1060_QWEN4_MMQ.en.md))
- **Скрипт сборки `sm_61` + `STRATA_POLY_MMQ=ON`:** [`tools/build_sm61_mmq.sh`](tools/build_sm61_mmq.sh)
- **Рабочий шаблон конфига (профиль B6):** [`terminal/examples/strata-qwen4-gtx1060-b6.json`](terminal/examples/strata-qwen4-gtx1060-b6.json)
- **Документация апстрима PolyStrata:** [`docs/OLDER_GPUS.md`](docs/OLDER_GPUS.md), [`docs/INSTALL.md`](docs/INSTALL.md), [`docs/models/qwen4.md`](docs/models/qwen4.md)
