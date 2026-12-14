**Русский** · [English](GTX1060_QWEN4_MMQ.en.md)

# Qwen4-35B-A3B на GTX 1060 6 GB (`sm_61`): разгон prefill в 2 раза и инструкция

Короткий разбор того, как на старой **GTX 1060 6 GB** в паре со старым **Xeon E5649 (SSE4.2 без AVX/AVX2)** и **17 GiB RAM** запустить 35B MoE-модель **Qwen4-35B-A3B (`AD-IQ2_XXS`, контекст 128K)** со скоростью чтения промпта **до 380 tok/s** и генерации **27–29 tok/s** (и **42–45 tok/s** на коротких дозаписях в длинном чате на 80K–90K токенах).

---

## Часть 1. Что и почему ускорилось (короткая статья)

### Железо и исходная проблема
- **GPU:** NVIDIA GeForce GTX 1060 6 GB (`6144 MiB`, архитектура Pascal `sm_61`, драйвер `580.196.11`, CUDA `12.9`). Tensor Cores нет, но есть аппаратная целочисленная инструкция **`__dp4a`**.
- **PCIe:** H2D-пропускная способность `3.2 GB/s` (слот x8 при `LnkCap x16`).
- **CPU:** Intel Xeon E5649 @ 2.53 GHz (6 ядер / 12 потоков, только **SSE4.2** — без AVX/AVX2/FMA).
- **RAM:** 17 GiB.
- **Модель:** `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS` (`--max-context 131072`). В 6 GB VRAM помещается меньше половины роутируемых экспертов (**3 978 из 10 496** в стоке), остальные живут в pinned RAM.

На штатном бинарнике `strata-poly` чтение промпта упиралось в **191.5 tok/s** на ~9K токенах и проседало до **83–90 tok/s** на коротких промптах (`<1K` токенов).

Причин было три:
1. **Путь `by_blas()` на Pascal без MMQ.** Стандартный релизный бинарник собирается без `STRATA_POLY_MMQ`. На `sm_61` без Tensor Cores он на каждом слое деквантует веса в FP16 и прогоняет их по одной матрице через `cublasGemmEx`.
2. **Сброс коротких prefill на старый CPU.** Без `--cpu-share 0` короткие промпты отдавали холодных экспертов на Xeon E5649 с SSE4.2 (`dot_generic`).
3. **Нехватка VRAM под экспертов.** В 6 GB укладывалось только 38% экспертов (`3 978 / 10 496`).

### Что проверили и что получилось

Все замеры сделаны на одном и том же детерминированном тесте (поиск `ALERT_CODE=DELTA-7492-XK9` в логе на 180 строк, `8 993` токена, `reused=0`, `temperature=0`, `seed=42`, `reasoning_effort=none`, потоковый режим):

| Конфигурация | Старт | Экспертов в VRAM | Prefill ~570 tok | Prefill ~9K tok | Prefill ~25K tok | Decode (тёплый) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** (сток + `--basinkv`) | ~69 s | 3 978 | *(~83–90)* | **191.5 tok/s** (`46.96 s`) | *(~155–162)* | 16.4 tok/s (1-й зап.) |
| **A1** (сток + `--stage-ring 1 --stage-next 1 --stage-ahead 512 --cpu-share 0`) | 42 s | 3 979 | — | **192.0 tok/s** | — | 11.0 tok/s |
| **A2** (сток + `--kv q4_0 --dense-requant q4_k`, без `basinkv`) | 148 s | 4 318 | — | **191.8 tok/s** | — | 12.0 tok/s |
| **B1** (`MMQ=ON` + baseline-флаги) | 28 s | 3 998 | — | **369.8 tok/s** | — | 10.9 tok/s (1-й зап.) |
| **B3** (`MMQ=ON` + `--kv q4_0 --kv-block-cache 2048 --stage-ring 1`) | 25 s | 3 818 | — | **339.1 tok/s** | — | 7.2 tok/s (1-й зап.) |
| **B4** (`MMQ=ON` + `--basinkv --stage-ring 1 --stage-ahead 512 --cpu-share 0`) | 35 s | 3 998 | **198.6 tok/s** | **339.8–347.8 tok/s** | — | **23.4 tok/s** |
| **B5** (`MMQ=ON` + `--basinkv --stage-ahead 512 --cpu-share 0`) | 30–62 s | 3 997 | **177.2 tok/s** | **356.5 tok/s** | **315.5 tok/s** *(дозапись +91 tok: 42.9)* | **26.7–27.6 tok/s** |
| **B6** (`MMQ=ON` + `--basinkv --dense-requant q4_k --stage-ahead 512 --cpu-share 0`) | 146–152 s | **4 459** | **187.6 tok/s** | **378.3–380.0 tok/s** (`23.66 s`) | — | **29.2 tok/s** (`hit 0.960`) |

> На живом чате с прогретым контекстом **83K–91K токенов** (конфигурация **B6**, дозапись `+53..63` токена за ход) генерация держится на уровне **42.4–45.1 tok/s** при `146/147` принятых draft-токенов.

### Главные выводы
1. **Сборка с `-DSTRATA_POLY_MMQ=ON`** подключает Pascal `DP4A` MMQ-ядра (`ggml_cuda_mmq_get_config_pascal_dp4a`) и сразу даёт **~2× прироста prefill** (`191.5 → 369.8–380.0 tok/s`). Без пересборки никакие флаги на `sm_61` prefill не ускоряли (A1 и A2 остались на ~192 tok/s).
2. **`--stage-ahead 512 --cpu-share 0`** не даёт сваливать холодных экспертов на медленный SSE4.2-процессор при коротких промптах (`<1K` токенов): prefill вырос с ~83–90 до **177–199 tok/s**.
3. **`--dense-requant q4_k`** переквантует плотные тензоры при старте, освобождает **386.8 MiB VRAM** и добавляет **+461 эксперта** в GPU-кэш (`3 998 → 4 459 / 10 496`). Итог — **380.0 tok/s** prefill и **29.2 tok/s** на тёплом decode. Цена — более долгий старт сервиса (~146–152 с вместо ~30–60 с).
4. **Что НЕ зашло на 6 GB VRAM:** `--stage-ring 1` / `--stage-next 1` (съедают VRAM буфером стейджинга и режут `hit_rate`) и замена `--basinkv` на `--kv q4_0 --kv-block-cache 2048` (меньше экспертов в VRAM и просадка decode).
5. **Что выбрать:**
   - **B6** — максимум скорости в работе (если сервер поднимается как systemd-демон один раз и работает постоянно).
   - **B5** (убрать `--dense-requant q4_k`) — быстрый старт (~30–60 с) с небольшой потерей скорости (`356.5 tok/s` prefill, `27.6 tok/s` decode).
   - Если карта стоит в слоте PCIe x8 (как здесь `3.2 GB/s`), перенос в физический **x16** даст ещё один аппаратный резерв на подкачку холодных экспертов.

---

## Часть 2. Инструкция: как сделать как у меня сейчас

### 1. Требования
- Linux (проверено на Debian 12, `gcc 12.2`, `cmake 3.25.1`).
- **CUDA Toolkit 12.x** (использовался `12.9`, `/usr/local/cuda-12.9`). CUDA 13 **не подходит** — она убрала поддержку `sm_61`.
- Клонированный репозиторий и установленное Python-окружение `terminal/.venv` (через штатный `./setup.sh`), а также скачанный пак/модель и `expert-profile.txt`.

### 2. Собрать `strata-poly` с MMQ/DP4A для `sm_61`

В репозитории есть готовый скрипт [`tools/build_sm61_mmq.sh`](../tools/build_sm61_mmq.sh):

```bash
git clone https://github.com/belka3388/PolyStrata.git
cd PolyStrata

# Сборка с -DSTRATA_POLY_MMQ=ON и установкой в terminal/engine-poly/strata-poly
# (предыдущий бинарник автоматически сохранится как strata-poly.orig)
./tools/build_sm61_mmq.sh --install
```

Если CUDA установлена в нестандартный путь, передайте `--nvcc /path/to/nvcc`. Чтобы только собрать в `/tmp/poly-build-mmq` без замены рабочего бинарника, запустите скрипт без `--install`.

### 3. Настроить конфиг запуска (профиль B6)

Возьмите готовый шаблон [`terminal/examples/strata-qwen4-gtx1060-b6.json`](../terminal/examples/strata-qwen4-gtx1060-b6.json) и скопируйте его в `terminal/`:

```bash
cp terminal/examples/strata-qwen4-gtx1060-b6.json terminal/strata-qwen4-ud-iq2_xs.json
```

Откройте `terminal/strata-qwen4-ud-iq2_xs.json` и пропишите свои реальные пути:
- `"exe"`: путь до `terminal/engine-poly/strata-poly`
- `--model`: путь до первого шарда GGUF (`...-00001-of-00002.gguf`)
- `--expert-profile`: путь до `expert-profile.txt`
- `"tokenizer"`, `"cwd"`, `"log"`
- `"lib_dirs"`: пути к `bin` и `lib64` вашей CUDA 12.x
- `"host"`: оставьте `"127.0.0.1"` (или `"0.0.0.0"`, если нужен доступ по локальной сети с `--api-key`)

Ключевые флаги **B6**, которые уже прописаны в шаблоне:
- `--max-context 131072 --tail-skip 4`
- `--basinkv --basinkv-kv-quant wht_int4 --basinkv-index sphere`
- `--dense-requant q4_k` *(уберите этот флаг, если хотите быстрый старт как в **B5**)*
- `--vram-pool --vram-reserve-mib 256 --ple-direct`
- `--threads 10 --window 4` *(подбирайте `--threads` по числу потоков вашего CPU)*
- `--stage-ahead 512 --cpu-share 0`

### 4. Скрипт запуска и `systemd`-сервис

Создайте скрипт запуска `terminal/run-qwen4-ud-iq2_xs.sh`:

```sh
#!/bin/sh
cd "/root/PolyStrata/terminal"
exec "/root/PolyStrata/terminal/.venv/bin/python" "/root/PolyStrata/terminal/serve/server.py" \
  "--engine" "strata" \
  "--config" "/root/PolyStrata/terminal/strata-qwen4-ud-iq2_xs.json" \
  "--port" "8888"
```

```bash
chmod +x /root/PolyStrata/terminal/run-qwen4-ud-iq2_xs.sh
```

Создайте юнит `/etc/systemd/system/qwen4.service`:

```ini
[Unit]
Description=Qwen4 Startup Script
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/PolyStrata/terminal
ExecStart=/root/PolyStrata/terminal/run-qwen4-ud-iq2_xs.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Включите и запустите сервис:

```bash
systemctl daemon-reload
systemctl enable --now qwen4.service
```

### 5. Проверка после старта

Загрузка с `--dense-requant q4_k` занимает ~2.5 минуты (`~146–152 s`). Проверить готовность:

```bash
curl -s http://127.0.0.1:8888/health
```

В ответе должно появиться `"loaded": true`. В логе `terminal/strata-qwen4.log` (или вашем `log`) проверьте строки:
- `dense requant (q4_k): 382 tensors requantized, saved 386.8 MiB VRAM`
- `loaded in ... s; 4459 of 10496 routed experts in VRAM`
- `ready for requests (context 131072)`
