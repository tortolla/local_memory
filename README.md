# RAG Memory Service

Локальный RAG-сервис для долговременной памяти: кладёшь документы, историю сообщений или правила поддержки — проект сам режет текст на смысловые чанки, строит BM25 + FRIDA индексы, поднимает Milvus и отдаёт поиск/ответы через HTTP API.

Основной сценарий — локальная retrieval-память для корпоративной поддержки, базы знаний, личной памяти, регламентов, карточек правил и интеграции с Dify/ботом/LLM-gateway. Исторический юридический корпус поддерживается только как legacy-формат импорта.

## Статус: самостоятельный модуль памяти

Этот репозиторий уже можно рассматривать как готовый `rag-memory-service`: он принимает документы, собирает индексы, поднимает поиск, хранит live-добавления и отдаёт результаты по HTTP API.

Отдельный git для него заводить необязательно, пока ты просто используешь его как память для будущей системы поддержки. Логичная граница такая:

```text
rag-memory-service
  отвечает за документы, чанки, индексы, live memory, поиск и источники

dialogue / support service
  отвечает за сессии, короткую историю N сообщений, промпты, LLM, UI/бота и бизнес-логику
```

То есть этот проект лучше оставить самодостаточным модулем памяти. Диалоговый модуль можно делать рядом в другой папке и обращаться к этому сервису через `/search_base_articles` или `/answer`. Если потом появятся отдельные релизы, деплой, команда или независимое версионирование, тогда уже имеет смысл вынести `rag-memory-service` в отдельный репозиторий.

Минимальное подключение будущего диалогового слоя:

```text
user message
  │
  ▼
dialogue service: берёт последние N сообщений и формирует search query
  │
  ▼
POST /search_base_articles
  │
  ▼
top-k источники из memory service
  │
  ▼
dialogue service: собирает prompt, вызывает LLM и сохраняет ответ
```

Важно: короткую историю диалога лучше хранить в dialogue service, а не складывать каждое сообщение в live memory. Live memory подходит для подтверждённых правил, инструкций, FAQ, заметок оператора и новых документов, которые должны участвовать в поиске у всех будущих запросов.

## Что проект умеет сейчас

- Принимать документы из `documents/` и legacy-корпус формата `data_big/*_laws`.
- Читать `.md`, `.txt`, `.pdf`, `.docx`, `.json`, `.jsonl`.
- Превращать историю сообщений из JSON/JSONL в нормальный текст.
- Резать документы на чанки с сохранением абзацев как смысловых единиц.
- Строить BM25 индекс для точных слов, номеров, артикулов, формулировок.
- Строить FRIDA embeddings для поиска по смыслу и перефразировкам.
- Загружать dense-вектора в Milvus.
- Делать гибридный поиск BM25 + FRIDA.
- Добавлять новую память онлайн без пересборки базового индекса и без рестарта API.
- Паковать готовую базу знаний в переносимый `.tar.gz` bundle.
- Строить embeddings на GPU-сервере, переносить bundle файлом и обслуживать поиск на CPU-сервере.
- Отдавать API для Dify/бота/внешнего приложения.
- Вызывать LLM через OpenAI-compatible `/chat/completions`, по умолчанию через OpenRouter.

Коротко: это не просто “поиск по файлам”, а отдельный слой памяти, который можно подключать к любому LLM-приложению.

## Как использовать этот репозиторий как шаблон памяти

Идея проекта: человек должен скачать репозиторий с GitHub, положить свои документы и быстро получить локальную память с API.

Есть два уровня использования.

### 1. Без доработок: “кинул документы и запустил”

Подходит, если у тебя обычные `.md`, `.txt`, `.pdf`, `.docx`, `.json`, `.jsonl`.

```bash
cp .env.example .env
./rag-local /path/to/my_docs/
```

После этого можно дергать:

- `/search_base_articles` — получить релевантные куски;
- `/answer` — получить ответ через подключенную LLM;
- `/memory/items` — добавлять новую память онлайн.

### 2. С небольшой адаптацией под свой домен

Подходит, если документы специфичные: карточки поддержки, дерево правил, выгрузка CRM, история чатов, инструкции операторов, внутренние регламенты.

Обычно менять нужно не всё ядро, а только один из слоёв:

| Что нужно адаптировать | Где смотреть |
| --- | --- |
| чтение своего формата | [app/document_loader.py](app/document_loader.py) |
| метаданные `title/category/source_group` | [app/document_loader.py](app/document_loader.py) |
| правила чанкинга | [app/retrieval/utils.py](app/retrieval/utils.py) |
| prompt генерации ответа | сейчас в [app/processor.py](app/processor.py), лучше вынести в конфиг |
| LLM provider | [app/llm.py](app/llm.py) и `.env` |

То есть репозиторий лучше воспринимать как “memory module template”: ingestion → chunking → indexing → search API → optional answer API.

## Главное архитектурное решение

Проект разделяет память на два слоя:

```text
                 ┌─────────────────────────────┐
                 │ документы / история / правила │
                 └──────────────┬──────────────┘
                                │
                                ▼
                    static build / rag-build
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
   BM25 static index                           FRIDA embeddings
   data/indexes/bm25                           data/indexes/frida
          │                                           │
          └─────────────────────┬─────────────────────┘
                                ▼
                   immutable artifact bundle
                   artifacts/bundles/*.tar.gz
                                │
                                ▼
                         Milvus collection
                         frida_chunks

       online additions while API is running
                                │
                                ▼
          ┌────────────────────────────────────────────┐
          │ live memory overlay                         │
          │ SQLite FTS5 + separate Milvus collection    │
          │ data/live_memory.sqlite3 + live_memory      │
          └────────────────────────────────────────────┘

                                │
                                ▼
                      hybrid retrieval API
              /search_base_articles, /answer
```

Почему так хорошо:

- Базовый bundle иммутабельный: если он собран и проверен, онлайн-добавления его не ломают.
- Новые записи появляются в поиске сразу через live overlay.
- Можно отдельно считать embeddings там, где есть видеокарта, а поиск держать на дешёвом CPU-сервере.
- API остаётся одинаковым для Dify, бота или будущего корпоративного gateway.

## BM25, FRIDA и гибридный поиск

В проекте есть два поисковых сигнала.

| Сигнал | Что ищет | Когда особенно полезен |
| --- | --- | --- |
| BM25 | точные слова, номера, имена, артикулы, устойчивые формулировки | “статья 15”, `seed phrase`, `AML`, номер транзакции, точный термин |
| FRIDA | смысл, перефразировки, похожие ситуации | “пользователь не получил перевод” ≈ “транзакция не дошла” |

Гибридный поиск объединяет оба сигнала. В Milvus-режиме `search_mode=hybrid` и `search_mode=weighted` сейчас идут через weighted-слияние:

```text
hybrid_score = DEFAULT_BM25_WEIGHT * bm25_score
             + DEFAULT_FRIDA_WEIGHT * frida_score
```

Дефолт из `.env.example`:

```env
DEFAULT_BM25_WEIGHT=0.3
DEFAULT_FRIDA_WEIGHT=0.7
DEFAULT_CANDIDATE_K=1000
```

То есть FRIDA сильнее влияет на общий результат, но BM25 спасает точные совпадения. Это нормальная стартовая пропорция для RAG-памяти: смысловой поиск должен вытаскивать релевантные куски, а lexical-поиск не даёт потерять конкретные номера/термины.

## Как документы превращаются в чанки

Код чанкинга находится в [app/retrieval/utils.py](app/retrieval/utils.py).

Логика такая:

1. Текст очищается от лишних пробелов, `\xa0`, BOM и слишком длинных пустых строк.
2. Документ делится по пустым строкам. То есть абзац считается базовой смысловой единицей.
3. Абзац не режется, пока он не длиннее `MAX_PARAGRAPH_SIZE`.
4. Сейчас `MAX_PARAGRAPH_SIZE=1500`.
5. Если абзац длиннее 1500 символов, он режется по предложениям.
6. Если даже предложение слишком длинное, применяется hard split с overlap.
7. Затем абзацы/части абзацев собираются в чанки до `CHUNK_SIZE=1800`.
8. Между соседними чанками есть overlap `CHUNK_OVERLAP=300`.
9. Для длинных частей используется `LONG_PIECE_OVERLAP=150`.
10. После этого к тексту чанка добавляется context prefix: категория, группа источника, документ, ключевые слова, иерархия.

Важная мысль: проект не пытается любой ценой сделать все чанки одинакового размера. Он старается сохранить смысловую структуру. Для RAG это обычно важнее, чем идеальная длина.

Настройки:

```env
CHUNK_SIZE=1800
CHUNK_OVERLAP=300
MAX_PARAGRAPH_SIZE=1500
LONG_PIECE_OVERLAP=150
```

`CHUNK_SIZE` применяется к основному тексту до добавления context prefix. Prefix добавляется потом, чтобы каждый чанк сам по себе содержал минимальный контекст: из какого документа он взят и к какой теме относится.

## Откуда берутся идентификаторы

Для документов из `documents/`:

- если это `.md` с YAML front matter и там есть `doc_id`, используется он;
- иначе `doc_id` строится из имени файла и hash относительного пути;
- `title` берётся из front matter, первого markdown-заголовка, первой нормальной строки или имени файла;
- `category` и `source_group` берутся из front matter или из папок;
- `key_words` можно задать в front matter, иначе часть ключевых слов извлекается автоматически.

Пример `.md` с метаданными:

```markdown
---
doc_id: wallet-seed-phrase-policy
title: Что делать, если пользователь просит восстановить seed phrase
category: support
source_group: crypto-wallet
key_words:
  - seed phrase
  - восстановление кошелька
  - приватные ключи
---

# Что делать, если пользователь просит восстановить seed phrase

Нельзя просить пользователя прислать seed phrase...
```

Если метаданных нет, проект всё равно создаст стабильный `doc_id`. Поэтому можно просто закинуть N `.txt` файлов с памятью — они будут импортированы и проиндексированы.

`chunk_id` у статических документов:

```text
{category}__{doc_id}__{chunk_ix}
```

У live memory:

- `source_id` задаётся вручную или генерируется из текста/заголовка;
- `doc_id` строится как `live-...`;
- `chunk_id` начинается с `live__...`;
- live-чанки хранятся отдельно от статического bundle.

## Поддерживаемые входные данные

### Простые документы

Положи файлы в `documents/`:

```text
documents/
  support/
    wallet/
      seed_phrase.md
      failed_transaction.txt
      aml_rules.docx
      refund_policy.pdf
```

Поддерживаются:

- `.md`
- `.txt`
- `.pdf`
- `.docx`
- `.json`
- `.jsonl`

### История сообщений

JSON/JSONL может быть в разных форматах:

- список сообщений;
- объект с `messages`;
- объект с `conversation`;
- объект с `history`;
- Telegram-like `messages`;
- ChatGPT export `mapping`.

Проект достаёт `role/from/sender/author`, `content/text/parts/body`, время сообщения и превращает это в обычный текст диалога.

### Legacy-корпус `*_laws`

Исторический импортный формат всё ещё поддержан как пример старого структурированного корпуса:

```text
data_big/
  construction_laws/
  customs_laws/
  energy_laws/
  general_laws/
  mining_laws/
  oil_laws/
```

Для такого корпуса используются `metadata.json`, `hierarchy.json`, папки `*_md`, ключевые слова и иерархия документа. Новый универсальный сценарий — складывать свои файлы в `documents/`.

## Быстрый старт: всё на одном сервере

```bash
cp .env.example .env
./rag-local /path/to/history.json /path/to/documents/
```

Что делает `rag-local`:

1. создаёт `.venv`;
2. ставит зависимости;
3. скачивает FRIDA в `models/FRIDA`;
4. импортирует переданные файлы/папки в `documents/`;
5. режет документы на чанки;
6. строит BM25;
7. считает FRIDA embeddings;
8. пакует bundle;
9. запускает Milvus через Docker Compose;
10. деплоит bundle в Milvus;
11. поднимает FastAPI на `127.0.0.1:8000`.

Проверка:

```bash
curl http://127.0.0.1:8000/health
```

Поиск:

```bash
curl -X POST http://127.0.0.1:8000/search_base_articles \
  -H "Content-Type: application/json" \
  -H "x-api-key: change-me-ingest-very-long-key" \
  -d '{
    "query": "что делать если пользователь потерял seed phrase",
    "top_k": 5,
    "search_mode": "weighted"
  }'
```

## GPU-сервер для embeddings → CPU-сервер для поиска

Это главный “производственный” сценарий, если видеокарта есть не там, где будет API.

### 1. На GPU-сервере

```bash
git clone <repo-url>
cd rag-memory-service
cp .env.example .env

RAG_BUILD_DEVICE=cuda ./rag-build /path/to/documents/
```

На выходе появится один файл:

```text
artifacts/bundles/<bundle-id>.tar.gz
```

Внутри bundle:

- `docs.parquet`;
- `chunks.parquet`;
- `chunk_stats.json`;
- `bm25.pkl`;
- `bm25_info.json`;
- `embeddings.npy`;
- `model_info.json`;
- manifest с checksum;
- FRIDA model, если build запущен стандартной командой `rag-build`.

### 2. Перенести файл на CPU-сервер

Например:

```bash
scp artifacts/bundles/<bundle-id>.tar.gz user@cpu-server:/opt/rag/
```

### 3. На CPU-сервере

```bash
git clone <repo-url>
cd rag-memory-service
cp .env.example .env

./rag-serve /opt/rag/<bundle-id>.tar.gz
```

Что делает `rag-serve`:

1. ставит CPU-зависимости;
2. запускает Milvus;
3. безопасно распаковывает bundle;
4. валидирует manifest/checksum;
5. загружает вектора в Milvus;
6. запускает API.

CPU-сервер не пересчитывает embeddings документов. Он только использует готовые вектора и локальную FRIDA-модель для embeddings поисковых запросов.

## Онлайн-добавление памяти без rebuild/restart

Если API уже работает, можно добавить документ сразу в live memory:

```bash
./memory-add --mode upsert /path/to/new_policy.md
```

Или добавить текст руками:

```bash
./memory-add \
  --mode append \
  --source-id global-memory \
  --text "Если пользователь сообщает о зависшей транзакции, сначала запросить tx hash и сеть."
```

Что происходит внутри:

1. API принимает текст через `POST /memory/items`.
2. Текст режется тем же чанкером.
3. Для чанков считаются FRIDA embeddings.
4. Чанки вставляются в отдельную Milvus collection `live_memory`.
5. Текст индексируется в SQLite FTS5 `data/live_memory.sqlite3`.
6. Следующий search уже ищет и в static bundle, и в live memory.

Чуть подробнее, по-человечески.

Static bundle — это “тяжёлая база”, которую мы собрали заранее. Там лежат обработанные документы, чанки, BM25 и FRIDA embeddings. Её не хочется трогать при каждом новом файле, потому что пересборка может быть долгой.

Live memory — это “быстрый верхний слой”. Когда ты добавляешь новую запись, проект не пересобирает весь corpus. Он делает маленький мини-build только для нового текста:

```text
новый текст
   │
   ▼
clean_text
   │
   ▼
split_text_into_chunks
   │
   ├──► SQLite memory_sources / memory_chunks
   │
   ├──► SQLite FTS5 lexical index
   │
   └──► FRIDA embeddings → Milvus live_memory
```

При поиске происходит обратное объединение:

```text
query
  │
  ├──► static BM25
  ├──► static Milvus / FRIDA
  ├──► live SQLite FTS5
  └──► live Milvus / FRIDA
          │
          ▼
   merge + normalize + weighted score
          │
          ▼
       top-k chunks
```

За счёт этого новая запись появляется в результатах сразу, а старый bundle остаётся нетронутым.

### Что именно хранится в live memory

В SQLite:

- `memory_sources` — логические источники: `source_id`, title, category, group, url, original text;
- `memory_chunks` — чанки live-документов;
- `memory_chunks_fts` — FTS5 индекс для lexical-поиска.

В Milvus:

- отдельная collection `live_memory`;
- `chunk_id`, `doc_id`, `category`, `source_group`, `title`, `chunk_ix`;
- FRIDA embedding каждого live-чанка.

Почему два хранилища, а не одно:

- SQLite удобно хранит текст, метаданные, список источников и lexical-поиск;
- Milvus нужен для быстрого dense-поиска по FRIDA embeddings;
- static и live индексы не мешают друг другу.

### `append` против `upsert`

`upsert` означает: “этот источник теперь должен выглядеть вот так”.

```bash
./memory-add --mode upsert --source-id refund-policy refund_policy.md
```

Старые чанки этого `source_id` удаляются, новые вставляются. Это удобно для политик, инструкций, файлов, которые заменяются целиком.

`append` означает: “добавь новую запись к уже существующей памяти”.

```bash
./memory-add \
  --mode append \
  --source-id operator-notes \
  --text "Новая заметка оператора..."
```

Старые чанки остаются, новые добавляются с продолжением `chunk_ix`. Это удобно для журнала наблюдений, новых кейсов поддержки, ежедневных заметок.

### Что происходит при ошибке

Запись live memory сделана осторожно:

- есть write lock, чтобы две записи не перемешались;
- сначала считаются чанки и embeddings;
- новые вектора вставляются в Milvus;
- потом SQLite обновляется транзакцией;
- если SQLite-часть падает, новые live-вектора откатываются удалением;
- при `upsert` старые вектора удаляются только после успешной вставки новых.

Идеальная distributed transaction между SQLite и Milvus тут не реализована, но текущая схема уже защищает от самого неприятного сценария: “удалили старое, новое не записали”.

### Ограничения live memory

- Live-добавление всё равно считает FRIDA embeddings, поэтому на CPU большие файлы могут добавляться не мгновенно.
- Это не очередь фоновых задач: запрос `POST /memory/items` ждёт завершения записи.
- Нет ACL на уровне отдельных документов.
- Нет версионирования источников, кроме поведения `append`.
- Нет автоматической дедупликации по смыслу; есть устойчивые `chunk_id` и hash содержимого.

Режимы:

| Режим | Поведение |
| --- | --- |
| `upsert` | заменить память с этим `source_id` |
| `append` | добавить новые чанки к существующему `source_id` |

Список live-источников:

```bash
curl "http://127.0.0.1:8000/memory/items" \
  -H "x-api-key: change-me-ingest-very-long-key"
```

Удаление live-источника:

```bash
curl -X DELETE "http://127.0.0.1:8000/memory/items/global-memory" \
  -H "x-api-key: change-me-ingest-very-long-key"
```

## API endpoints

Сервис запускается как FastAPI приложение [app/main.py](app/main.py).

| Endpoint | Метод | Для чего |
| --- | --- | --- |
| `/health` | `GET` | статус сервиса, bundle, Milvus, live memory, LLM config |
| `/search_base_articles` | `POST` | гибридный поиск по памяти |
| `/expand_context_chunks` | `POST` | расширить найденный чанк соседними чанками документа |
| `/answer` | `POST` | поиск + генерация ответа через LLM |
| `/memory/items` | `POST` | добавить/обновить live memory |
| `/memory/items` | `GET` | список live memory источников |
| `/memory/items/{source_id}` | `DELETE` | удалить live memory источник |
| `/ingest` | `POST` | legacy endpoint |
| `/result` | `POST` | legacy endpoint |

### `/search_base_articles`

```json
{
  "query": "как отвечать если пользователь просит вернуть доступ без seed phrase",
  "top_k": 8,
  "search_mode": "weighted"
}
```

`top_k` от 1 до 60.

`search_mode`:

- `weighted`;
- `hybrid`;
- `rrf`.

В Milvus-режиме сейчас поддержаны `weighted` и `hybrid`; оба используют weighted-схему. `rrf` доступен для numpy backend.

### `/answer`

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -H "x-api-key: change-me-ingest-very-long-key" \
  -d '{
    "query": "Что ответить клиенту, который просит восстановить seed phrase?",
    "top_k": 8,
    "temperature": 0.1,
    "max_completion_tokens": 1200
  }'
```

Что делает `/answer`:

1. вызывает `/search_base_articles` внутри приложения;
2. берёт найденные чанки как источники;
3. собирает prompt;
4. вызывает LLM provider через [app/llm.py](app/llm.py);
5. возвращает ответ и список источников.

Системный prompt для `/answer` доменно-нейтральный: он требует отвечать только по найденным источникам, ставить ссылки `[1]`, `[2]` и явно отмечать нехватку контекста.

## Подключение LLM по API

Сейчас проект умеет вызывать OpenAI-compatible Chat Completions API:

```env
LLM_PROVIDER=openrouter
LLM_API_KEY=
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL='~openai/gpt-latest'
LLM_TIMEOUT_SECONDS=120
```

То есть код не привязан намертво к OpenRouter. OpenRouter просто стоит дефолтом, потому что он даёт один endpoint для большого каталога моделей.

### Быстрая настройка OpenRouter

```bash
./configure-openrouter
```

Или руками в `.env`:

```env
LLM_PROVIDER=openrouter
LLM_API_KEY=sk-or-...
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL='~openai/gpt-latest'
```

После изменения `.env` перезапусти API.

### Известные LLM API providers

| Provider | Что это | Как подключать к текущему коду |
| --- | --- | --- |
| OpenRouter | роутер/агрегатор множества моделей через один API | уже дефолт: `LLM_BASE_URL=https://openrouter.ai/api/v1` |
| OpenAI API | прямой доступ к OpenAI models/tools/API | задать `LLM_BASE_URL=https://api.openai.com/v1`, ключ и модель |
| Anthropic Claude API | прямой Claude API | нативный API отличается; проще через OpenRouter или будущий adapter |
| Google Gemini API | Gemini/Google AI | есть собственный API и OpenAI compatibility в документации Google; для production лучше adapter/gateway |
| Together AI | open-source модели, OpenAI-compatible слой | `LLM_BASE_URL=https://api.together.ai/v1` |
| Fireworks AI | serverless/open models, OpenAI-compatible и Anthropic-compatible endpoints | `LLM_BASE_URL=https://api.fireworks.ai/inference/v1` |
| Groq | быстрый inference, OpenAI-compatible слой | `LLM_BASE_URL=https://api.groq.com/openai/v1` |
| AWS Bedrock / Vertex AI / Azure AI Foundry | enterprise cloud-платформы | лучше подключать через отдельный gateway/adapter |

Полезные официальные docs:

- [OpenRouter docs](https://openrouter.ai/docs)
- [OpenAI API docs](https://developers.openai.com/api/docs)
- [Anthropic Claude API docs](https://docs.anthropic.com/en/api/overview)
- [Google Gemini API docs](https://ai.google.dev/gemini-api/docs)
- [Together AI OpenAI compatibility](https://docs.together.ai/docs/openai-api-compatibility)
- [Fireworks quickstart](https://docs.fireworks.ai/getting-started/quickstart)
- [Groq OpenAI compatibility](https://console.groq.com/docs/openai)

Моё мнение по архитектуре: не надо превращать этот репозиторий в комбайн “и память, и routing моделей, и billing, и guardrails, и UI”. Этот проект лучше оставить как `rag-memory-service`. А корпоративную LLM-обёртку делать отдельным сервисом рядом:

```text
company-ai/
  rag-memory-service/    # этот проект: индексы, память, поиск, источники
  llm-gateway/           # роутинг моделей, промпты, политики, лимиты
  support-bot/           # Telegram/Web/CRM бот
  admin-ui/              # загрузка карточек, просмотр источников, eval
```

Почему так:

- RAG-память должна быть стабильной и проверяемой.
- LLM-routing будет часто меняться: модели, цены, fallback, лимиты, провайдеры.
- Policy checker/guardrails лучше держать ближе к генерации ответа, а не внутри retrieval.
- Бота/CRM/UI проще менять отдельно.

## Dify / внешний сервис

Минимальный вызов поиска:

```http
POST http://127.0.0.1:8000/search_base_articles
Content-Type: application/json
x-api-key: <DIFY_API_KEY>

{
  "query": "текст вопроса",
  "top_k": 8,
  "search_mode": "weighted"
}
```

Для Dify можно сделать HTTP tool/node, который вызывает этот endpoint. Dify получает найденные чанки, а затем уже сам LLM node пишет ответ. Или можно вызывать `/answer`, если хочешь, чтобы этот сервис сам делал retrieval + generation.

## Безопасность

По умолчанию `rag-serve` слушает только:

```text
127.0.0.1:8000
```

Это правильно. Не стоит просто так выставлять FastAPI наружу.

Если нужен доступ с другого сервера:

1. поставь длинный случайный `DIFY_API_KEY`;
2. поставь отдельные `DIFY_INGEST_API_KEY` и `DIFY_RESULT_API_KEY`, если надо разделять права;
3. используй private network/VPN/reverse proxy;
4. включи HTTPS на reverse proxy;
5. не публикуй `:8000` напрямую в интернет;
6. добавь rate limit и access logs на proxy;
7. не оставляй ключи вида `change-me-*`.

`rag-serve` специально отказывается стартовать на `HOST=0.0.0.0`, если ключ пустой или placeholder.

## Основные команды

### Скачать FRIDA

Обычно руками не нужно: `rag-build` и `rag-local` сами вызывают downloader.

Если нужно отдельно:

```bash
.venv/bin/python scripts/00_download_frida_model.py
```

### Импортировать документы в `documents/`

```bash
./add /path/to/file.txt /path/to/folder/
```

### Собрать artifacts без запуска API

```bash
./build-artifacts
```

или напрямую:

```bash
.venv/bin/python scripts/12_build_artifacts.py \
  --device auto \
  --batch-size 64 \
  --include-model \
  --archive
```

### Собрать переносимый bundle

```bash
./rag-build /path/to/documents/
```

### Запустить API из bundle

```bash
./rag-serve artifacts/bundles/<bundle-id>.tar.gz
```

### Локальный one-command запуск

```bash
./rag-local /path/to/documents/
```

### Добавить live memory

```bash
./memory-add --mode upsert /path/to/new_file.md
```

### Запустить только API

Если Milvus и artifacts уже готовы:

```bash
./serve
```

## Переменные окружения

Основные настройки лежат в `.env`.

| Переменная | Значение |
| --- | --- |
| `DIFY_API_KEY` | ключ для search/answer/list |
| `DIFY_INGEST_API_KEY` | ключ для записи live memory |
| `RAW_DATA_DIR` | legacy corpus, по умолчанию `data_big` |
| `DOCUMENTS_DIR` | пользовательские документы, по умолчанию `documents` |
| `PROCESSED_DIR` | `docs.parquet`, `chunks.parquet`, stats |
| `INDEXES_DIR` | BM25 и FRIDA artifacts |
| `FRIDA_MODEL_ID` | Hugging Face model id |
| `FRIDA_MODEL_PATH` | локальная папка FRIDA |
| `VECTOR_BACKEND` | обычно `milvus` |
| `MILVUS_COLLECTION` | static collection |
| `LIVE_MILVUS_COLLECTION` | live memory collection |
| `LIVE_MEMORY_DB_PATH` | SQLite live memory DB |
| `DEFAULT_BM25_WEIGHT` | вес BM25 |
| `DEFAULT_FRIDA_WEIGHT` | вес FRIDA |
| `MAX_PARAGRAPH_SIZE` | hard limit абзаца |
| `LLM_BASE_URL` | base URL LLM provider |
| `LLM_API_KEY` | LLM API key |
| `LLM_MODEL` | модель для `/answer` |

## Что создаётся на диске

```text
data/
  processed/
    docs.parquet
    chunks.parquet
    docs.jsonl
    chunks.jsonl
    chunk_stats.json
  indexes/
    bm25/
      bm25.pkl
      bm25_info.json
    frida/
      embeddings.npy
      model_info.json
  live_memory.sqlite3

models/
  FRIDA/

artifacts/
  bundles/
    <bundle-id>/
    <bundle-id>.tar.gz
```

## Пример 1: бот поддержки криптокошелька

Допустим, тебе дали не “красивую базу знаний”, а набор карточек правил:

```text
support_cards/
  seed_phrase.md
  failed_transaction.md
  aml_review.md
  wrong_network.md
```

Карточка может выглядеть так:

```markdown
---
doc_id: failed-transaction
title: Пользователь не видит входящую транзакцию
category: support
source_group: crypto-wallet
key_words:
  - tx hash
  - blockchain network
  - pending transaction
---

# Пользователь не видит входящую транзакцию

Если пользователь сообщает, что перевод не пришёл, сначала нужно уточнить:

1. tx hash;
2. сеть;
3. адрес получателя;
4. время отправки.

Нельзя просить seed phrase, private key или коды 2FA.

Если tx hash отсутствует, объяснить, что без него невозможно проверить статус в сети.
```

Запуск:

```bash
./rag-local support_cards/
```

Запрос:

```bash
curl -X POST http://127.0.0.1:8000/search_base_articles \
  -H "Content-Type: application/json" \
  -H "x-api-key: change-me-ingest-very-long-key" \
  -d '{
    "query": "клиент говорит что перевод не дошел и просит проверить",
    "top_k": 5
  }'
```

За счёт чего это работает:

- FRIDA поймёт, что “перевод не дошел” связан с “пользователь не видит входящую транзакцию”.
- BM25 подхватит точные термины вроде `tx hash`, `seed phrase`, `2FA`.
- Context prefix сохранит категорию и название карточки внутри каждого чанка.
- Если потом появится срочное правило, его можно добавить через `memory-add` без rebuild.

## Пример 2: GPU build + CPU serving + live update

Сценарий: есть тяжёлый архив истории поддержки, embeddings хочется считать на GPU, а API держать на маленьком CPU-сервере.

На GPU:

```bash
RAG_BUILD_DEVICE=cuda ./rag-build /mnt/support/history.jsonl /mnt/support/rules/
```

Перенос:

```bash
scp artifacts/bundles/20260625T120000Z-portable.tar.gz cpu:/opt/rag/
```

На CPU:

```bash
./rag-serve /opt/rag/20260625T120000Z-portable.tar.gz
```

Через неделю добавили новое правило:

```bash
./memory-add \
  --mode append \
  --source-id weekly-updates \
  --title "Обновления поддержки за неделю" \
  --category support \
  --source-group crypto-wallet \
  --text "С 25 июня 2026 при вопросах по новой сети X сначала проверять memo/tag."
```

За счёт чего это работает:

- CPU-сервер не пересчитывает embeddings старого корпуса.
- Базовый bundle остаётся тем же.
- Новая запись попадает в SQLite FTS5 и Milvus `live_memory`.
- Общий search объединяет static BM25, static Milvus, live FTS5 и live Milvus.

## Пример 3: RAG как локальный tool для Dify

Сценарий: Dify или другой агент отвечает пользователю, но перед ответом вызывает локальный retrieval.

Dify tool:

```http
POST http://<private-rag-host>:8000/search_base_articles
x-api-key: <DIFY_API_KEY>
```

Body:

```json
{
  "query": "{{user_question}}",
  "top_k": 8,
  "search_mode": "weighted"
}
```

Дальше LLM prompt в Dify:

```text
Ответь пользователю только на основании найденных источников.
Если источников недостаточно — скажи, что нужно уточнение или эскалация.
Запрещено просить seed phrase/private key/2FA codes.

Источники:
{{search_base_articles.items}}
```

За счёт чего это работает:

- этот проект отвечает только за память и источники;
- Dify отвечает за сценарий общения;
- LLM видит не весь корпус, а только top-k релевантных фрагментов;
- запреты и policy checker можно держать на уровне Dify/gateway.

## Тесты и проверки

Набор быстрых unit tests:

```bash
python3 -m unittest \
  tests.test_live_memory \
  tests.test_live_memory_service \
  tests.test_chunking \
  tests.test_artifact_bundle \
  tests.test_llm
```

На чистой машине перед тестами может потребоваться установка зависимостей из `requirements-common.txt` или `requirements-cpu.txt`. Полный end-to-end с FRIDA + Milvus требует установленных зависимостей, скачанной модели и Docker.

## Короткая рекомендация по дальнейшей архитектуре

Этот репозиторий лучше считать “памятью”:

```text
входные документы → чанки → индексы → поиск → источники
```

А “корпоративную оболочку под LLM” лучше строить рядом:

```text
пользователь → бот/UI → llm-gateway → rag-memory-service → sources → model → policy checker → ответ
```

Так система не превращается в кашу. RAG остаётся надёжной базой фактов, а gateway становится местом, где можно спокойно менять модели, провайдеров, промпты, безопасность, лимиты и бизнес-логику.
