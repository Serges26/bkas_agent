# Генератор тестовых кейсов БКАС

Локальный CLI на Python 3.12 превращает исходные артефакты в кейс БКАС 1.1. Первый профиль поддерживает Python-кейсы со стандартной библиотекой, одним целевым файлом и предоставленным эталоном. Для сборки нужны Python 3.12 и локальный Ollama с Qwen 3.5. Полная проверка требует Docker. Дополнительные пакеты Python для работы CLI не требуются. Окружение кейса использует официальный образ Python 3.12, зафиксированный по digest в Dockerfile.

[Требования и разбор примеров](docs/RESEARCH.md) · [Архитектура и девять шагов сборки](docs/ARCHITECTURE.md)

## Вход

Передайте каталог с исходниками или ZIP. Если архив содержит исходники вместе с готовой корзиной, укажите путь к исходной части через `--source`.

- Постановка в `task.md`, `task.txt`, `instruction.md` или файле `*_in_task`.
- Стартовый код в `repo/` или нумерованный дифф нового файла в `context.diff`, `context.txt` или `*_in_context`. Дифф должен содержать `oldPath: <old_file_not_found>`, `newPath:` и строки вида `1 + текст`. В этом формате первый компонент составного `newPath` — корень исходного проекта.
- Эталон в `reference.py` либо в одном блоке Python в файле `answer.md`, `answer.txt` или `*_out_answer`.
- Дополнительные требования в `rules.md`, `requirements.md` или в Markdown-файлах, переданных через `--rules`.
- Подтверждённые метаданные владельца отдельным TOML. Образец приведён ниже.

```toml
[task]
name = "demo/example"
description = "Краткое описание задачи"
authors = [{name = "Рабочая команда", email = "team@example.org"}]

[metadata]
bank_domain = "domain"
language = "python"
build_tool = "none"
difficulty = "easy"
source = "source-id"
team = "team-id"
```

## Запуск

Выполняйте команды из корня репозитория.

```sh
python3.12 -m bkas inspect /path/to/case
python3.12 -m bkas build /path/to/case --metadata /path/to/metadata.toml
python3.12 -m bkas validate /path/to/task
python3.12 -m bkas verify /path/to/task --evidence /path/to/new-evidence-dir
```

По умолчанию CLI обращается к `http://127.0.0.1:11434` с тегом `bkas-qwen35-9b:latest` и контекстом 16 384 токена. Настройки можно задать опциями `--ollama`, `--model`, `--num-ctx`. Для проверки без Docker передайте `--assemble-only`. Этот режим сохраняет структурно проверенного кандидата.
После неудачной Docker-проверки можно повторить полный цикл с `--retry-from /path/to/previous-run`. На пятом шаге Qwen получит только коды тестов, которые дали неожиданный результат, и краткие результаты этих тестов. Прошедшие проверки сохраняются.

В `runs/<run-id>/` сохраняются `events.jsonl`, рабочие материалы и `status.json`. После Docker-проверки успешный кейс остаётся в `task/`, отчёты base и oracle — в `evidence/`. При сбое кандидат и результаты завершившихся шагов доступны для разбора. Для каждого нового запуска создаётся отдельная папка. Java, Node, группировка нескольких кейсов и интеграция с корпоративным Harbor относятся к следующим этапам.

## Проверки проекта

```sh
python3.12 -m unittest discover -s tests -v
```
