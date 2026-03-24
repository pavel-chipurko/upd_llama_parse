#!/usr/bin/env python3
"""
Локальный запуск обработки юридических документов.

Использование:
    # Один файл:
    python run_local.py data/document.pdf

    # Несколько файлов (с дедупликацией):
    python run_local.py data/file1.pdf data/file2.docx data/scan.jpg
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Check for API key before importing workflow modules
if not os.getenv("LLAMA_CLOUD_API_KEY"):
    print("❌ Ошибка: API ключ не найден!")
    print()
    print("Создайте файл .env с содержимым:")
    print("  LLAMA_CLOUD_API_KEY=llx-ваш-ключ")
    print()
    print("Или установите переменную окружения:")
    print("  export LLAMA_CLOUD_API_KEY=llx-ваш-ключ")
    print()
    print("Получить ключ: https://cloud.llamaindex.ai → Settings → API Keys")
    sys.exit(1)

from extraction_review.clients import get_llama_cloud_client
from extraction_review.process_file import (
    BatchFileEvent,
    FileEvent,
    FileFormatError,
    SegmentProcessedEvent,
    Status,
    batch_workflow,
    validate_file_format,
    workflow,
)


async def upload_file(file_path: Path, max_retries: int = 3) -> str:
    """Загружает файл в LlamaCloud и возвращает file_id."""
    # Validate format before upload
    format_error = validate_file_format(file_path.name)
    if format_error:
        print(f"\n{format_error}")
        raise FileFormatError(file_path.name, file_path.suffix)

    # Check file size
    file_size_mb = file_path.stat().st_size / (1024 * 1024)
    print(f"📤 Загрузка: {file_path.name} ({file_size_mb:.1f} MB)")

    client = get_llama_cloud_client()

    for attempt in range(max_retries):
        try:
            with open(file_path, "rb") as f:
                file_obj = await client.files.create(
                    file=f,
                    purpose="split",
                    external_file_id=file_path.name,
                )
            print(f"✅ Загружен: {file_obj.id}")
            return file_obj.id
        except Exception as e:
            if "timeout" in str(e).lower() and attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"⏳ Таймаут, повтор через {wait_time} сек... (попытка {attempt + 2}/{max_retries})")
                await asyncio.sleep(wait_time)
            else:
                raise

    raise RuntimeError(f"Не удалось загрузить файл после {max_retries} попыток")


async def process_single_file(file_path: Path) -> None:
    """Обработка одного файла."""
    file_id = await upload_file(file_path)

    print("\n🔄 Обработка документа...\n")

    handler = workflow.run(start_event=FileEvent(file_id=file_id))

    # Получаем статусы в реальном времени
    async for event in handler.stream_events():
        if isinstance(event, Status):
            icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}.get(event.level, "")
            print(f"{icon} {event.message}")
        elif isinstance(event, SegmentProcessedEvent):
            print(
                f"📄 Сегмент {event.segment_index + 1}: {event.category} (стр. {event.pages})"
            )

    result = await handler

    if not result:
        print("\n⚠️ Не найдено документов для обработки")
        return

    print(f"\n✅ Готово! Обработано {len(result)} документов")

    # Вывод результатов
    for doc in result:
        print(f"\n{'='*50}")
        if doc.get("extracted_data") and doc["extracted_data"].get("data"):
            data = doc["extracted_data"]["data"]
            # Показываем точный тип документа (определён LLM)
            doc_type = data.get("document_type", doc["category"])
            print(f"📑 {doc_type}")
            print(f"   Категория: {doc['category']} | Страницы: {doc['pages']}")
            if data.get("document_title"):
                print(f"   Название: {data['document_title']}")
            if data.get("document_number"):
                print(f"   Номер: {data['document_number']}")
            if data.get("document_date"):
                print(f"   Дата: {data['document_date']}")
            if data.get("parties"):
                print(f"   Стороны ({len(data['parties'])}):")
                for party in data["parties"][:3]:  # Показываем до 3 сторон
                    role = party.get("role", "")
                    name = party.get("name", "")
                    print(f"      • {role}: {name}")
                if len(data["parties"]) > 3:
                    print(f"      ... и ещё {len(data['parties']) - 3}")
            if data.get("summary"):
                summary = data["summary"][:150] + "..." if len(data["summary"]) > 150 else data["summary"]
                print(f"   Содержание: {summary}")
            if data.get("key_terms"):
                print(f"   Ключевые условия: {', '.join(data['key_terms'][:3])}")
        else:
            print(f"📑 {doc['category'].upper()} (страницы {doc['pages']})")


async def process_multiple_files(file_paths: list[Path]) -> None:
    """Обработка нескольких файлов с дедупликацией."""
    file_ids = []
    for path in file_paths:
        try:
            file_id = await upload_file(path)
            file_ids.append(file_id)
        except FileFormatError:
            print(f"⏭️ Пропускаем файл с неподдерживаемым форматом: {path.name}")
            continue

    if not file_ids:
        print("\n❌ Нет файлов для обработки")
        return

    print(f"\n🔄 Пакетная обработка {len(file_ids)} файлов...\n")

    handler = batch_workflow.run(start_event=BatchFileEvent(file_ids=file_ids))

    async for event in handler.stream_events():
        if isinstance(event, Status):
            icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}.get(event.level, "")
            print(f"{icon} {event.message}")

    result = await handler

    if not result:
        print("\n⚠️ Не найдено уникальных документов")
        return

    print(f"\n✅ Готово! Обработано {len(result)} уникальных документов")

    for doc in result:
        print(f"\n{'='*50}")
        if doc.get("extracted_data") and doc["extracted_data"].get("data"):
            data = doc["extracted_data"]["data"]
            doc_type = data.get("document_type", doc["category"])
            print(f"📑 {doc_type}")
            print(f"   Файл: {doc['source_file']} (стр. {doc['pages']})")
            if data.get("document_title"):
                print(f"   Название: {data['document_title']}")
            if data.get("document_date"):
                print(f"   Дата: {data['document_date']}")
            if data.get("parties"):
                print(f"   Стороны: {len(data['parties'])}")
            if data.get("summary"):
                summary = data["summary"][:100] + "..." if len(data["summary"]) > 100 else data["summary"]
                print(f"   Содержание: {summary}")
        else:
            print(f"📑 {doc['category'].upper()}")
            print(f"   Файл: {doc['source_file']} (стр. {doc['pages']})")


async def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        print("\n❌ Укажите путь к файлу(ам)")
        print("\nПример:")
        print('  uv run python run_local.py "data/Отсканированный документ 6.pdf"')
        sys.exit(1)

    file_paths = [Path(p) for p in sys.argv[1:]]

    # Проверка существования файлов
    missing = [p for p in file_paths if not p.exists()]
    if missing:
        for path in missing:
            print(f"❌ Файл не найден: {path}")
        sys.exit(1)

    print("=" * 50)
    print("🏛️  ОБРАБОТКА ЮРИДИЧЕСКИХ ДОКУМЕНТОВ")
    print("=" * 50)

    try:
        if len(file_paths) == 1:
            await process_single_file(file_paths[0])
        else:
            await process_multiple_files(file_paths)
    except FileFormatError as e:
        print(f"\n❌ {e}")
        sys.exit(1)
    except Exception as e:
        error_msg = str(e).lower()
        print(f"\n❌ Ошибка при обработке: {e}")

        if "timeout" in error_msg:
            print("\n💡 Совет: Таймаут при загрузке. Попробуйте:")
            print("  • Загрузить файлы меньшего размера")
            print("  • Проверить скорость интернета")
            print("  • Повторить попытку позже")
        elif "api" in error_msg or "key" in error_msg or "401" in error_msg:
            print("\n💡 Совет: Проблема с API ключом. Проверьте:")
            print("  • Правильность ключа в файле .env")
            print("  • Активность ключа на cloud.llamaindex.ai")
        elif "404" in error_msg:
            print("\n💡 Совет: Ресурс не найден. Проверьте:")
            print("  • Файл успешно загружен")
            print("  • Правильность file_id")
        else:
            print("\nПроверьте:")
            print("  • Правильность API ключа")
            print("  • Подключение к интернету")
            print("  • Формат файла")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
