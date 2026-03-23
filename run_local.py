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
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from extraction_review.clients import get_llama_cloud_client
from extraction_review.process_file import (
    BatchFileEvent,
    FileEvent,
    SegmentProcessedEvent,
    Status,
    batch_workflow,
    workflow,
)


async def upload_file(file_path: Path) -> str:
    """Загружает файл в LlamaCloud и возвращает file_id."""
    client = get_llama_cloud_client()

    print(f"📤 Загрузка: {file_path.name}")

    with open(file_path, "rb") as f:
        file_obj = await client.files.create(
            file=f,
            purpose="split",
            external_file_id=file_path.name,
        )

    print(f"✅ Загружен: {file_obj.id}")
    return file_obj.id


async def process_single_file(file_path: Path) -> None:
    """Обработка одного файла."""
    file_id = await upload_file(file_path)

    print(f"\n🔄 Обработка документа...\n")

    handler = workflow.run(start_event=FileEvent(file_id=file_id))

    # Получаем статусы в реальном времени
    async for event in handler.stream_events():
        if isinstance(event, Status):
            icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}.get(event.level, "")
            print(f"{icon} {event.message}")
        elif isinstance(event, SegmentProcessedEvent):
            print(f"📄 Сегмент {event.segment_index + 1}: {event.category} (стр. {event.pages})")

    result = await handler
    print(f"\n✅ Готово! Обработано {len(result)} документов")

    # Вывод результатов
    for doc in result:
        print(f"\n{'='*50}")
        print(f"📑 {doc['category'].upper()} (страницы {doc['pages']})")
        if doc.get("extracted_data") and doc["extracted_data"].get("data"):
            data = doc["extracted_data"]["data"]
            if data.get("document_title"):
                print(f"   Название: {data['document_title']}")
            if data.get("document_date"):
                print(f"   Дата: {data['document_date']}")
            if data.get("parties"):
                print(f"   Стороны: {len(data['parties'])} участников")


async def process_multiple_files(file_paths: list[Path]) -> None:
    """Обработка нескольких файлов с дедупликацией."""
    file_ids = []
    for path in file_paths:
        file_id = await upload_file(path)
        file_ids.append(file_id)

    print(f"\n🔄 Пакетная обработка {len(file_ids)} файлов...\n")

    handler = batch_workflow.run(start_event=BatchFileEvent(file_ids=file_ids))

    async for event in handler.stream_events():
        if isinstance(event, Status):
            icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}.get(event.level, "")
            print(f"{icon} {event.message}")

    result = await handler
    print(f"\n✅ Готово! Обработано {len(result)} уникальных документов")

    for doc in result:
        print(f"\n{'='*50}")
        print(f"📑 {doc['category'].upper()}")
        print(f"   Файл: {doc['source_file']} (стр. {doc['pages']})")
        print(f"   Хеш: {doc['content_hash']}")


async def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        print("\n❌ Укажите путь к файлу(ам)")
        print("\nПример:")
        print("  python run_local.py data/Отсканированный\\ документ\\ 6.pdf")
        sys.exit(1)

    file_paths = [Path(p) for p in sys.argv[1:]]

    # Проверка существования файлов
    for path in file_paths:
        if not path.exists():
            print(f"❌ Файл не найден: {path}")
            sys.exit(1)

    print("=" * 50)
    print("🏛️  ОБРАБОТКА ЮРИДИЧЕСКИХ ДОКУМЕНТОВ")
    print("=" * 50)

    if len(file_paths) == 1:
        await process_single_file(file_paths[0])
    else:
        await process_multiple_files(file_paths)


if __name__ == "__main__":
    asyncio.run(main())
