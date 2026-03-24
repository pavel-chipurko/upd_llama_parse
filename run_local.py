#!/usr/bin/env python3
"""
Обработка юридических документов с выводом в PDF.

Использование:
    # Один PDF (с автоматическим разделением на документы):
    python run_local.py document.pdf

    # БЕЗ разделения (один документ целиком):
    python run_local.py --no-split scan1.jpg scan2.jpg scan3.jpg

    # Несколько изображений (будут склеены в один PDF):
    python run_local.py scan1.jpg scan2.jpg scan3.jpg

    # Несколько PDF (каждый в свою папку):
    python run_local.py doc1.pdf doc2.pdf
"""

import asyncio
import builtins
import json
import os
import sys
import uuid
from pathlib import Path

# --- ХАК ДЛЯ WINDOWS: Принудительный UTF-8 ---
# Решает проблемы с кириллицей в именах файлов и путях
_original_open = builtins.open


def _patched_open(*args, **kwargs):
    if "encoding" not in kwargs and (len(args) < 2 or "b" not in args[1]):
        kwargs["encoding"] = "utf-8"
    return _original_open(*args, **kwargs)


builtins.open = _patched_open

import fitz  # PyMuPDF
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

# --- Конфигурация ---
# Измените путь на нужную папку для сохранения результатов
OUTPUT_DIR = Path(r"C:\Users\USER\Documents\test_pdf") if sys.platform == "win32" else Path("output")

# Проверка API ключа
if not os.getenv("LLAMA_CLOUD_API_KEY"):
    print("❌ Ошибка: API ключ не найден!")
    print()
    print("Создайте файл .env с содержимым:")
    print("  LLAMA_CLOUD_API_KEY=llx-ваш-ключ")
    sys.exit(1)

from extraction_review.clients import get_llama_cloud_client
from extraction_review.process_file import (
    FileEvent,
    FileFormatError,
    SegmentProcessedEvent,
    Status,
    validate_file_format,
    workflow,
)


def extract_pdf_pages(source_pdf: Path, pages: list[int], output_path: Path) -> bool:
    """Вырезает указанные страницы из PDF и сохраняет в новый файл."""
    try:
        src = fitz.open(source_pdf)
        new_doc = fitz.open()

        # LlamaParse возвращает 1-indexed страницы, fitz использует 0-indexed
        for p in pages:
            if 1 <= p <= len(src):
                new_doc.insert_pdf(src, from_page=p - 1, to_page=p - 1)

        new_doc.save(output_path)
        new_doc.close()
        src.close()
        return True
    except Exception as e:
        print(f"❌ Ошибка при нарезке страниц: {e}")
        return False


def copy_pdf(source_pdf: Path, output_path: Path) -> bool:
    """Копирует PDF целиком."""
    try:
        src = fitz.open(source_pdf)
        src.save(output_path)
        src.close()
        return True
    except Exception as e:
        print(f"❌ Ошибка при копировании PDF: {e}")
        return False


def merge_images_to_pdf(image_paths: list[Path], output_path: Path) -> Path:
    """Склеивает изображения в один PDF."""
    images = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        images.append(img)

    images[0].save(output_path, save_all=True, append_images=images[1:])
    print(f"✅ Склеено {len(images)} изображений → {output_path.name}")
    return output_path


def sanitize_filename(name: str, max_length: int = 50) -> str:
    """Очищает строку для использования в имени файла."""
    clean = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-"))
    clean = clean.strip().replace(" ", "_")
    return clean[:max_length] if clean else "document"


async def upload_file(file_path: Path, max_retries: int = 3) -> str:
    """Загружает файл в LlamaCloud."""
    format_error = validate_file_format(file_path.name)
    if format_error:
        print(f"\n{format_error}")
        raise FileFormatError(file_path.name, file_path.suffix)

    client = get_llama_cloud_client()
    unique_id = uuid.uuid4().hex[:6]
    safe_external_id = f"{file_path.stem}_{unique_id}{file_path.suffix}"

    file_size_mb = file_path.stat().st_size / (1024 * 1024)
    print(f"📤 Загрузка: {file_path.name} ({file_size_mb:.1f} MB)")

    for attempt in range(max_retries):
        try:
            with open(file_path, "rb") as f:
                file_obj = await client.files.create(
                    file=f,
                    purpose="split",
                    external_file_id=safe_external_id,
                )
            print(f"✅ Загружен: {file_obj.id}")
            return file_obj.id
        except Exception as e:
            if "timeout" in str(e).lower() and attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"⏳ Таймаут, повтор через {wait_time} сек...")
                await asyncio.sleep(wait_time)
            else:
                raise

    raise RuntimeError(f"Не удалось загрузить файл после {max_retries} попыток")


async def process_without_split(source_pdf: Path, output_dir: Path) -> None:
    """Обрабатывает PDF как ОДИН документ без разделения."""
    file_id = await upload_file(source_pdf)
    client = get_llama_cloud_client()

    print("\n🔄 Извлечение данных (без разделения)...\n")

    # Парсим весь документ
    from extraction_review.clients import project_id

    parse_job = await client.parsing.create(
        file_id=file_id,
        tier="agentic",
        version="latest",
        project_id=project_id,
    )

    await client.parsing.wait_for_completion(parse_job.id)
    parse_result = await client.parsing.get(parse_job.id, expand=["markdown"])

    # Получаем количество страниц
    total_pages = len(parse_result.markdown.pages) if parse_result.markdown else 0
    print(f"ℹ️ Документ: {total_pages} страниц")

    # Извлекаем данные из всего документа
    config_path = Path("configs/config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    extract_job = await client.extraction.run(
        config=config["extract"]["settings"],
        data_schema=config["extract"]["json_schema"],
        file_id=file_id,
        project_id=project_id,
    )

    await client.extraction.jobs.wait_for_completion(extract_job.id)
    extract_result = await client.extraction.jobs.get_result(extract_job.id)

    extracted_data = extract_result.data or {}

    # Сохраняем результат
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_type = extracted_data.get("document_type") or extracted_data.get(
        "document_title", "document"
    )
    clean_title = sanitize_filename(doc_type)
    base_name = f"{clean_title}_стр1-{total_pages}"

    print(f"\n💾 Сохранение в: {output_dir.absolute()}")
    print("=" * 50)

    # Копируем PDF
    pdf_path = output_dir / f"{base_name}.pdf"
    if copy_pdf(source_pdf, pdf_path):
        print(f"✅ {pdf_path.name}")

    # Сохраняем JSON
    if extracted_data:
        json_path = output_dir / f"{base_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(extracted_data, f, ensure_ascii=False, indent=2)

        if extracted_data.get("document_type"):
            print(f"   📑 Тип: {extracted_data['document_type']}")
        if extracted_data.get("document_date"):
            print(f"   📅 Дата: {extracted_data['document_date']}")
        if extracted_data.get("parties"):
            print(f"   👥 Стороны: {len(extracted_data['parties'])}")
        if extracted_data.get("summary"):
            summary = extracted_data["summary"][:100]
            print(f"   📝 {summary}...")

    print("=" * 50)
    print(f"🎉 Готово! Документ сохранён в {output_dir}")


async def process_and_split_pdf(source_pdf: Path, output_dir: Path) -> None:
    """Обрабатывает PDF и сохраняет нарезанные документы."""
    file_id = await upload_file(source_pdf)

    print("\n🔄 Анализ документа (с разделением)...\n")

    handler = workflow.run(start_event=FileEvent(file_id=file_id))

    async for event in handler.stream_events():
        if isinstance(event, Status):
            icon = {"info": "ℹ️", "warning": "⚠️", "error": "❌"}.get(event.level, "")
            print(f"{icon} {event.message}")
        elif isinstance(event, SegmentProcessedEvent):
            print(f"📄 Найден: {event.category} (стр. {event.pages})")

    result = await handler

    if not result:
        print("\n⚠️ Документы не найдены")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n💾 Сохранение в: {output_dir.absolute()}")
    print("=" * 50)

    saved_count = 0
    for idx, doc in enumerate(result):
        extracted_data = doc.get("extracted_data", {}).get("data", {})

        doc_type = extracted_data.get("document_type") or extracted_data.get(
            "document_title"
        )
        if not doc_type:
            doc_type = doc.get("category", "document")

        clean_title = sanitize_filename(doc_type)
        pages = doc.get("pages", [])
        pages_str = f"{pages[0]}-{pages[-1]}" if len(pages) > 1 else str(pages[0])

        base_name = f"{idx + 1:02d}_{clean_title}_стр{pages_str}"

        pdf_path = output_dir / f"{base_name}.pdf"
        if extract_pdf_pages(source_pdf, pages, pdf_path):
            merged_from = doc.get("merged_from", 1)
            if merged_from > 1:
                print(f"✅ {pdf_path.name} (🔗 объединено из {merged_from} частей)")
            else:
                print(f"✅ {pdf_path.name}")
            saved_count += 1

        if extracted_data:
            json_path = output_dir / f"{base_name}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(extracted_data, f, ensure_ascii=False, indent=2)

            if extracted_data.get("document_date"):
                print(f"   📅 Дата: {extracted_data['document_date']}")
            if extracted_data.get("parties"):
                print(f"   👥 Стороны: {len(extracted_data['parties'])}")
            if extracted_data.get("summary"):
                summary = extracted_data["summary"][:80]
                print(f"   📝 {summary}...")

    print("=" * 50)
    print(f"🎉 Готово! Сохранено {saved_count} документов в {output_dir}")


async def main() -> None:
    # Парсим аргументы
    args = sys.argv[1:]

    if not args:
        print(__doc__)
        print("❌ Укажите путь к файлу(ам)")
        sys.exit(1)

    # Проверяем флаг --no-split
    no_split = "--no-split" in args
    if no_split:
        args.remove("--no-split")

    if not args:
        print("❌ Укажите путь к файлу(ам) после флага --no-split")
        sys.exit(1)

    file_paths = [Path(p) for p in args]

    for path in file_paths:
        if not path.exists():
            print(f"❌ Файл не найден: {path}")
            sys.exit(1)

    print("=" * 50)
    print("🏛️  ОБРАБОТКА ЮРИДИЧЕСКИХ ДОКУМЕНТОВ")
    if no_split:
        print("📋 Режим: БЕЗ разделения (один документ)")
    else:
        print("📋 Режим: С разделением на документы")
    print("=" * 50)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif", ".webp"}
    temp_pdf = None

    try:
        # Если все файлы — изображения, склеиваем в PDF
        if all(p.suffix.lower() in image_exts for p in file_paths):
            print(f"\n🖼️ Склеиваем {len(file_paths)} изображений...")
            temp_pdf = Path("_temp_merged.pdf")
            merge_images_to_pdf(file_paths, temp_pdf)

            if no_split:
                await process_without_split(temp_pdf, OUTPUT_DIR)
            else:
                await process_and_split_pdf(temp_pdf, OUTPUT_DIR)

        # Если один PDF
        elif len(file_paths) == 1 and file_paths[0].suffix.lower() == ".pdf":
            if no_split:
                await process_without_split(file_paths[0], OUTPUT_DIR)
            else:
                await process_and_split_pdf(file_paths[0], OUTPUT_DIR)

        # Несколько PDF
        else:
            for i, pdf_path in enumerate(file_paths):
                if pdf_path.suffix.lower() == ".pdf":
                    print(f"\n📁 Файл {i + 1}/{len(file_paths)}: {pdf_path.name}")
                    subdir = OUTPUT_DIR / pdf_path.stem
                    if no_split:
                        await process_without_split(pdf_path, subdir)
                    else:
                        await process_and_split_pdf(pdf_path, subdir)

    except FileFormatError as e:
        print(f"\n❌ {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        if "timeout" in str(e).lower():
            print("\n💡 Совет: Попробуйте файл меньшего размера")
        sys.exit(1)
    finally:
        if temp_pdf and temp_pdf.exists():
            temp_pdf.unlink()


if __name__ == "__main__":
    asyncio.run(main())
