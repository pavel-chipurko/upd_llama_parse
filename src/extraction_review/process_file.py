import hashlib
import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from llama_cloud.types.beta.split_category_param import SplitCategoryParam
from llama_cloud.types.extraction.extract_config_param import ExtractConfigParam
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import (
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    ParseConfig,
    SplitConfig,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)

# Supported file formats with Russian descriptions
SUPPORTED_FORMATS = {
    # Documents
    ".pdf": "PDF документы",
    ".doc": "Microsoft Word (старый формат)",
    ".docx": "Microsoft Word",
    ".rtf": "Rich Text Format",
    ".odt": "OpenDocument Text",
    ".txt": "Текстовые файлы",
    # Images
    ".jpg": "Изображения JPEG",
    ".jpeg": "Изображения JPEG",
    ".png": "Изображения PNG",
    ".tiff": "Изображения TIFF",
    ".tif": "Изображения TIFF",
    ".bmp": "Изображения BMP",
    ".gif": "Изображения GIF",
    ".webp": "Изображения WebP",
    # Spreadsheets
    ".xlsx": "Microsoft Excel",
    ".xls": "Microsoft Excel (старый формат)",
    ".csv": "CSV таблицы",
    # Presentations
    ".pptx": "Microsoft PowerPoint",
    ".ppt": "Microsoft PowerPoint (старый формат)",
    # Web
    ".html": "HTML страницы",
    ".htm": "HTML страницы",
    # Other
    ".md": "Markdown",
    ".json": "JSON файлы",
    ".xml": "XML файлы",
}


class FileFormatError(Exception):
    """Error for unsupported file formats."""

    def __init__(self, filename: str, extension: str):
        self.filename = filename
        self.extension = extension
        supported_list = ", ".join(sorted(SUPPORTED_FORMATS.keys()))
        super().__init__(
            f"Формат файла '{extension}' не поддерживается.\n"
            f"Файл: {filename}\n"
            f"Поддерживаемые форматы: {supported_list}"
        )


def validate_file_format(filename: str) -> str | None:
    """
    Validate file format and return friendly error message if unsupported.
    Returns None if format is supported.
    """
    if not filename:
        return "Имя файла не указано"

    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if not ext:
        return f"Файл '{filename}' не имеет расширения. Укажите формат файла."

    if ext not in SUPPORTED_FORMATS:
        supported = "\n".join(
            f"  • {ext}: {desc}" for ext, desc in sorted(SUPPORTED_FORMATS.items())
        )
        return (
            f"❌ Формат '{ext}' не поддерживается\n"
            f"Файл: {filename}\n\n"
            f"✅ Поддерживаемые форматы:\n{supported}"
        )

    return None


def get_format_description(filename: str) -> str:
    """Get human-readable format description for a file."""
    if not filename or "." not in filename:
        return "Неизвестный формат"
    ext = "." + filename.rsplit(".", 1)[-1].lower()
    return SUPPORTED_FORMATS.get(ext, f"Формат {ext}")


def compute_content_hash(text: str) -> str:
    """Compute hash of text content for duplicate detection."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def compute_document_fingerprint(extracted_data: dict[str, Any]) -> str:
    """
    Создаёт fingerprint документа для объединения разрозненных страниц.
    Документы с одинаковым fingerprint считаются частями одного документа.
    """
    if not extracted_data:
        return ""

    parts = []

    # Номер документа — главный идентификатор
    doc_num = extracted_data.get("document_number", "")
    if doc_num:
        parts.append(f"num:{doc_num.strip().lower()}")

    # Дата документа
    doc_date = extracted_data.get("document_date", "")
    if doc_date:
        parts.append(f"date:{doc_date.strip()}")

    # Стороны документа (сортируем для стабильности)
    parties = extracted_data.get("parties", [])
    if parties:
        party_names = sorted(
            p.get("name", "").strip().lower()
            for p in parties
            if p.get("name")
        )
        if party_names:
            parts.append(f"parties:{','.join(party_names[:3])}")

    return "|".join(parts) if parts else ""


def merge_related_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Объединяет сегменты, которые относятся к одному документу,
    даже если их страницы идут не подряд.
    """
    if not segments:
        return segments

    # Группируем по fingerprint
    fingerprint_groups: dict[str, list[dict[str, Any]]] = {}

    for seg in segments:
        extracted = seg.get("extracted_data", {}).get("data", {})
        fp = compute_document_fingerprint(extracted)

        # Пустой fingerprint = уникальный документ
        if not fp:
            fp = f"unique_{seg.get('segment_index', id(seg))}"

        if fp not in fingerprint_groups:
            fingerprint_groups[fp] = []
        fingerprint_groups[fp].append(seg)

    # Объединяем группы
    merged = []
    for fp, group in fingerprint_groups.items():
        if len(group) == 1:
            merged.append(group[0])
        else:
            # Объединяем несколько сегментов в один
            merged_segment = merge_segment_group(group)
            merged.append(merged_segment)

    # Сортируем по первой странице
    merged.sort(key=lambda s: min(s.get("pages", [0])))

    return merged


def merge_segment_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Объединяет группу сегментов в один документ."""
    # Собираем все страницы и сортируем
    all_pages = []
    all_markdown = []

    for seg in group:
        all_pages.extend(seg.get("pages", []))
        if seg.get("markdown_content"):
            all_markdown.append(seg["markdown_content"])

    all_pages = sorted(set(all_pages))

    # Берём извлечённые данные из первого сегмента (обычно самого полного)
    # Можно улучшить: объединять данные из всех сегментов
    first_seg = group[0]
    extracted_data = first_seg.get("extracted_data")

    return {
        "segment_index": first_seg.get("segment_index", 0),
        "category": first_seg.get("category", ""),
        "pages": all_pages,
        "markdown_content": "\n\n---\n\n".join(all_markdown),
        "extracted_data": extracted_data,
        "merged_from": len(group),  # Показывает, что это объединённый сегмент
    }


class FileEvent(StartEvent):
    """Input event with uploaded file for processing."""

    file_id: str
    file_hash: str | None = None


class BatchFileEvent(StartEvent):
    """Input event for processing multiple files with merge/dedup support."""

    file_ids: list[str]


class Status(Event):
    """Status updates streamed to the client."""

    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    """Triggered after split job is created."""

    pass


class SegmentProcessedEvent(Event):
    """Event with processed segment data."""

    segment_index: int
    category: str
    pages: list[int]
    markdown_content: str
    extracted_data: dict[str, Any] | None = None


class ProcessingState(BaseModel):
    """State for document processing workflow."""

    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[dict[str, Any]] = []
    processed_segments: list[dict[str, Any]] = []


class ProcessFileWorkflow(Workflow):
    """Process legal documents: split by context, extract text, and save structured data."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Document Splitting",
                description="Categories for splitting documents by legal document type",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Analyze document and split into logical sections by legal category."""
        file_id = event.file_id
        logger.info(f"Processing file {file_id}")

        # Get file metadata
        files = await llama_cloud_client.files.query(filter=Filter(file_ids=[file_id]))
        if not files.items:
            error_msg = f"❌ Файл не найден в LlamaCloud: {file_id}"
            ctx.write_event_to_stream(Status(level="error", message=error_msg))
            raise ValueError(error_msg)

        file_metadata = files.items[0]
        filename = file_metadata.name

        # Validate file format
        format_error = validate_file_format(filename)
        if format_error:
            ctx.write_event_to_stream(Status(level="error", message=format_error))
            raise FileFormatError(filename, filename.rsplit(".", 1)[-1] if "." in filename else "")

        format_desc = get_format_description(filename)
        ctx.write_event_to_stream(
            Status(level="info", message=f"📄 Обработка: {filename} ({format_desc})")
        )

        # Convert categories to API format
        categories = [
            SplitCategoryParam(name=cat.name, description=cat.description)
            for cat in split_config.categories
        ]

        # Start split job to categorize pages
        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
            splitting_strategy=split_config.settings.splitting_strategy.model_dump(),
            project_id=project_id,
        )

        file_hash = event.file_hash or file_metadata.external_file_id

        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.filename = filename
            state.file_hash = file_hash
            state.split_job_id = split_job.id

        return SplitJobStartedEvent()

    @step()
    async def process_segments(
        self,
        event: SplitJobStartedEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        parse_config: Annotated[
            ParseConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="parse",
                label="Text Parsing",
                description="Settings for extracting text from documents",
            ),
        ],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Data Extraction",
                description="Schema and settings for extracting structured legal data",
            ),
        ],
    ) -> StopEvent:
        """Parse each segment, extract structured data, and save results."""
        state = await ctx.store.get_state()

        # Wait for split job to complete
        completed_split = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        segments = completed_split.result.segments if completed_split.result else []

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Found {len(segments)} document sections to process",
            )
        )

        processed_results = []

        for idx, segment in enumerate(segments):
            category = segment.category
            pages = segment.pages  # 1-indexed page numbers

            # Skip uncategorized or empty segments
            if category == "uncategorized" or not pages:
                logger.info(f"Skipping segment: {category} (pages: {pages})")
                continue

            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Processing {category} (pages {pages[0]}-{pages[-1]})",
                )
            )

            # Parse segment pages to extract text
            page_range = ",".join(str(p) for p in pages)

            parse_job = await llama_cloud_client.parsing.create(
                file_id=state.file_id,
                tier=parse_config.settings.tier,
                version=parse_config.settings.version,
                page_ranges={"target_pages": page_range},
                project_id=project_id,
            )

            await llama_cloud_client.parsing.wait_for_completion(parse_job.id)

            parse_result = await llama_cloud_client.parsing.get(
                parse_job.id,
                expand=["markdown"],
            )

            # Combine markdown from all pages
            markdown_content = ""
            if parse_result.markdown:
                markdown_content = "\n\n".join(
                    page.markdown
                    for page in parse_result.markdown.pages
                    if hasattr(page, "markdown") and page.markdown
                )

            # Extract structured data from segment
            extract_job = await llama_cloud_client.extraction.run(
                config=ExtractConfigParam(
                    **extract_config.settings.model_dump(),
                    page_range=page_range,
                ),
                data_schema=extract_config.json_schema,
                file_id=state.file_id,
                project_id=project_id,
            )

            await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

            extract_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extract_result.run_id
            )

            # Create ExtractedData with validation
            extracted_data = None
            schema_class = get_extraction_schema(
                extract_config.json_schema,
                discriminator_field="document_category",
                discriminator_value=category,
            )

            try:
                extracted_data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=f"{state.filename}_segment_{idx}_{category}",
                    file_id=state.file_id,
                    file_hash=f"{state.file_hash}_{idx}" if state.file_hash else None,
                )
            except InvalidExtractionData as e:
                logger.warning(f"Extraction validation failed for segment {idx}: {e}")
                extracted_data = e.invalid_item

            segment_result = {
                "segment_index": idx,
                "category": category,
                "pages": pages,
                "markdown_content": markdown_content,
                "extracted_data": (
                    extracted_data.model_dump() if extracted_data else None
                ),
            }

            processed_results.append(segment_result)

            # Stream segment result to client
            ctx.write_event_to_stream(
                SegmentProcessedEvent(
                    segment_index=idx,
                    category=category,
                    pages=pages,
                    markdown_content=markdown_content,
                    extracted_data=(
                        extracted_data.model_dump() if extracted_data else None
                    ),
                )
            )

            # Save each segment's extracted data
            if extracted_data:
                data_dict = extracted_data.model_dump()
                await llama_cloud_client.beta.agent_data.agent_data(
                    data=data_dict,
                    deployment_name=agent_name or "_public",
                    collection=EXTRACTED_DATA_COLLECTION,
                )

        # Объединяем разрозненные страницы одного документа
        merged_results = merge_related_segments(processed_results)

        merged_count = sum(1 for r in merged_results if r.get("merged_from", 1) > 1)
        if merged_count > 0:
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"🔗 Объединено {merged_count} документов из разрозненных страниц",
                )
            )

        async with ctx.store.edit_state() as state:
            state.processed_segments = merged_results

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Completed processing {len(merged_results)} legal document sections",
            )
        )

        return StopEvent(result=merged_results)


class BatchProcessingState(BaseModel):
    """State for batch document processing."""

    file_ids: list[str] = []
    file_metadata: dict[str, dict[str, Any]] = {}
    all_segments: list[dict[str, Any]] = []
    content_hashes: dict[str, str] = {}  # hash -> segment_id for dedup
    merged_documents: list[dict[str, Any]] = []


class BatchSplitCompleteEvent(Event):
    """Triggered after all files are split."""

    pass


class BatchProcessWorkflow(Workflow):
    """Process multiple legal documents with duplicate detection and merging."""

    @step()
    async def split_all_files(
        self,
        event: BatchFileEvent,
        ctx: Context[BatchProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Document Splitting",
                description="Categories for splitting documents by legal document type",
            ),
        ],
    ) -> BatchSplitCompleteEvent:
        """Split all input files into segments."""
        file_ids = event.file_ids
        logger.info(f"Batch processing {len(file_ids)} files")

        ctx.write_event_to_stream(
            Status(level="info", message=f"Анализ {len(file_ids)} файлов...")
        )

        categories = [
            SplitCategoryParam(name=cat.name, description=cat.description)
            for cat in split_config.categories
        ]

        all_segments = []
        file_metadata = {}

        for file_id in file_ids:
            # Get file metadata
            files = await llama_cloud_client.files.query(
                filter=Filter(file_ids=[file_id])
            )
            if not files.items:
                ctx.write_event_to_stream(
                    Status(level="error", message=f"❌ Файл не найден: {file_id}")
                )
                continue

            metadata = files.items[0]
            filename = metadata.name

            # Validate file format
            format_error = validate_file_format(filename)
            if format_error:
                ctx.write_event_to_stream(Status(level="error", message=format_error))
                continue  # Skip unsupported files in batch mode

            file_metadata[file_id] = {
                "name": filename,
                "external_id": metadata.external_file_id,
            }

            format_desc = get_format_description(filename)
            ctx.write_event_to_stream(
                Status(level="info", message=f"📄 Разделение: {filename} ({format_desc})")
            )

            # Split file
            split_job = await llama_cloud_client.beta.split.create(
                categories=categories,
                document_input={"type": "file_id", "value": file_id},
                splitting_strategy=split_config.settings.splitting_strategy.model_dump(),
                project_id=project_id,
            )

            completed = await llama_cloud_client.beta.split.wait_for_completion(
                split_job.id, polling_interval=1.0
            )

            segments = completed.result.segments if completed.result else []
            for seg in segments:
                if seg.category != "uncategorized" and seg.pages:
                    all_segments.append(
                        {
                            "file_id": file_id,
                            "filename": metadata.name,
                            "category": seg.category,
                            "pages": seg.pages,
                        }
                    )

        async with ctx.store.edit_state() as state:
            state.file_ids = file_ids
            state.file_metadata = file_metadata
            state.all_segments = all_segments

        if not file_metadata:
            ctx.write_event_to_stream(
                Status(
                    level="error",
                    message="❌ Ни один файл не прошёл валидацию формата. Проверьте форматы файлов.",
                )
            )
        elif not all_segments:
            ctx.write_event_to_stream(
                Status(
                    level="warning",
                    message="⚠️ Документы загружены, но не найдено разделов для обработки.",
                )
            )
        else:
            processed_count = len(file_metadata)
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"✅ Найдено {len(all_segments)} документов в {processed_count} файлах",
                )
            )

        return BatchSplitCompleteEvent()

    @step()
    async def process_and_deduplicate(
        self,
        event: BatchSplitCompleteEvent,
        ctx: Context[BatchProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        parse_config: Annotated[
            ParseConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="parse",
                label="Text Parsing",
                description="Settings for extracting text from documents",
            ),
        ],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Data Extraction",
                description="Schema and settings for extracting structured legal data",
            ),
        ],
    ) -> StopEvent:
        """Process segments with duplicate detection."""
        state = await ctx.store.get_state()
        segments = state.all_segments

        content_hashes: dict[str, dict[str, Any]] = {}
        merged_documents = []
        duplicates_found = 0

        for idx, segment in enumerate(segments):
            file_id = segment["file_id"]
            filename = segment["filename"]
            category = segment["category"]
            pages = segment["pages"]

            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Обработка {category} из {filename} (стр. {pages[0]}-{pages[-1]})",
                )
            )

            # Parse segment
            page_range = ",".join(str(p) for p in pages)
            parse_job = await llama_cloud_client.parsing.create(
                file_id=file_id,
                tier=parse_config.settings.tier,
                version=parse_config.settings.version,
                page_ranges={"target_pages": page_range},
                project_id=project_id,
            )

            await llama_cloud_client.parsing.wait_for_completion(parse_job.id)
            parse_result = await llama_cloud_client.parsing.get(
                parse_job.id, expand=["markdown"]
            )

            markdown_content = ""
            if parse_result.markdown:
                markdown_content = "\n\n".join(
                    page.markdown
                    for page in parse_result.markdown.pages
                    if hasattr(page, "markdown") and page.markdown
                )

            # Check for duplicates using content hash
            content_hash = compute_content_hash(markdown_content)

            if content_hash in content_hashes:
                duplicates_found += 1
                existing = content_hashes[content_hash]
                ctx.write_event_to_stream(
                    Status(
                        level="warning",
                        message=f"Дубликат: {filename} стр.{pages[0]} = {existing['source_file']} стр.{existing['pages'][0]}",
                    )
                )
                continue

            # Extract structured data
            extract_job = await llama_cloud_client.extraction.run(
                config=ExtractConfigParam(
                    **extract_config.settings.model_dump(),
                    page_range=page_range,
                ),
                data_schema=extract_config.json_schema,
                file_id=file_id,
                project_id=project_id,
            )

            await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)
            extract_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extract_result.run_id
            )

            schema_class = get_extraction_schema(
                extract_config.json_schema,
                discriminator_field="document_category",
                discriminator_value=category,
            )

            extracted_data = None
            try:
                extracted_data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=f"{filename}_seg{idx}_{category}",
                    file_id=file_id,
                    file_hash=content_hash,
                )
            except InvalidExtractionData as e:
                logger.warning(f"Validation failed for segment {idx}: {e}")
                extracted_data = e.invalid_item

            document = {
                "segment_index": idx,
                "source_file": filename,
                "source_file_id": file_id,
                "category": category,
                "pages": pages,
                "content_hash": content_hash,
                "markdown_content": markdown_content,
                "extracted_data": (
                    extracted_data.model_dump() if extracted_data else None
                ),
            }

            content_hashes[content_hash] = document
            merged_documents.append(document)

            # Save to agent data
            if extracted_data:
                await llama_cloud_client.beta.agent_data.agent_data(
                    data=extracted_data.model_dump(),
                    deployment_name=agent_name or "_public",
                    collection=EXTRACTED_DATA_COLLECTION,
                )

            ctx.write_event_to_stream(
                SegmentProcessedEvent(
                    segment_index=idx,
                    category=category,
                    pages=pages,
                    markdown_content=markdown_content,
                    extracted_data=(
                        extracted_data.model_dump() if extracted_data else None
                    ),
                )
            )

        async with ctx.store.edit_state() as state:
            state.merged_documents = merged_documents

        summary = f"Обработано {len(merged_documents)} уникальных документов"
        if duplicates_found > 0:
            summary += f", удалено {duplicates_found} дубликатов"

        ctx.write_event_to_stream(Status(level="info", message=summary))

        return StopEvent(result=merged_documents)


workflow = ProcessFileWorkflow(timeout=None)
batch_workflow = BatchProcessWorkflow(timeout=None)
