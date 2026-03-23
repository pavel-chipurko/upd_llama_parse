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


class FileEvent(StartEvent):
    """Input event with uploaded file for processing."""

    file_id: str
    file_hash: str | None = None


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
        file_metadata = files.items[0]
        filename = file_metadata.name

        ctx.write_event_to_stream(
            Status(level="info", message=f"Analyzing document structure: {filename}")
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

        async with ctx.store.edit_state() as state:
            state.processed_segments = processed_results

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Completed processing {len(processed_results)} legal document sections",
            )
        )

        return StopEvent(result=processed_results)


workflow = ProcessFileWorkflow(timeout=None)
