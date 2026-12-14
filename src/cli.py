"""Rich CLI for running document digitization workflows, inspecting DB, and serving API."""

from __future__ import annotations

import json
from pathlib import Path

import click
import uvicorn
from rich.console import Console
from rich.table import Table

from src.ocr.preprocess import SUPPORTED_EXTENSIONS
from src.runtime import build_pipeline

console = Console()


@click.group()
def cli() -> None:
    """Agentic Document Digitization CLI."""


@cli.command()
@click.argument("target", type=click.Path(exists=True, path_type=Path))
@click.option("--doc-type", default=None, help="Force a specific workflow doc_type.")
def digitize(target: Path, doc_type: str | None) -> None:
    """Digitize a single file or all supported documents inside a directory."""
    ctx = build_pipeline()
    files = (
        [target]
        if target.is_file()
        else sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    )
    if not files:
        console.print(f"[yellow]No supported files found in {target}[/yellow]")
        return

    table = Table(title="Digitization Results")
    table.add_column("File")
    table.add_column("Doc Type")
    table.add_column("Status")
    table.add_column("Confidence")
    table.add_column("DB Target")
    table.add_column("Exported To")

    for file_path in files:
        res = ctx.orchestrator.process_file(file_path, forced_doc_type=doc_type)
        conf = f"{res.extraction.overall_confidence:.2f}" if res.extraction else "0.00"
        db_target = f"{res.db_table}#{res.db_record_id}" if res.db_table else f"documents#{res.document_id}"
        exported = res.exported_files[0] if res.exported_files else "-"
        table.add_row(
            res.file_name,
            res.classification.doc_type,
            res.status.value,
            conf,
            db_target,
            exported,
        )
    console.print(table)


@cli.group()
def workflows() -> None:
    """Inspect or generate document digitization workflows."""


@workflows.command("list")
def list_workflows_cmd() -> None:
    """List all registered YAML workflows."""
    ctx = build_pipeline()
    table = Table(title="Registered Workflows")
    table.add_column("doc_type")
    table.add_column("Display Name")
    table.add_column("Target Table")
    table.add_column("Fields")
    for wf in ctx.registry.list_workflows():
        table.add_row(wf.doc_type, wf.display_name, wf.target_table, str(len(wf.fields)))
    console.print(table)


@workflows.command("create")
@click.option("--name", required=True, help="Snake-case doc_type name (e.g., purchase_order)")
@click.option("--description", required=True, help="What documents this workflow handles")
@click.option("--sample", type=click.Path(exists=True, path_type=Path), default=None)
def create_workflow_cmd(name: str, description: str, sample: Path | None) -> None:
    """Generate and register a new workflow YAML using the WorkflowBuilderAgent."""
    ctx = build_pipeline()
    sample_text = ""
    sample_images = None
    if sample is not None:
        from src.ocr.preprocess import prepare_document

        prep = prepare_document(sample)
        ocr = ctx.ocr_engine.extract(prep)
        sample_text = ocr.full_text
        sample_images = prep.page_images_png or None

    wf = ctx.workflow_builder.build_and_register(
        name=name,
        description=description,
        sample_text=sample_text,
        sample_images_png=sample_images,
    )
    console.print(f"[green]Created workflow '{wf.doc_type}' with {len(wf.fields)} fields.[/green]")


@cli.group()
def db() -> None:
    """Inspect digitized documents and structured records in the database."""


@db.command("list")
@click.option("--type", "doc_type", default=None, help="Filter by workflow doc_type.")
def db_list_cmd(doc_type: str | None) -> None:
    """Show stored documents or domain records."""
    ctx = build_pipeline()
    rows = (
        ctx.repository.list_domain_records(doc_type)
        if doc_type
        else ctx.repository.list_documents()
    )
    console.print_json(json.dumps(rows, default=str))


@cli.command("export")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Output .xlsx file path.")
def export_cmd(out: Path | None) -> None:
    """Sync all digitized documents from the database into an Excel (.xlsx) workbook."""
    ctx = build_pipeline()
    exporter = ctx.excel_exporter
    if out is not None:
        from src.exporters.excel_exporter import ExcelExporter

        exporter = ExcelExporter(out)
    target = exporter.sync_from_repository(ctx.repository)
    console.print(f"[green]Exported Excel workbook to {target}[/green]")


@cli.command("store-excel")
@click.argument("file_path", type=click.Path(exists=True, path_type=Path))
def store_excel_cmd(file_path: Path) -> None:
    """Store any Excel (.xlsx/.xlsm) or CSV file for the Excel Feedback AI."""
    ctx = build_pipeline()
    stored = ctx.excel_store.register_path(file_path)
    console.print(
        f"[green]Stored '{stored.file_name}' as id='{stored.file_id}' "
        f"(sheets: {', '.join(stored.sheets)})[/green]"
    )


@cli.command("ask")
@click.argument("question")
@click.option("--file", "file_id", default=None, help="Stored Excel file_id or filename.")
@click.option("--sheet", "sheet_name", default=None, help="Optional sheet name to focus on.")
def ask_cmd(question: str, file_id: str | None, sheet_name: str | None) -> None:
    """Ask the Excel Feedback AI any question about your stored Excel workbook."""
    ctx = build_pipeline()
    res = ctx.excel_ai.ask(question, file_id=file_id, sheet_name=sheet_name)
    console.print(f"[bold cyan]Workbook:[/bold cyan] {res.file_name} ({', '.join(res.referenced_sheets)})")
    console.print(f"\n[bold]Answer:[/bold]\n{res.answer}")
    if res.feedback_points:
        console.print("\n[bold green]Feedback & Recommendations:[/bold green]")
        for pt in res.feedback_points:
            console.print(f"  - {pt}")
    if res.metrics:
        console.print("\n[bold]Metrics:[/bold]")
        console.print_json(json.dumps(res.metrics, default=str))


@cli.command("chat")
@click.option("--file", "file_id", default=None, help="Stored Excel file_id or filename.")
def chat_cmd(file_id: str | None) -> None:
    """Start an interactive multi-turn Q&A session with your stored Excel file."""
    from src.models import ExcelChatMessage

    ctx = build_pipeline()
    stored = ctx.excel_store.resolve_file(file_id)
    console.print(
        f"[bold cyan]Excel Feedback AI Chat[/bold cyan] — loaded '{stored.file_name}' "
        f"(sheets: {', '.join(stored.sheets)}). Type 'exit' to quit."
    )
    history: list[ExcelChatMessage] = []
    while True:
        question = click.prompt("\nYou", prompt_suffix="> ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        res = ctx.excel_ai.ask(question, file_id=stored.file_id, history=history)
        console.print(f"\n[bold green]AI:[/bold green] {res.answer}")
        for pt in res.feedback_points:
            console.print(f"  • {pt}")
        history.append(ExcelChatMessage(role="user", content=question))
        history.append(ExcelChatMessage(role="assistant", content=res.answer))


@cli.command()
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8000, type=int)
def serve(host: str, port: int) -> None:
    """Start the FastAPI REST server."""
    uvicorn.run("src.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
