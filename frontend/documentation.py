"""Read only published documentation; never expose arbitrary repository files."""
from pathlib import Path
import re

READING_ORDER = (
    'README.md', 'setup.md', 'docs/guide/quickstart.md',
    'docs/guide/architecture.md', 'docs/guide/configuration.md',
    'docs/guide/api.md', 'docs/guide/operations.md', 'docs/repository-audit.md',
)


def document_title(path: Path) -> str:
    match = re.search(r'^# (.+)$', path.read_text(encoding='utf-8'), re.MULTILINE)
    return match.group(1).strip() if match else path.stem.replace('_', ' ')


def document_files(root: Path) -> dict[str, Path]:
    root = root.resolve()
    candidates = [root / "README.md", root / "setup.md"]
    for directory in ("docs", "docker", "tools/clamav"):
        candidates.extend((root / directory).rglob("*.md"))
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(candidates, key=lambda item: (
            READING_ORDER.index(item.relative_to(root).as_posix())
            if item.relative_to(root).as_posix() in READING_ORDER else len(READING_ORDER),
            item.as_posix(),
        ))
        if path.is_file() and path.resolve() == path
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def render_document(source: str) -> str:
    from markdown_it import MarkdownIt
    # Disable raw HTML so documentation cannot execute scripts in the app origin.
    source = re.sub(r'\A---\r?\n.*?\r?\n---\r?\n', '', source, count=1, flags=re.DOTALL)
    source = re.sub(r'</?(?:details|summary)>', '', source)
    return MarkdownIt("commonmark", {"html": False}).enable("table").render(source)
