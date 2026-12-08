"""Render model output as Markdown, never as executable HTML."""

def render_analysis_markdown(text: str) -> str:
    from markdown_it import MarkdownIt

    return (
        MarkdownIt('commonmark', {'html': False})
        .enable('table')
        .disable('image')
        .render(text)
    )
