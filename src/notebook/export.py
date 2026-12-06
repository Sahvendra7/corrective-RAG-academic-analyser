def export_markdown(notes: list[dict]) -> str:
    sections = []
    for n in notes:
        links = ", ".join(f"[{p}](https://arxiv.org/abs/{p})" for p in n.get("paper_ids", []))
        sections.append(f"## {n['title']}\n\n{n['body']}\n\nPapers: {links}\n")
    return "\n".join(sections)
