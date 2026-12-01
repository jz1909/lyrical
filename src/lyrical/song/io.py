from model import SongDocument

def load(path:Path) -> SongDocument:

    with open(path, "r", encoding="utf-8") as file:

        data = json.load(file)

        if data.get("schema_version") != 1:
            raise ValueError("Schema version misalignment")

        return SognDocument.model_validate_json(text)


def save(doc: SongDocument, path: Path) -> None:
    
    text = doc.model_dump_json(ensure_ascii=False)
    Path(path).write_text(text, encoding='utf-8')






