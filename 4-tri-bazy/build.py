"""
Сборка трёх баз: каждый файл ложится в базу своего уровня из urovni.txt.

Запускает администратор после изменения документов, правил нарезки или уровней.
Ассистент (app.py) базы только читает и открывает лишь базы уровней своей роли.
Запуск: python build.py
"""

import os
import sys

from config import CHROMA_DIRS, DATA_DIR, EMBEDDING_CACHE_DB_PATH, get_settings, load_levels, load_rules
from embedding_cache import EmbeddingCache
from index import ChunkIndex, collection_name_for


def main():
    settings = get_settings()
    rules = load_rules()
    levels, own_rows = load_levels()
    embedding_cache = EmbeddingCache(str(EMBEDDING_CACHE_DB_PATH))

    for level, directory in CHROMA_DIRS.items():
        print(f"\nБаза «{level}»: папка {directory.name}")
        index = ChunkIndex(
            name=collection_name_for(settings),
            directory=directory,
            embedding_model=settings["embedding_model"],
            api_key=os.getenv("OPENAI_API_KEY") or "",
            embedding_base_url=settings["embedding_base_url"],
            embedding_cache=embedding_cache
        )
        try:
            index.sync(
                DATA_DIR, rules,
                uniform=settings["chunking_mode"] == "uniform",
                clean=settings["clean_text"],
                levels=levels,
                own_rows=own_rows,
                only_level=level
            )
        except Exception as error:
            sys.exit(f"Не удалось собрать базу «{level}»: {error}")

    print("\nГотово: три базы собраны")


if __name__ == "__main__":
    main()
