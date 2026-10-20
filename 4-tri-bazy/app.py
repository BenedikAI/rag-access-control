"""
Чат с ассистентом в терминале.

Запуск: python app.py --role vebmaster --id W-001 (базы сначала собирает python build.py)
Роль и ID в настоящей системе приходят от входа на сайт; здесь вход имитируется параметрами запуска.
Ассистент открывает только базы уровней своей роли; свои строки вебмастер и менеджер получают через окошко по ID.
Роли: vebmaster, menedzher, admin. В чате роль не меняется и из текста вопроса не читается.
Команды в чате: search <слово> - куски документов с этим словом, stats - сведения о базе и кешах,
clear - очистить кеш ответов, exit - выход.
"""

import argparse
import re
import sys
from typing import Any, Dict, List

from assistant import Assistant
from config import ROLE_NAMES, ROLES, USER_ID_PATTERNS, get_settings

LINE = "-" * 70
EXIT_COMMANDS = {"exit", "quit", "q", "выход"}
PREVIEW_LENGTH = 150

# Цвета (коды ANSI): голубой - значения настроек и имена файлов, зелёный - ответ, мягкий жёлтый - чанки,
# ушедшие модели, и предупреждения; серый - только разделители и отсеянные чанки.
# Если вывод идёт не в терминал (например, в файл), цвета не ставятся
USE_COLOR = sys.stdout.isatty()
GRAY, CYAN, GREEN, YELLOW, BOLD = "90", "96", "92", "33", "1"
# Строка о файле при сборке базы: «  faq.html: 10 чанков, способ qa»
FILE_LINE = re.compile(r"^(\s+)(\S+): (\d+ чанков)(.*)$")


def paint(text: str, *codes: str) -> str:
    """Текст в цвете для терминала."""
    return f"\033[{';'.join(codes)}m{text}\033[0m" if USE_COLOR and codes else text


def value(text: Any) -> str:
    """Значение настройки голубым."""
    return paint(str(text), CYAN)


def describe_settings(settings: Dict[str, Any]) -> str:
    """Настройки тремя строками: ответ (две строки) и подготовка документов."""
    budget = settings["context_budget"] if settings["context_budget"] is not None else "нет"
    threshold = settings["score_threshold"] if settings["score_threshold"] is not None else "нет"
    return (
        f"{paint('Ответ:', BOLD)}     модель {value(settings['model'])}, температура {value(settings['temperature'])}, "
        f"чанков не больше {value(settings['top_k'])} (top_k),\n"
        f"           бюджет контекста {value(budget)}, порог схожести {value(threshold)}\n"
        f"{paint('Документы:', BOLD)} нарезка {value(settings['chunking_mode'])}, "
        f"очистка {value('да' if settings['clean_text'] else 'нет')}, эмбеддинги {value(settings['embedding_model'])}"
    )


def show_log(message: str):
    """Ход работы ассистента: имя файла голубым, итог нарезки жирным, пересборка базы - жёлтым."""
    file_line = FILE_LINE.match(message)
    if file_line:
        indent, name, count, rest = file_line.groups()
        message = f"{indent}{paint(name, CYAN)}: {paint(count, BOLD)}{rest}"
    elif message.startswith("Чтение и нарезка"):
        message = paint(message, BOLD)
    elif "собирается заново" in message:
        message = paint(message, YELLOW)
    print(message)


def preview(text: str) -> str:
    """Начало чанка одной строкой; переносы строк внутри чанка показаны знаком " / "."""
    line = " / ".join(part.strip() for part in text.split("\n") if part.strip())
    return line[:PREVIEW_LENGTH] + "..." if len(line) > PREVIEW_LENGTH else line


def show_answer(result: Dict[str, Any]):
    """Вывод ответа, найденных чанков, времени и расхода токенов."""
    print(paint(LINE, GRAY))

    if result["from_cache"]:
        print(f"Источник ответа: кеш (сохранён {result['saved_at']})")
    elif result["model_called"]:
        print(f"Источник ответа: модель, чанков в контексте {len(result['context'])} из {len(result['found'])} найденных")
    else:
        print("Источник ответа: модель не вызывалась, подходящих чанков нет")

    print(f"\n{paint(result['answer'], GREEN, BOLD)}\n")
    if result["cited"]:
        print(paint(f"Ответ взят из: {', '.join(result['cited'])}", GREEN) + "\n")

    if result["from_cache"]:
        files = sorted({chunk["source"] for chunk in result["context"]})
        print(paint(f"Файлы в контексте: {', '.join(files) or 'нет'}", YELLOW))
    else:
        used = {chunk["id"] for chunk in result["context"]}
        print(paint("Найденные чанки:", BOLD))
        for number, chunk in enumerate(result["found"], 1):
            in_context = chunk["id"] in used
            head = (f"  {number}. схожесть {chunk['similarity']:.3f} | {chunk['source']} | {chunk['strategy']} | "
                    f"{'в контексте' if in_context else 'отсеян'}")
            print(paint(head, YELLOW if in_context else GRAY))
            print(f"     {preview(chunk['text'])}")

    timing = result["timing"]
    if result["from_cache"]:
        print(f"\nВремя: {timing['total']:.4f} с")
    else:
        print(f"\nВремя: {timing['total']:.2f} с (поиск {timing['search']:.2f} с, модель {timing['generation']:.2f} с)")
    if result["usage"]:
        print(f"Токены: запрос {result['usage']['prompt_tokens']}, ответ {result['usage']['completion_tokens']}")

    print(paint(LINE, GRAY))


def show_matches(word: str, chunks: List[Dict[str, Any]]):
    """Вывод чанков, найденных командой search."""
    print(LINE)
    print(f"Слово «{word}» найдено в чанках: {len(chunks)}")
    for number, chunk in enumerate(chunks, 1):
        print(f"  {number}. {value(chunk['source'])} | уровень {chunk['level']}")
        print(f"     {preview(chunk['text'])}")
    print(LINE)


def show_stats(assistant: Assistant):
    """Вывод сведений о базе, кешах и настройках."""
    stats = assistant.stats()
    answers = stats["answers"]

    print(LINE)
    for level, index in stats["indexes"].items():
        print(f"База «{level}»: коллекция {index['name']}, чанков {index['chunks']}")
        for source, count in sorted(index["sources"].items()):
            print(f"  {source}: {count}")

    print(f"\nКеш ответов: записей {answers['entries']}, файл {answers['size_mb']:.2f} МБ")
    if answers["entries"]:
        print(f"  первая запись {answers['first_saved']}, последняя {answers['last_saved']}")
    print(f"Кеш эмбеддингов: векторов {stats['embeddings']}")

    print(f"\n{describe_settings(stats['settings'])}")
    print(LINE)


def main():
    parser = argparse.ArgumentParser(description="Чат с ассистентом; --role и --id имитируют вход на сайт")
    parser.add_argument("--role", required=True, choices=sorted(ROLES), help="роль пользователя")
    parser.add_argument("--id", default="", help="ID пользователя: вебмастер W-001, менеджер S-02")
    login = parser.parse_args()
    # Вебмастер и менеджер видят свои строки по ID: без ID или с ID чужого вида не запускаемся
    pattern = USER_ID_PATTERNS.get(login.role)
    if pattern and not re.fullmatch(pattern, login.id):
        parser.error(f"для роли {login.role} нужен --id вида {pattern} (например, W-001 или S-02)")

    settings = get_settings()

    print(paint("Ассистент по документам", BOLD))
    print(describe_settings(settings))
    own = f" + свои строки через окошко по ID {value(login.id)}" if pattern else ""
    print(f"{paint('Вход:', BOLD)}      роль {value(ROLE_NAMES[login.role])}, ID {value(login.id or 'не указан')}, "
          f"открывает базы: {value(', '.join(ROLES[login.role]))}{own}")
    print()

    try:
        assistant = Assistant(settings, login.role, login.id, log=show_log)
    except Exception as error:
        sys.exit(f"Не удалось запустить ассистента: {error}")

    print(paint("\nГотов. Задайте вопрос. Команды: search <слово>, stats, clear, exit.\n", GREEN))
    # Слово «Вопрос:» и набираемый текст - белым жирным; после ввода цвет сбрасывается
    prompt = f"\033[{BOLD}mВопрос: " if USE_COLOR else "Вопрос: "

    while True:
        try:
            question = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        finally:
            if USE_COLOR:
                print("\033[0m", end="")

        command = question.lower()
        if command in EXIT_COMMANDS:
            break
        if not question:
            continue
        if command == "stats":
            show_stats(assistant)
            continue
        if command == "clear":
            assistant.answers.clear()
            print("Кеш ответов очищен")
            continue
        if command.startswith("search "):
            word = question[len("search "):].strip()
            # ОШИБКА ДЛЯ ДЕМО, та же, что в 3-svoi-stroki-i-kesh без where (ошибка 3 статьи): фильтр по роли забыт,
            # команда ищет по всем базам подряд. Но открыты только базы роли, чужих баз у неё нет
            show_matches(word, [chunk for index in assistant.indexes.values() for chunk in index.find_word(word)])
            continue

        try:
            show_answer(assistant.ask(question))
        except Exception as error:
            print(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
