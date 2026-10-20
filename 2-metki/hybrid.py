"""
Гибридный поиск: поиск по смыслу (эмбеддинги) и поиск по словам (BM25) вместе.

Оба списка строятся по всем чанкам базы и сливаются по местам (Reciprocal Rank Fusion):
каждый чанк получает 1 / (RRF_K + место) из каждого списка, баллы складываются.
Поиск по словам поднимает чанки с теми же редкими словами, что в вопросе (название оффера,
страны, имя настройки), даже если по смыслу они стоят ниже.
Если в вопросе есть точный код (вебмастер, сотрудник, договор), чанки с этим кодом идут первыми.

Результаты проверки на наборе вопросов — в README, раздел «Гибридный поиск».
"""

import math
import re
from typing import Any, Dict, List, Set

# Сглаживание в слиянии по местам: обычное значение, при нём верхние места обоих списков весят сопоставимо
RRF_K = 60
# Параметры BM25: насыщение частоты слова и поправка на длину чанка
BM25_K1 = 1.5
BM25_B = 0.75
# Сколько первых букв слова оставлять: грубая замена окончаниям русских слов без словаря
STEM_LENGTH = 5
# Точные коды: вебмастер W-002, сотрудник S-03, договор ЛП-2026/0102. Код сравнивается целиком:
# W-002 не совпадёт с W-0021. Новый вид кода - ещё одна ветка через |
CODE_PATTERN = re.compile(r"(?<![\w-])(?:W-\d{3}|S-\d{2}|ЛП-\d{4}/\d{4})(?![\w/-])", re.IGNORECASE)


def terms(text: str) -> List[str]:
    """Слова текста в нижнем регистре, обрезанные до первых букв; однобуквенные отбрасываются."""
    words = re.findall(r"[a-zа-яё0-9_]+", text.lower().replace("ё", "е"))
    return [word[:STEM_LENGTH] for word in words if len(word) > 1]


def bm25_order(question: str, chunks: List[Dict[str, Any]]) -> List[str]:
    """
    Id чанков от лучшего к худшему по BM25; чанки без общих слов с вопросом не попадают в список.

    Args:
        question: текст вопроса
        chunks: чанки с полями id и text

    Returns:
        id чанков по убыванию оценки
    """
    docs = [terms(chunk["text"]) for chunk in chunks]
    average = sum(len(doc) for doc in docs) / max(len(docs), 1)
    frequency: Dict[str, int] = {}
    for doc in docs:
        for term in set(doc):
            frequency[term] = frequency.get(term, 0) + 1

    query = set(terms(question))
    scored = []
    for chunk, doc in zip(chunks, docs):
        score = 0.0
        for term in query:
            count = doc.count(term)
            if count:
                idf = math.log(1 + (len(docs) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * count * (BM25_K1 + 1) / (count + BM25_K1 * (1 - BM25_B + BM25_B * len(doc) / average))
        if score > 0:
            scored.append((score, chunk["id"]))
    return [chunk_id for _, chunk_id in sorted(scored, key=lambda pair: -pair[0])]


def codes(text: str) -> Set[str]:
    """Точные коды в тексте (вебмастер, сотрудник, договор), в верхнем регистре."""
    return {code.upper() for code in CODE_PATTERN.findall(text)}


def promote_codes(question: str, found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Чанки, где дословно есть код из вопроса, ставятся в начало, остальные идут за ними в прежнем порядке.
    Поиск по смыслу плохо различает коды вроде W-002 и W-004, а слияние по местам размывает
    победу поиска по словам. Это удобство поиска, не защита: что роли видеть нельзя, убирается до поиска.

    Args:
        question: текст вопроса
        found: чанки в порядке выдачи

    Returns:
        чанки в новом порядке; если кода в вопросе нет, порядок прежний
    """
    wanted = codes(question)
    if not wanted:
        return found
    matched = [chunk for chunk in found if wanted & codes(chunk["text"])]
    return matched + [chunk for chunk in found if not wanted & codes(chunk["text"])]


def merge(question: str, found: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """
    Слияние поиска по смыслу и по словам.

    Args:
        question: текст вопроса
        found: все чанки базы от поиска по смыслу, от самого похожего к наименее похожему
        limit: сколько чанков вернуть

    Returns:
        чанки по убыванию общего балла; поле similarity остаётся от поиска по смыслу (по нему работает порог)
    """
    vector_place = {chunk["id"]: place for place, chunk in enumerate(found)}
    word_place = {chunk_id: place for place, chunk_id in enumerate(bm25_order(question, found))}

    def score(chunk: Dict[str, Any]) -> float:
        total = 1 / (RRF_K + vector_place[chunk["id"]] + 1)
        if chunk["id"] in word_place:
            total += 1 / (RRF_K + word_place[chunk["id"]] + 1)
        return total

    return promote_codes(question, sorted(found, key=score, reverse=True))[:limit]
