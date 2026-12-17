# pyright: reportPrivateUsage=false
"""Tests for ElevenLabs paragraph-aware chunking and prosody context fields.

Verifies chunk boundaries, coalescing of short edge/middle paragraphs, fallback
sentence splitting without breaking inside quotes/parentheses/abbreviations/
decimals or creating orphan tails, exact word preservation, paragraph-break
preservation through `spoken_text`/`neutralize_markup`/`clean_neutralized_spacing`,
and `previous_text`/`next_text` handling in `ElevenLabsProvider`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest

from therapy.speech import providers
from therapy.speech.chunking import (
    HARD_CAP_CHARS,
    MAX_CHUNK_CHARS,
    MIN_PARAGRAPH_CHARS,
    MIN_TAIL_CHARS,
    SINGLE_CHUNK_MAX_CHARS,
    chunk_elevenlabs_text,
)
from therapy.speech.providers import (
    ElevenLabsProvider,
    clean_neutralized_spacing,
    neutralize_markup,
)
from therapy.speech.spoken_text import spoken_text

_KEY = "sk-test-secret-0123456789"
_LUNA = "EXAVITQu4vr4xnSDxMaL"


class _Recorder:
    def __init__(self, answer: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._answer = answer
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._answer(request)


def _pcm(
    *chunks: bytes, headers: dict[str, str] | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    return lambda _request: httpx.Response(200, content=body(), headers=headers)


def _sync_pcm(
    *chunks: bytes, headers: dict[str, str] | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    def body() -> Iterator[bytes]:
        yield from chunks

    return lambda _request: httpx.Response(200, content=body(), headers=headers)


def _provider(recorder: _Recorder, **overrides: Any) -> ElevenLabsProvider:
    settings: dict[str, Any] = {
        "api_key": _KEY,
        "model": "eleven_v4_turbo",
        "transport": recorder.transport,
        "sync_transport": recorder.transport,
    }
    settings.update(overrides)
    return ElevenLabsProvider(**settings)


def _words(text: str) -> list[str]:
    return text.split()


def _rejoined_words(chunks: list[str]) -> list[str]:
    return " ".join(chunks).split()


# --- Short and medium replies (<= 300 chars) ---------------------------------


def test_empty_and_whitespace_return_no_chunks() -> None:
    assert chunk_elevenlabs_text("") == []
    assert chunk_elevenlabs_text("   \n\n\t  ") == []


def test_short_multi_sentence_reply_is_never_split() -> None:
    reply = "Oi! Tudo bem por aqui? Que bom falar com você."
    assert len(reply) <= SINGLE_CHUNK_MAX_CHARS
    assert chunk_elevenlabs_text(reply) == [reply]


def test_medium_multi_paragraph_reply_at_or_below_300_chars_stays_single_chunk() -> None:
    para1 = "Oi! Que bom te ouvir hoje por aqui, vamos com calma."
    para2 = (
        "Respira fundo um instante e me conta o que está pesando mais na sua cabeça "
        "neste momento, sem pressa alguma."
    )
    reply = f"{para1}\n\n{para2}"
    assert len(reply) <= SINGLE_CHUNK_MAX_CHARS
    chunks = chunk_elevenlabs_text(reply)
    assert chunks == [reply]


def test_exactly_300_char_multi_paragraph_reply_is_not_split() -> None:
    p1 = "A" * 149 + "."
    p2 = "B" * 147 + "."
    reply = f"{p1}\n\n{p2}"
    assert len(reply) == SINGLE_CHUNK_MAX_CHARS
    assert chunk_elevenlabs_text(reply) == [reply]


# --- Primary paragraph split (> 300 chars) -----------------------------------


def test_multi_paragraph_reply_over_300_chars_splits_on_paragraph_boundaries() -> None:
    p1 = (
        "Primeiro parágrafo com tamanho suficiente para soar completo e natural, "
        "trazendo acolhimento e clareza para quem está ouvindo cada frase com calma."
    )
    p2 = (
        "Segundo parágrafo trazendo o próximo passo de forma tranquila e concreta, "
        "mantendo o ritmo da conversa sem atropelar nenhum pensamento importante."
    )
    p3 = (
        "Terceiro parágrafo fechando a reflexão com uma pergunta aberta e gentil "
        "para continuarmos de onde fizer mais sentido para você agora."
    )
    assert all(len(p) >= MIN_PARAGRAPH_CHARS for p in (p1, p2, p3))
    reply = f"{p1}\r\n   \r\n{p2}\n\t\n{p3}"
    chunks = chunk_elevenlabs_text(reply)
    assert chunks == [p1, p2, p3]
    assert _rejoined_words(chunks) == _words(reply)


def test_short_opening_paragraph_coalesces_with_following_paragraph() -> None:
    p1 = "Oi!"
    p2 = (
        "Que bom que você conseguiu tirar esse tempinho agora para falar com calma "
        "sobre como foi o seu dia inteiro e o que ficou ecoando desde a nossa última conversa."
    )
    p3 = (
        "Podemos começar pelo ponto que estiver mais vivo aí dentro neste instante, "
        "sem precisar organizar tudo na cabeça antes de colocar para fora aos poucos."
    )
    reply = f"{p1}\n\n{p2}\n\n{p3}"
    assert len(reply) > SINGLE_CHUNK_MAX_CHARS
    assert len(p2) >= MIN_PARAGRAPH_CHARS
    assert len(p3) >= MIN_PARAGRAPH_CHARS
    chunks = chunk_elevenlabs_text(reply)
    assert chunks == [f"{p1}\n\n{p2}", p3]
    assert all(len(c) >= MIN_PARAGRAPH_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(reply)


def test_short_closing_paragraph_coalesces_with_preceding_paragraph() -> None:
    p1 = (
        "O que você descreveu faz muito sentido quando a semana inteira vem acumulando "
        "cobranças pequenas sem nenhum espaço real para recuperar o fôlego no caminho."
    )
    p2 = (
        "Antes de tentar resolver tudo de uma vez só hoje, vale olhar com calma para "
        "qual parte disso realmente pede atenção agora e qual pode esperar um pouco mais."
    )
    p3 = "Faz sentido."
    reply = f"{p1}\n\n{p2}\n\n{p3}"
    assert len(reply) > SINGLE_CHUNK_MAX_CHARS
    chunks = chunk_elevenlabs_text(reply)
    assert chunks == [p1, f"{p2}\n\n{p3}"]
    assert all(len(c) >= MIN_PARAGRAPH_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(reply)


def test_short_middle_transitional_paragraph_coalesces_with_neighbor() -> None:
    p1 = (
        "Quando o cansaço se acumula por vários dias seguidos sem pausa de verdade, "
        "até decisões bem simples acabam parecendo muito mais pesadas do que antes."
    )
    middle = "Faz sentido."
    p3 = (
        "Podemos escolher apenas uma coisa pequena para aliviar essa carga ainda "
        "hoje à noite, deixando o restante guardado para quando você tiver mais energia."
    )
    reply = f"{p1}\n\n{middle}\n\n{p3}"
    assert len(reply) > SINGLE_CHUNK_MAX_CHARS
    chunks = chunk_elevenlabs_text(reply)
    assert len(chunks) == 2
    assert middle not in chunks  # Never synthesized as an isolated micro-chunk
    assert all(len(c) >= MIN_PARAGRAPH_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(reply)


def test_multiple_consecutive_short_paragraphs_coalesce_without_micro_chunks() -> None:
    reply = "\n\n".join(
        [
            "Oi!",
            "Tudo bem?",
            "Fico feliz em falar com você.",
            (
                "Quero ouvir com calma como você passou desde ontem à tarde e se aquela "
                "sensação de aperto no peito diminuiu um pouco ao longo da manhã de hoje."
            ),
            (
                "Se preferir, podemos ir devagar por um detalhe de cada vez até "
                "encontrar o que mais te ajuda a respirar melhor e descansar ainda hoje."
            ),
        ]
    )
    assert len(reply) > SINGLE_CHUNK_MAX_CHARS
    chunks = chunk_elevenlabs_text(reply)
    assert len(chunks) == 2
    assert all(len(c) >= MIN_PARAGRAPH_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(reply)


def test_micro_opening_next_to_418_char_paragraph_still_coalesces_never_isolated() -> None:
    p1 = "Oi!"
    p2 = (
        "Vamos olhar para isso juntos com muita calma, porque quando o dia começa "
        "corrido assim é normal sentir que a cabeça não dá conta de acompanhar tudo "
        "o que aparece pela frente, e perceber esse ritmo já é um passo importante "
        "para desacelerar, retomar o eixo com tranquilidade e escolher com clareza "
        "o que merece a sua energia agora sem se cobrar perfeição em cada pequeno "
        "detalhe dessa jornada hoje de manhã."
    )
    assert 390 <= len(p2) <= MAX_CHUNK_CHARS
    reply = f"{p1}\n\n{p2}"
    chunks = chunk_elevenlabs_text(reply)
    assert chunks == [reply]
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks)


def test_micro_opening_before_long_paragraph_over_420_chars_coalesces_after_fallback() -> None:
    p1 = "Oi!"
    s1 = (
        "Quando uma semana começa com tantas reuniões e imprevistos ao mesmo tempo, "
        "é muito natural chegar ao fim do dia com a mente exausta e sem clareza."
    )
    s2 = (
        "Nesse momento, em vez de exigir grandes respostas, vale apenas observar o "
        "que o seu corpo está pedindo agora para conseguir recuperar o fôlego."
    )
    s3 = (
        "Depois de uma pausa curta e genuína, costumamos enxergar opções bem mais "
        "simples e possíveis do que pareciam no meio da correria anterior."
    )
    s4 = (
        "Se quiser, me conta qual foi o momento de hoje em que você sentiu esse "
        "peso aumentar mais rápido."
    )
    long_para = f"{s1} {s2} {s3} {s4}"
    assert len(long_para) > MAX_CHUNK_CHARS
    reply = f"{p1}\n\n{long_para}"
    chunks = chunk_elevenlabs_text(reply)
    assert len(chunks) >= 2
    assert chunks[0].startswith("Oi!\n\n")
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(reply)


# --- Fallback sentence splitting (single paragraph > 420 chars) --------------


def test_single_paragraph_between_301_and_420_chars_is_not_split() -> None:
    para = (
        "Esta é uma resposta em parágrafo único com tamanho intermediário acima de "
        "trezentos caracteres e ainda abaixo do limite de quatrocentos e vinte. "
        "Ela contém mais de uma frase para confirmar que não quebramos um parágrafo "
        "único antes do limite de fallback. Assim a prosódia flui inteira e sem "
        "nenhuma emenda desnecessária no meio do caminho."
    )
    assert SINGLE_CHUNK_MAX_CHARS < len(para) <= MAX_CHUNK_CHARS
    assert chunk_elevenlabs_text(para) == [para]


def test_single_long_paragraph_over_420_splits_at_sentence_boundary_near_target() -> None:
    s1 = (
        "Primeiro vamos acolher o que aconteceu hoje sem julgar a forma como você "
        "reagiu no calor do momento, porque a pressão estava realmente muito alta."
    )
    s2 = (
        "Em seguida podemos olhar com calma para os sinais de alerta que apareceram "
        "um pouco antes daquela conversa difícil começar no escritório."
    )
    s3 = (
        "Perceber esses sinais cedo costuma dar alguns segundos preciosos para "
        "respirar, mudar a postura e responder de um jeito mais alinhado com você."
    )
    s4 = (
        "Qual foi a primeira coisa que você notou no seu corpo quando o assunto "
        "surgiu na mesa?"
    )
    para = f"{s1} {s2} {s3} {s4}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) == 2
    assert chunks[0] == f"{s1} {s2}"
    assert chunks[1] == f"{s3} {s4}"
    assert 240 <= len(chunks[0]) <= 340
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks)
    assert _rejoined_words(chunks) == _words(para)


@pytest.mark.parametrize(
    ("open_q", "close_q"),
    [
        ('"', '"'),
        ("“", "”"),
        ("«", "»"),
        ("(", ")"),
    ],
    ids=["straight-quotes", "curly-quotes", "guillemets", "parentheses"],
)
def test_fallback_never_splits_inside_quotes_or_parentheses(
    open_q: str, close_q: str
) -> None:
    lead = (
        "Eu entendo perfeitamente por que aquela lembrança voltou com tanta força "
        "quando você ouviu essa frase de novo no meio da tarde cansativa no trabalho."
    )
    # Place `enclosed` straddling the 285-char target so internal sentence endings
    # sit right on ~280 chars while outer sentence endings sit far away (~150 and ~375).
    # Without the quote/paren guard, the splitter MUST pick an internal ending.
    enclosed = (
        f"{open_q}Calma agora, não precisa ter pressa nenhuma neste instante. "
        f"Respira fundo com tranquilidade! Tudo bem errar no meio do caminho? "
        f"Você não precisa resolver isso em cinco minutos nem carregar tudo sozinho "
        f"agora.{close_q}"
    )
    tail = (
        "Depois que essa onda passa, fica bem mais claro perceber o que realmente "
        "depende de você hoje e o que pode simplesmente ficar de lado por enquanto "
        "para retomarmos amanhã."
    )
    para = f"{lead} {enclosed} {tail}"
    assert len(para) > MAX_CHUNK_CHARS
    assert len(lead) < 180
    assert len(lead) + 1 + len(enclosed) > 350
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) >= 2
    # The enclosed span must appear intact inside a single chunk, never split.
    assert any(enclosed in chunk for chunk in chunks), chunks
    assert _rejoined_words(chunks) == _words(para)


def test_fallback_allows_split_after_closing_quote_punctuation() -> None:
    s1 = (
        "Naquele instante você lembrou com nitidez do conselho que tinha anotado "
        "no caderno na semana passada para os momentos mais tensos e corridos do "
        "trabalho quando todo mundo fala junto."
    )
    s2 = (
        'Ele dizia simplesmente: "Respire devagar e ouça antes de responder!"'
    )
    s3 = (
        "Seguir esse pequeno lembrete mudou completamente o tom do restante da "
        "reunião e trouxe muito mais espaço para todos falarem com respeito."
    )
    s4 = (
        "Você percebeu como a tensão nos seus ombros baixou logo depois desse "
        "primeiro minuto de pausa consciente?"
    )
    para = f"{s1} {s2} {s3} {s4}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) == 2
    assert chunks[0].endswith('responder!"')
    assert chunks[1].startswith("Seguir esse pequeno")
    assert _rejoined_words(chunks) == _words(para)


def test_fallback_does_not_split_dialogue_attribution_after_closed_quote() -> None:
    s1 = (
        "Naquela conversa longa no final da tarde, cada pequeno detalhe acabou "
        "ficando muito mais nítido quando vocês finalmente decidiram diminuir o ritmo."
    )
    s2 = (
        'Ela olhou nos seus olhos com ternura e disse "Você não está sozinho nisso!" '
        "baixinho enquanto segurava a xícara de café quente com as duas mãos."
    )
    s3 = (
        "Ouvir isso sem pressa abriu espaço para um alívio que há muitas semanas "
        "não aparecia por ali e trouxe fôlego novo para encarar o dia seguinte."
    )
    para = f"{s1} {s2} {s3}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) == 2
    assert '"Você não está sozinho nisso!" baixinho' in chunks[0] or (
        '"Você não está sozinho nisso!" baixinho' in chunks[1]
    )
    assert _rejoined_words(chunks) == _words(para)


def test_fallback_handles_abbreviations_and_decimals_without_false_splits() -> None:
    s1 = (
        "Na consulta anterior, o Dr. Silva e o Sr. Costa revisaram os registros "
        "de sono com média de 3.14 horas de descanso profundo e 10.5 pontos no "
        "diário semanal, incluindo pausas, e.g. respiração guiada, caminhadas, "
        "etc. ao longo da rotina inteira."
    )
    s2 = (
        "Com esses dados claros na mão, fica bem mais fácil ajustar os horários "
        "da noite sem culpa e observar o que realmente melhora o seu despertar "
        "nos próximos dias de forma consistente."
    )
    para = f"{s1} {s2}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) == 2
    assert chunks[0] == s1
    assert chunks[1] == s2
    for token in ("Dr. Silva", "Sr. Costa", "3.14", "10.5", "e.g. respiração", "etc. ao"):
        assert token in chunks[0], f"false split broke {token!r}: {chunks!r}"
    assert _rejoined_words(chunks) == _words(para)


def test_fallback_never_splits_mid_clause_on_commas_semicolons_colons_or_dashes() -> None:
    # Single 520-char sentence with commas, semicolons, colons, dashes, NO internal
    # terminal punctuation — well below HARD_CAP_CHARS, so must NEVER be split mid-clause.
    para = (
        "Quando percebemos o cansaço chegando devagar, mesmo que a agenda pareça "
        "cheia demais; vale lembrar de uma coisa muito simples: parar por dois "
        "minutos — soltando os ombros, destravando o maxilar, sentindo os pés "
        "apoiados no chão — já muda o sinal que o corpo envia para o cérebro, "
        "reduz a sensação de urgência constante; ajuda a organizar as ideias em "
        "ordem de prioridade: primeiro o que é essencial hoje, depois o que pode "
        "esperar até amanhã com tranquilidade e sem culpa alguma no coração."
    )
    assert MAX_CHUNK_CHARS < len(para) < HARD_CAP_CHARS
    assert chunk_elevenlabs_text(para) == [para]


def test_fallback_never_leaves_orphan_tail_under_100_chars() -> None:
    s1 = (
        "Quando você começa o dia já correndo contra o relógio, o corpo entra em "
        "estado de alerta quase automático e interpreta qualquer pequeno atraso "
        "como se fosse uma emergência muito maior do que realmente é na prática "
        "cotidiana do trabalho."
    )
    s2 = (
        "Por isso vale criar um pequeno intervalo de respiração antes da primeira "
        "tarefa difícil, dando ao sistema nervoso a chance de perceber que existe "
        "espaço seguro por aqui."
    )
    tail = "Tudo bem ir devagar agora."  # 26 chars (< 100)
    assert len(tail) < MIN_TAIL_CHARS
    para = f"{s1} {s2} {tail}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks), chunks
    assert chunks[-1].endswith(tail)
    assert _rejoined_words(chunks) == _words(para)


def test_fallback_single_long_sentence_with_short_tail_absorbs_tail() -> None:
    # Only one boundary at ~395 chars, leaving a 41-char tail (< 100): must keep whole.
    s1 = (
        "Quando a gente atravessa semanas seguidas tentando dar conta de tudo ao "
        "mesmo tempo sem pedir ajuda a ninguém ao redor, o corpo encontra jeitos bem claros "
        "de avisar que chegou no limite, seja pela irritação súbita, pelo sono leve "
        "que não descansa de verdade ou pela dificuldade de se concentrar nas tarefas "
        "mais simples que antes pareciam automáticas e leves de resolver no meio da manhã."
    )
    tail = "Vale escutar esse sinal com carinho hoje."  # 41 chars
    assert len(s1) > 380
    assert len(tail) < MIN_TAIL_CHARS
    para = f"{s1} {tail}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert chunks == [para]


def test_fallback_ellipsis_splits_before_new_sentence_but_not_mid_clause() -> None:
    s1 = (
        "Às vezes a gente tenta segurar tudo sozinho por tanto tempo que a mente "
        "fica cansada demais e começa a hesitar… talvez porque já tenha carregado "
        "peso demais sem dividir com ninguém nos últimos meses inteiros."
    )
    s2 = (
        "Dar um passo para trás agora não é desistir, mas criar o espaço mínimo "
        "necessário para voltar a ouvir o que faz sentido de verdade para você."
    )
    s3 = (
        "Respira com calma agora… Agora me conta o que parece mais leve de testar "
        "primeiro quando o dia desacelerar um pouco."
    )
    para = f"{s1} {s2} {s3}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) >= 2
    assert any("hesitar… talvez" in chunk for chunk in chunks), chunks
    assert _rejoined_words(chunks) == _words(para)


def test_pathological_unpunctuated_text_exceeding_hard_cap_splits_gracefully() -> None:
    words = [f"palavra{i}" for i in range(140)]
    para = " ".join(words)
    assert len(para) > HARD_CAP_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) >= 2
    assert all(len(c) <= HARD_CAP_CHARS for c in chunks)
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks)
    assert _rejoined_words(chunks) == words


def test_pathological_single_giant_token_without_spaces_does_not_drop_chars() -> None:
    token = "a" * (HARD_CAP_CHARS + 250)
    chunks = chunk_elevenlabs_text(token)
    assert len(chunks) >= 2
    assert all(len(c) <= HARD_CAP_CHARS for c in chunks)
    assert "".join(chunks) == token


# --- Paragraph break preservation through spoken_text & neutralize_markup ----


def test_paragraph_breaks_survive_spoken_text_and_neutralize_markup() -> None:
    raw = (
        "Oi! 🌞 (com calma)\r\n  \r\n"
        '<break time="1s"/>\n\n'
        "Primeiro parágrafo com *ênfase* e [warmly] acolhimento suficiente para "
        "passar de cento e cinquenta caracteres sem perder nenhuma palavra falada "
        "no meio dessa resposta longa.\n\n"
        "Segundo parágrafo com **clareza** e ritmo tranquilo para verificar que "
        "a quebra de parágrafo sobrevive intacta até o chunker do ElevenLabs "
        "mesmo depois de limpar toda a formatação."
    )
    sanitized = neutralize_markup(spoken_text(raw))
    assert len(sanitized) > SINGLE_CHUNK_MAX_CHARS
    assert "\n\n" in sanitized
    assert "<break" not in sanitized
    assert "(" not in sanitized
    assert ")" not in sanitized
    assert "[" not in sanitized
    assert "]" not in sanitized
    assert "🌞" not in sanitized
    assert "*" not in sanitized
    chunks = chunk_elevenlabs_text(sanitized)
    assert len(chunks) == 2
    assert chunks[0].startswith("Oi! com calma\n\nPrimeiro parágrafo")
    assert chunks[1].startswith("Segundo parágrafo")
    # Idempotency still holds with paragraph breaks.
    assert neutralize_markup(sanitized) == sanitized


def test_clean_neutralized_spacing_preserves_paragraphs_and_drops_empty_ones() -> None:
    assert (
        clean_neutralized_spacing("  First   line.\n\n   \n\n  Second  line . ")
        == "First line.\n\nSecond line."
    )
    assert clean_neutralized_spacing("Single\nsoft break") == "Single soft break"
    assert clean_neutralized_spacing("  \n\n  ") == ""


def test_clean_neutralized_spacing_and_neutralize_markup_normalize_crlf() -> None:
    assert neutralize_markup("Hello (tonight)\r\nWorld") == "Hello tonight World"
    assert neutralize_markup("Hello (tonight)\r\n\r\nWorld") == "Hello tonight\n\nWorld"
    assert clean_neutralized_spacing("Hello\r\nWorld") == "Hello World"
    assert clean_neutralized_spacing("Hello\rWorld") == "Hello World"
    assert clean_neutralized_spacing("Hello\r\n\r\nWorld") == "Hello\n\nWorld"
    assert clean_neutralized_spacing("Hello\r\n \t \r\nWorld") == "Hello\n\nWorld"
    assert clean_neutralized_spacing("Hello\r\rWorld") == "Hello\n\nWorld"


@pytest.mark.parametrize(
    "lead_prefix",
    [
        'Naquela tarde alguém deixou uma "aspas perdida sem fechar antes do resto.',
        'Naquela tarde alguém deixou uma aspas" perdida antes do resto da conversa.',
    ],
    ids=["stray-opener", "stray-closer"],
)
def test_fallback_stray_straight_quote_before_balanced_quote_keeps_sentence_boundaries(
    lead_prefix: str,
) -> None:
    s1 = (
        f"{lead_prefix} Ainda assim cada frase seguinte precisava seguir o seu "
        "ritmo normal sem ficar presa dentro de uma citação inexistente."
    )
    s2 = (
        "Depois respiramos com bastante calma e olhamos para o que realmente "
        "importava naquele instante difícil do trabalho durante a tarde."
    )
    s3 = (
        "Mais tarde a conversa ficou mais leve e ninguém precisou correr para "
        "encontrar uma resposta perfeita naquela mesma hora."
    )
    balanced = '"Tudo bem ir devagar agora! Você não está sozinho."'
    s4 = f"No final ela sorriu e disse {balanced} antes de seguir adiante."
    para = f"{s1} {s2} {s3} {s4}"
    assert len(para) > MAX_CHUNK_CHARS
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) >= 2
    assert all(len(c) <= MAX_CHUNK_CHARS for c in chunks), chunks
    assert chunks[0].endswith(("inexistente.", "tarde."))
    assert any(balanced in chunk for chunk in chunks), chunks
    assert _rejoined_words(chunks) == _words(para)


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("", "some trailing words."),
        ("", " ".join(f"prose{i}" for i in range(40))),
        ("hi", "ok"),
    ],
    ids=["short-tail", "long-tail", "short-prefix-and-tail"],
)
def test_fallback_giant_url_followed_by_prose_respects_hard_cap(
    prefix: str, suffix: str
) -> None:
    url = "https://example.com/" + "a" * 921
    assert len(url) == 941
    para = f"{prefix} {url} {suffix}".strip()
    chunks = chunk_elevenlabs_text(para)
    assert len(chunks) >= 2
    assert all(len(c) <= HARD_CAP_CHARS for c in chunks), [len(c) for c in chunks]
    assert all(len(c) >= MIN_TAIL_CHARS for c in chunks), [len(c) for c in chunks]
    assert "".join(chunk.replace(" ", "") for chunk in chunks) == para.replace(" ", "")


def test_short_closing_paragraph_does_not_merge_past_hard_cap() -> None:
    # 894-char single-sentence paragraph + "\n\n" + "Okay." = 901 chars > HARD_CAP_CHARS (900).
    p_894 = ("word " * 178 + "end.").strip()
    p_894 = p_894 + "x" * (894 - len(p_894))
    assert len(p_894) == 894
    reply = f"{p_894}\n\nOkay."
    chunks = chunk_elevenlabs_text(reply)
    assert all(len(c) <= HARD_CAP_CHARS for c in chunks), [len(c) for c in chunks]
    assert chunks == [p_894, "Okay."]
    assert _rejoined_words(chunks) == _words(reply)

    # Exact 900-char boundary (893 + 2 + 5 == 900) still coalesces cleanly.
    p_893 = p_894[:-1]
    assert len(p_893) == 893
    reply_fit = f"{p_893}\n\nOkay."
    assert len(reply_fit) == HARD_CAP_CHARS
    assert chunk_elevenlabs_text(reply_fit) == [reply_fit]


# --- ElevenLabsProvider previous_text & next_text ----------------------------


def test_elevenlabs_sends_sanitized_previous_and_next_text_and_meters_text_only() -> None:
    receipts: list[tuple[int, float | None, str | None]] = []
    recorder = _Recorder(
        _pcm(b"\x01\x00\x02\x00", headers={"character-cost": "19", "request-id": "req-ctx"})
    )
    provider = _provider(recorder)

    async def run() -> list[bytes]:
        try:
            with providers.elevenlabs_usage(
                lambda chars, cost, req_id: receipts.append((chars, cost, req_id))
            ):
                return [
                    chunk
                    async for chunk in provider.synthesize_stream(
                        "Segundo [parágrafo].",
                        voice=_LUNA,
                        language="pt-br",
                        previous_text='Primeiro (calmo) <break time="1s"/> texto.',
                        next_text='Terceiro <prosody rate="slow">fecho</prosody> [suave].',
                    )
                ]
        finally:
            await provider.aclose()

    pcm = asyncio.run(run())
    assert pcm == [b"\x01\x00\x02\x00"]
    [request] = recorder.requests
    body = json.loads(request.content)
    assert body["text"] == "Segundo parágrafo."
    assert body["previous_text"] == "Primeiro calmo texto."
    assert body["next_text"] == "Terceiro fecho suave."
    # Usage receipt counts len(body["text"]) ONLY, never previous_text or next_text.
    assert receipts == [(len("Segundo parágrafo."), 19.0, "req-ctx")]


def test_elevenlabs_sync_synthesize_supports_previous_and_next_text() -> None:
    recorder = _Recorder(_sync_pcm(b"\x03\x00\x04\x00"))
    provider = _provider(recorder)

    pcm = provider.synthesize(
        "Middle chunk.",
        voice=_LUNA,
        language="en",
        previous_text="Opening [calm] paragraph.",
        next_text='Closing <break time="2s"/> paragraph.',
    )

    assert pcm == b"\x03\x00\x04\x00"
    [request] = recorder.requests
    body = json.loads(request.content)
    assert body["text"] == "Middle chunk."
    assert body["previous_text"] == "Opening calm paragraph."
    assert body["next_text"] == "Closing paragraph."


def test_elevenlabs_omits_empty_none_or_markup_only_context_fields() -> None:
    recorder = _Recorder(_pcm(b"\x01\x00"))
    provider = _provider(recorder)

    async def run() -> None:
        try:
            for prev, nxt in (
                (None, None),
                ("", "   "),
                ('<break time="1s"/>', "()"),
            ):
                _ = [
                    chunk
                    async for chunk in provider.synthesize_stream(
                        "Olá.",
                        voice=_LUNA,
                        language="pt",
                        previous_text=prev,
                        next_text=nxt,
                    )
                ]
        finally:
            await provider.aclose()

    asyncio.run(run())
    assert len(recorder.requests) == 3
    for request in recorder.requests:
        body = json.loads(request.content)
        assert "previous_text" not in body
        assert "next_text" not in body


def test_elevenlabs_caps_huge_previous_and_next_text_windows_cleanly() -> None:
    recorder = _Recorder(_pcm(b"\x01\x00"))
    provider = _provider(recorder)
    huge_prev = " ".join(f"prev{i:04d}" for i in range(300))
    huge_next = " ".join(f"next{i:04d}" for i in range(300))

    async def run() -> None:
        try:
            _ = [
                chunk
                async for chunk in provider.synthesize_stream(
                    "Current chunk.",
                    voice=_LUNA,
                    language="en",
                    previous_text=huge_prev,
                    next_text=huge_next,
                )
            ]
        finally:
            await provider.aclose()

    asyncio.run(run())
    body = json.loads(recorder.requests[0].content)
    assert providers.ELEVENLABS_CONTEXT_MAX_CHARS == 400
    assert len(body["previous_text"]) <= 400
    assert len(body["next_text"]) <= 400
    # previous_text keeps the TAIL (nearest context); next_text keeps the HEAD.
    assert body["previous_text"].endswith("prev0299")
    assert body["next_text"].startswith("next0000")
