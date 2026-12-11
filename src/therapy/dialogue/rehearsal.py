"""Opt-in role-play domain, independent of transport, persistence and inference.

The caller owns one session per conversation and routes explicit stop or
safety signals to end(deescalate=True) before requesting another role-play reply.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from therapy.dialogue.policy import build_system_prompt
from therapy.dialogue.styles import DEFAULT_CONVERSATION_STYLE, ConversationStyle
from therapy.perception.emotion_adapter import TurnEmotion
from therapy.perception.emotion_mapping import EmotionMapping
from therapy.session.emotion_timeline import SessionTurn


@dataclass(frozen=True)
class RehearsalStep:
    prompt: str
    goal: str
    goal_es: str
    goal_pt: str


@dataclass(frozen=True)
class Scenario:
    id: str
    role: str
    steps: tuple[RehearsalStep, ...]


_SCENARIOS = (
    Scenario(
        "interview",
        "a hiring interviewer",
        (
            RehearsalStep(
                "Ask about a strength relevant to the job.",
                "Give one specific example of a strength.",
                "Da un ejemplo concreto de una fortaleza.",
                "Dê um exemplo concreto de um ponto forte.",
            ),
            RehearsalStep(
                "Ask how the user handled a challenging project.",
                "Describe your action and the result.",
                "Describe tu acción y el resultado.",
                "Descreva sua ação e o resultado.",
            ),
            RehearsalStep(
                "Invite the user to ask about the role before closing.",
                "Ask one question about the role or working conditions.",
                "Haz una pregunta sobre el puesto o las condiciones de trabajo.",
                "Faça uma pergunta sobre a função ou as condições de trabalho.",
            ),
        ),
    ),
    Scenario(
        "small_talk",
        "a friendly acquaintance",
        (
            RehearsalStep(
                "Meet the user at a casual gathering.",
                "Share a brief observation and ask an open question.",
                "Comparte una observación breve y haz una pregunta abierta.",
                "Compartilhe uma observação breve e faça uma pergunta aberta.",
            ),
            RehearsalStep(
                "Share an everyday interest and leave room for a follow-up.",
                "Refer to what you heard and share a related detail.",
                "Retoma lo que escuchaste y comparte un detalle relacionado.",
                "Retome o que ouviu e compartilhe um detalhe relacionado.",
            ),
            RehearsalStep(
                "Offer a natural opportunity to end the exchange.",
                "Close the conversation with a clear, friendly goodbye.",
                "Cierra la conversación con una despedida clara y amable.",
                "Encerre a conversa com uma despedida clara e gentil.",
            ),
        ),
    ),
    Scenario(
        "hard_conversation",
        "a conversation partner discussing a disagreement",
        (
            RehearsalStep(
                "Listen to a concern about a shared responsibility.",
                "Name a concrete event and your need without blame.",
                "Nombra un hecho concreto y tu necesidad sin culpar.",
                "Cite um fato concreto e sua necessidade sem culpar.",
            ),
            RehearsalStep(
                "Express a different perspective respectfully, without escalating.",
                "Acknowledge the other perspective and state your boundary.",
                "Reconoce la otra perspectiva y expresa tu límite.",
                "Reconheça a outra perspectiva e expresse seu limite.",
            ),
            RehearsalStep(
                "Invite a practical next step without pressuring agreement.",
                "Make a specific request and check whether it is workable.",
                "Haz una petición concreta y comprueba si es viable.",
                "Faça um pedido concreto e verifique se é viável.",
            ),
        ),
    ),
)


def scenario_for(scenario_id: str) -> Scenario:
    for scenario in _SCENARIOS:
        if scenario.id == scenario_id:
            return scenario
    raise ValueError(f"unknown rehearsal scenario: {scenario_id!r}")


@dataclass(frozen=True)
class TurnFeedback:
    content: str
    prosody: str | None
    prosody_status: Literal["available", "unavailable", "text_only"]


@dataclass(frozen=True)
class RehearsalTurn:
    step: RehearsalStep
    turn: SessionTurn
    feedback: TurnFeedback


@dataclass(frozen=True)
class RehearsalState:
    status: Literal["idle", "active", "completed", "exited", "deescalated"] = "idle"
    scenario_id: str | None = None
    step_index: int = 0
    turns: tuple[RehearsalTurn, ...] = ()

    @property
    def mode(self) -> Literal["companion", "rehearsal"]:
        return "rehearsal" if self.status == "active" else "companion"


# Feedback describes answer length and the practice goal, not semantic success.
_COACHING = {
    "en": (
        "Add a specific example or detail.",
        "Try a shorter answer with one main point.",
        "Practice this next:",
        "The voice-tone estimate is {hint}; it is uncertain, not a fact about feelings. "
        "Try a comfortable pause before your next point and decide whether it helps.",
    ),
    "es": (
        "Añade un ejemplo o detalle concreto.",
        "Prueba una respuesta más corta con una idea principal.",
        "Practica lo siguiente:",
        "La estimación del tono de voz es {hint}; es incierta, no un hecho sobre tus sentimientos. "
        "Prueba una pausa cómoda antes de tu siguiente idea y decide si te ayuda.",
    ),
    "pt": (
        "Acrescente um exemplo ou detalhe concreto.",
        "Tente uma resposta mais curta com uma ideia principal.",
        "Pratique o seguinte:",
        "A estimativa do tom de voz é {hint}; é incerta, não um fato sobre seus sentimentos. "
        "Experimente uma pausa confortável antes da próxima ideia e decida se ajuda.",
    ),
}


_EMOTION_LABELS = {
    "es": {
        "angry": "enfadado",
        "calm": "tranquilo",
        "disgust": "disgustado",
        "fearful": "temeroso",
        "happy": "alegre",
        "neutral": "neutro",
        "sad": "triste",
        "surprised": "sorprendido",
    },
    "pt": {
        "angry": "irritado",
        "calm": "tranquilo",
        "disgust": "de repulsa",
        "fearful": "receoso",
        "happy": "alegre",
        "neutral": "neutro",
        "sad": "triste",
        "surprised": "surpreso",
    },
}


class RehearsalSession:
    def __init__(
        self,
        *,
        prompt_builder: Callable[[], str] | None = None,
        persona: str | None = None,
        mapping: EmotionMapping | None = None,
        style: ConversationStyle = DEFAULT_CONVERSATION_STYLE,
    ) -> None:
        self._prompt_builder = prompt_builder
        self._persona = persona
        self._style: ConversationStyle = style
        self._mapping = mapping if mapping is not None else EmotionMapping.load()
        self._state = RehearsalState()

    @property
    def state(self) -> RehearsalState:
        return self._state

    def start(self, scenario_id: str) -> RehearsalState:
        if self._state.status == "active":
            raise ValueError("a rehearsal is already active")
        scenario = scenario_for(scenario_id)
        self._state = RehearsalState("active", scenario.id)
        return self._state

    def end(self, *, deescalate: bool = False) -> RehearsalState:
        if self._state.status == "active":
            self._state = replace(
                self._state, status="deescalated" if deescalate else "exited"
            )
        return self._state

    def _active_scenario(self) -> Scenario:
        if self._state.status != "active" or self._state.scenario_id is None:
            raise ValueError("no rehearsal is active")
        return scenario_for(self._state.scenario_id)

    def build_prompt(self) -> str:
        base = (
            self._prompt_builder()
            if self._prompt_builder is not None
            else build_system_prompt(self._persona, style=self._style)
        )
        if self._state.status != "active":
            return base
        scenario = self._active_scenario()
        stage = scenario.steps[self._state.step_index]
        return (
            base + "\n\nSocial skill practice, explicitly chosen by the user. "
            "Keep your companion identity; temporarily play "
            + scenario.role
            + ". Keep all shared language, plain-text and safety boundaries. "
            "There is no confrontation, humiliation, diagnosis or pressure to perform. "
            "Do not demand eye contact, masking or a particular emotional tone. "
            "Stop role-play immediately on a request to stop, distress or crisis; "
            "de-escalate and return to normal companion support before any feedback. "
            "Ask only the current practice question, in the user's language. "
            "Do not invent the user's reply or move to a later step.\n"
            f"Current step: {stage.prompt}\nPractice goal: {stage.goal}"
        )

    def step(
        self,
        turn: SessionTurn,
        reading: TurnEmotion | None = None,
        *,
        deescalate: bool = False,
        reply_language: str | None = None,
    ) -> RehearsalState:
        """Use the caller's effective reply language without relabeling the turn."""
        scenario = self._active_scenario()
        if deescalate:
            return self.end(deescalate=True)
        if not turn.transcript.strip():
            raise ValueError("rehearsal text must not be empty")
        if not turn.turn_id.strip() or any(
            previous.turn.turn_id == turn.turn_id for previous in self._state.turns
        ):
            raise ValueError("rehearsal turn id must be nonempty and unique")
        stage = scenario.steps[self._state.step_index]
        feedback = self._feedback(stage, turn, reading, reply_language)
        next_index = self._state.step_index + 1
        self._state = replace(
            self._state,
            status="completed" if next_index == len(scenario.steps) else "active",
            step_index=next_index,
            turns=(*self._state.turns, RehearsalTurn(stage, turn, feedback)),
        )
        return self._state

    def _feedback(
        self,
        stage: RehearsalStep,
        turn: SessionTurn,
        reading: TurnEmotion | None,
        reply_language: str | None,
    ) -> TurnFeedback:
        language = reply_language or turn.language
        short, long, practice, delivery = _COACHING.get(language, _COACHING["en"])
        goal = {"es": stage.goal_es, "pt": stage.goal_pt}.get(language, stage.goal)
        words = len(turn.transcript.split())
        content = f"{practice} {goal}"
        if words < 8:
            content = f"{short} {content}"
        elif words > 90:
            content = f"{long} {content}"
        if turn.modality == "text":
            return TurnFeedback(content, None, "text_only")
        if (
            reading is None
            or reading.turn_id != turn.turn_id
            or reading.frame is None
            or reading.frame.turn_id != turn.turn_id
        ):
            return TurnFeedback(content, None, "unavailable")
        product = self._mapping.project(reading)
        if product is None:
            return TurnFeedback(content, None, "unavailable")
        translations = _EMOTION_LABELS.get(language)
        hint = (
            product.hint if translations is None else translations.get(product.emotion)
        )
        if hint is None:
            return TurnFeedback(content, None, "unavailable")
        return TurnFeedback(content, delivery.format(hint=hint), "available")
