from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Turn:
    tid: str
    session: int
    idx: int
    text: str
    image: Optional[str] = None   # image id attached to this turn

    @property
    def time(self) -> Tuple[int, int]:
        return (self.session, self.idx)


@dataclass(frozen=True)
class Question:
    qid: str
    qtype: str                    # current | history | visual
    text: str
    answer: str
    session: int                  # session in which the LAST supporting clue appears
    clue_tids: Tuple[str, ...]


@dataclass
class Session:
    index: int
    turns: List[Turn]


@dataclass
class Conversation:
    cid: str
    sessions: List[Session]
    questions: List[Question]

    def __post_init__(self):
        self.turns: Dict[str, Turn] = {t.tid: t for s in self.sessions for t in s.turns}
        self._by_session: Dict[int, List[Question]] = {}
        for q in self.questions:
            self._by_session.setdefault(q.session, []).append(q)

    def questions_at(self, s: int) -> List[Question]:
        return self._by_session.get(s, [])
