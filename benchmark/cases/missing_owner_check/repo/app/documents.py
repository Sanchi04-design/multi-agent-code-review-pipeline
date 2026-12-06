from dataclasses import dataclass, field


@dataclass
class User:
    name: str
    is_admin: bool = False


@dataclass
class Document:
    owner: str
    title: str


@dataclass
class Store:
    docs: dict[int, Document] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def delete(self, user: User, doc_id: int) -> None:
        doc = self.docs.pop(doc_id)
        self.log.append(f"{user.name} deleted {doc.title}")
