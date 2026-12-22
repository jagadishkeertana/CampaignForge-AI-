"""Offline stand-ins for Gemini: embeddings, structured output and tool turns."""
import hashlib
import json

import numpy as np

from campaignforge.llm.tool_types import ToolCall
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.rag.bm25 import tokenize
from campaignforge.rag.errors import EmbeddingError

# A blueprint draft that deliberately invents claims: the grounding step must remove them.
HALLUCINATED = {
    "campaign_name": "Zentrova Flow 99.99% uptime launch",
    "objective": "lead_generation", "duration_days": 14, "total_budget_usd": 5000.0,
    "target_audience": {
        "persona": "Operations leaders", "industry": "B2B SaaS", "company_size": "50-500 employees",
        "pain_points": ["Manual handoffs between teams", "Our tool cuts costs by 40%"],
    },
    "channel_split": {"youtube_pct": 30, "instagram_pct": 20, "linkedin_pct": 50},
    "creative_briefs": [
        {"platform": p, "headline": "Salesforce sync with 99.99% uptime",
         "primary_text": "Zentrova Flow integrates with Salesforce. It reduces operational costs by 40%.",
         "cta": "Book a demo", "visual_prompt": "A calm modern office, soft blue light."}
        for p in ("linkedin", "instagram", "youtube")
    ],
    "assumptions": ["Budget assumed to be 5000 USD."],
}


# One headline per platform, as the writer guidance asks (Phase B fix 4: the critic now fails a
# headline that two platforms of one campaign share; before, this fake gave all three the same one).
HEADLINES = {"linkedin": "Rethink your team handoffs", "instagram": "Where does work get stuck?",
             "youtube": "Stop chasing updates by hand"}
# One call to action per platform, for the same reason (Phase C fix 10: a shared CTA fails).
CTAS = {"linkedin": "Book a workflow demo", "instagram": "Book a demo for your team",
        "youtube": "Book a process demo"}


def writer_reply(fact_ids, **override):
    copies = []
    for platform in ("linkedin", "instagram", "youtube"):
        copy = {
            "platform": platform, "headline": HEADLINES[platform],
            "hook": "Still chasing updates by hand?",
            "body": ["Are manual handoffs slowing your team down?", "See how your week could look."],
            "description": "Explore a calmer way to run operations.",
            "hashtags": ["#Operations", "#B2B", "#FreeForever"],
            "fact_ids": fact_ids, "cta": CTAS[platform],
        }
        copy.update(override)
        copies.append(copy)
    return {"copies": copies}


class FakeEmbedder:
    name = "fake:64"

    def __init__(self, fail_query=False):
        self.fail_query, self.embedded, self.queries = fail_query, [], []

    def _vec(self, text):
        v = np.full(64, 0.01, dtype="float32")
        for token in tokenize(text):
            v[hashlib.sha256(token.encode()).digest()[0] % 64] += 1
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        self.embedded += texts
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        self.queries.append(text)
        if self.fail_query:
            raise EmbeddingError("quota")
        return self._vec(text)


class FakeGemini:
    """Answers the blueprint call, the copy-writer call, then agent tool turns."""

    name, model = "fake", "fake-model"

    def __init__(self, copy=None, blueprint=None, turns=()):
        self.blueprint = blueprint or HALLUCINATED
        self.copy = copy
        self.turns = list(turns)
        self.writer_prompts, self.agent_messages = [], []

    def stream(self, prompt, *, system=None, **_):
        if "marketing strategist" in (system or ""):
            reply = json.dumps(self.blueprint)
        else:
            self.writer_prompts.append(prompt)
            if isinstance(self.copy, Exception):
                raise self.copy
            if self.copy is None:
                facts = [f["id"] for f in json.loads(prompt.split("\n\nYour previous")[0])["facts"]]
                reply = json.dumps(writer_reply(facts[:3]))
            else:
                reply = self.copy if isinstance(self.copy, str) else json.dumps(self.copy)
        yield StreamChunk(text=reply, usage=Usage())

    def generate_turn(self, messages, tools, *, system=None):
        self.agent_messages.append(list(messages))
        if self.turns:
            return self.turns.pop(0)
        return ModelTurn(Message(role="model", text="No research was run."), (), Usage())


def tool_turn(name, **args):
    return ModelTurn(Message(role="model"), (ToolCall(name=name, args=args, id=name),), Usage())
