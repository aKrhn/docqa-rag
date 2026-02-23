from dataclasses import dataclass

from openai import AsyncOpenAI

from src.config import settings


SYSTEM_PROMPT = """You are a helpful document assistant. Answer questions based ONLY
on the provided context. If the context doesn't contain enough information to answer,
say so clearly. Always cite which source chunks support your answer."""


@dataclass
class LLMResponse:
    text: str
    tokens_used: int


class LLMService:
    def __init__(self):
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def generate_answer(
        self,
        question: str,
        context_chunks: list[dict],
        conversation_history: list[dict] | None = None,
    ) -> LLMResponse:
        # Format context
        context_parts = []
        for i, chunk in enumerate(context_chunks):
            source = f"[Source {i + 1}, doc: {chunk['document_id']}, chunk: {chunk['chunk_index']}]"
            context_parts.append(f"{source}\n{chunk['text']}")

        context_text = "\n\n---\n\n".join(context_parts)

        # Build messages
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if conversation_history:
            messages.extend(conversation_history)

        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            }
        )

        response = await self._client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        )

        return LLMResponse(
            text=response.choices[0].message.content or "",
            tokens_used=response.usage.total_tokens if response.usage else 0,
        )
