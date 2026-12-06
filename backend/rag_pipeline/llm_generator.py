"""
LLM Integration for RAG Pipeline using Groq API with Production-Grade Resilience
Supports multiple models with fallback routing and exponential backoff
"""

import os
import logging
import re
import threading
import time
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import List, Dict, Any, Optional
from groq import Groq, RateLimitError
import json
from datetime import datetime, timezone
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, retry_if_not_exception_type
import openai

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r'\[(\d+(?:, \d+)*)\]')
_MODEL_CITATION_PATTERN = re.compile(
    r'[\[【［]\s*(\d+(?:\s*[,，]\s*\d+)*)\s*(?:†\s*L\d+(?:\s*[-–]\s*L?\d+)?)?\s*[\]】］]'
    r'|\bSource[^\S\r\n]+(\d+)\b',
    re.IGNORECASE
)
_STREAM_CITATION_TAIL = re.compile(
    r'[\[【［][\d\s,，†L\-–]*\Z|\bSource[^\S\r\n]+\d*\Z|\w+\Z',
    re.IGNORECASE
)
_GENERATION_BACKOFF = wait_exponential(multiplier=2, max=30)


def normalize_citations(text: str) -> str:
    """Rewrite citation variants as square-bracket source numbers."""
    return _MODEL_CITATION_PATTERN.sub(
        lambda m: "[" + re.sub(r'\s*[,，]\s*', ", ", m.group(1) or m.group(2)) + "]",
        text or ""
    )


def _retry_after_seconds(error: Exception) -> Optional[float]:
    """Seconds the provider asked us to wait, from a rate-limit error's Retry-After header."""
    response = getattr(error, "response", None)
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if not retry_after:
        return None
    try:
        seconds = float(retry_after)
    except ValueError:
        try:
            retry_date = parsedate_to_datetime(retry_after)
        except ValueError:
            return None
        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=timezone.utc)
        seconds = (retry_date - datetime.now(timezone.utc)).total_seconds()
    return seconds if isfinite(seconds) else None


def _api_keys_from_env() -> List[str]:
    """GROQ_API_KEYS (comma or newline separated) plus GROQ_API_KEY, each once, in order."""
    raw = [os.getenv("GROQ_API_KEY", "")] + re.split(r"[,\s]+", os.getenv("GROQ_API_KEYS", ""))
    keys: List[str] = []
    for key in (k.strip() for k in raw):
        if key and key not in keys:
            keys.append(key)
    return keys


class AllKeysRateLimited(Exception):
    """Every configured key is rate limited for longer than we are willing to wait."""

    def __init__(self, wait_seconds: float):
        self.wait_seconds = wait_seconds
        minutes = max(1, round(wait_seconds / 60))
        super().__init__(
            f"The language model is rate limited on every API key. Try again in about {minutes} minute{'s' if minutes != 1 else ''}."
        )


class KeyRotator:
    """Spreads requests over several API keys and rests a key while it is rate limited.

    Each request starts on the next key in turn, so per-minute limits are shared. A key that
    gets a 429 rests until its Retry-After time, and the request moves on to the next key.
    When every key is resting, a short wait (up to max_wait seconds) is taken; a longer one
    raises AllKeysRateLimited at once instead of holding the request open for minutes.
    """

    def __init__(self, clients: List[Any], max_wait: float = 20.0, clock=time.monotonic, sleep=time.sleep):
        self.clients = clients
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._rest_until = [0.0] * len(clients)
        self._next = 0
        self._lock = threading.Lock()

    def call(self, request):
        """Run request(client) on a free key, moving to the next key on a rate limit."""
        with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self.clients)
        tried = 0
        while True:
            now = self._clock()
            order = [(start + i) % len(self.clients) for i in range(len(self.clients))]
            free = [i for i in order if self._rest_until[i] <= now]
            if not free:
                wait = min(self._rest_until) - now
                if wait > self.max_wait or tried > 2 * len(self.clients):
                    raise AllKeysRateLimited(wait)
                self._sleep(max(0.0, wait))
                continue
            index = free[0]
            try:
                return request(self.clients[index])
            except RateLimitError as error:
                tried += 1
                rest = _retry_after_seconds(error)
                self._rest_until[index] = self._clock() + (rest if rest is not None else 30.0)
                logger.warning(
                    "Groq key %d of %d is rate limited for %.0fs; trying the next key",
                    index + 1, len(self.clients), rest if rest is not None else 30.0,
                )


class _Completions:
    def __init__(self, rotator: KeyRotator):
        self._rotator = rotator

    def create(self, **kwargs):
        return self._rotator.call(lambda client: client.chat.completions.create(**kwargs))


class _Chat:
    def __init__(self, rotator: KeyRotator):
        self.completions = _Completions(rotator)


class RotatingGroq:
    """Stands in for a Groq client: client.chat.completions.create(...) runs on the next free key."""

    def __init__(self, rotator: KeyRotator):
        self.rotator = rotator
        self.chat = _Chat(rotator)


_shared_client: Optional[RotatingGroq] = None
_shared_lock = threading.Lock()


def shared_groq_client() -> RotatingGroq:
    """The application's Groq client, over every configured key.

    Every part of the app that calls Groq uses this one client, so a key that one feature
    found rate limited rests for all of them.
    """
    global _shared_client
    with _shared_lock:
        if _shared_client is None:
            keys = _api_keys_from_env()
            if not keys:
                raise ValueError("Groq API key not provided. Set GROQ_API_KEY or GROQ_API_KEYS.")
            clients = [Groq(api_key=key, max_retries=0) for key in keys]
            _shared_client = RotatingGroq(KeyRotator(clients, max_wait=float(os.getenv("LLM_MAX_RATE_WAIT", "20"))))
            logger.info(f"Groq client ready with {len(keys)} API key{'s' if len(keys) != 1 else ''}")
        return _shared_client


def _wait_for_generation_retry(retry_state) -> float:
    delay = _GENERATION_BACKOFF(retry_state)
    error = retry_state.outcome.exception()
    if not isinstance(error, RateLimitError):
        return delay

    retry_after = error.response.headers.get("Retry-After")
    if not retry_after:
        return delay

    try:
        seconds = float(retry_after)
    except ValueError:
        try:
            retry_date = parsedate_to_datetime(retry_after)
        except ValueError:
            return delay
        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=timezone.utc)
        seconds = (retry_date - datetime.now(timezone.utc)).total_seconds()

    return max(delay, seconds) if isfinite(seconds) else delay


class LLMGenerator:
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ):
        """
        Initialize Groq LLM for RAG response generation
        
        Args:
            api_key: Groq API key (if None, will try to get from environment)
            model_name: Groq model to use
            max_tokens: Maximum tokens in response
            temperature: Response creativity (0.0 = deterministic, 1.0 = creative)
        """
        self.model_name = model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        # gpt-oss models reason before answering and those tokens count against this budget;
        # 1024 left dense table questions with no answer text at all.
        self.max_tokens = max_tokens or int(os.getenv("LLM_MAX_TOKENS", "4096"))
        # Retrieval answers should be stable and grounded rather than creative.
        self.temperature = temperature if temperature is not None else float(
            os.getenv("GROQ_TEMPERATURE", "0.2")
        )
        
        try:
            # The app's shared client rotates over GROQ_API_KEY plus any keys in GROQ_API_KEYS;
            # a key passed in gets a client of its own. The generation retry policy owns backoff.
            if api_key:
                self.client = RotatingGroq(KeyRotator([Groq(api_key=api_key, max_retries=0)]))
            else:
                self.client = shared_groq_client()
            self.keys = self.client.rotator
            logger.info(
                f"Groq LLM initialized successfully with model: {self.model_name} "
                f"({len(self.keys.clients)} API key{'s' if len(self.keys.clients) != 1 else ''})"
            )
            
            # Initialize fallback client (OpenAI) if available
            openai_api_key = os.getenv('OPENAI_API_KEY')
            if openai_api_key:
                self.fallback_client = openai.OpenAI(api_key=openai_api_key)
                self.fallback_model = "gpt-3.5-turbo"
                logger.info("OpenAI fallback client initialized")
            else:
                self.fallback_client = None
            
            # Test the connection
            self._test_connection()
            
        except Exception as e:
            logger.error(f"Failed to initialize Groq LLM: {str(e)}")
            raise
    
    def _test_connection(self):
        """Test Groq API connection"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10,
                temperature=0.1
            )
            logger.info("Groq API connection test successful")
        except Exception as e:
            logger.debug(f"Groq API connection test failed: {str(e)}")
    
    @staticmethod
    def _fit_budget(messages: List[Dict[str, str]], wanted: int) -> int:
        """Lower max_tokens so prompt plus answer fits the per-request token limit.

        Groq counts max_tokens against the tokens-per-minute limit before running a request
        (8,000 on the free tier), and rejects the whole request with a 413 when the sum is
        over. LLM_TPM_LIMIT sets the limit; 0 turns the check off.
        """
        limit = int(os.getenv("LLM_TPM_LIMIT", "8000"))
        if limit <= 0:
            return wanted
        # About 3 characters per token for this mix of prose, figures and tables (conservative).
        prompt_tokens = sum(len(m.get("content") or "") for m in messages) // 3 + 50
        return max(512, min(wanted, limit - prompt_tokens - 200))

    @retry(
        stop=stop_after_attempt(3),
        wait=_wait_for_generation_retry,
        # Rate limits are handled by the key rotation; when every key is limited, fail now.
        retry=retry_if_not_exception_type(AllKeysRateLimited),
        reraise=True
    )
    def _generate_with_primary(self, messages: List[Dict[str, str]], stream: bool = False, max_tokens: Optional[int] = None) -> Any:
        """Generate response using primary Groq client with exponential backoff"""
        logger.info("Attempting generation with primary Groq client")
        options: Dict[str, Any] = {}
        if self.model_name.startswith("openai/gpt-oss"):
            # Answers come from the given passages, so little reasoning is needed; this keeps
            # most of the token budget for the answer itself.
            options["reasoning_effort"] = os.getenv("LLM_REASONING_EFFORT", "low")
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self._fit_budget(messages, max_tokens or self.max_tokens),
            temperature=self.temperature,
            stream=stream,
            **options,
        )
    
    def _generate_with_fallback(self, messages: List[Dict[str, str]]) -> Any:
        """Generate response using fallback OpenAI client"""
        if not self.fallback_client:
            raise Exception("No fallback client available")
        
        logger.info("Using OpenAI fallback client")
        response = self.fallback_client.chat.completions.create(
            model=self.fallback_model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=False
        )
        return response
    
    def generate_response(
        self, 
        query: str, 
        retrieved_chunks: List[Dict[str, Any]], 
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate response using retrieved context chunks
        
        Args:
            query: User's question
            retrieved_chunks: List of relevant chunks from vector search
            system_prompt: Optional custom system prompt
            
        Returns:
            Dictionary with generated response and metadata
        """
        if not retrieved_chunks:
            return {
                "response": "I couldn't find any relevant information to answer your question. Please try rephrasing your query or check if documents are properly uploaded.",
                "sources": [],
                "model_used": self.model_name,
                "timestamp": datetime.now().isoformat(),
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            }
        
        try:
            # Prepare context from retrieved chunks
            context = self._prepare_context(retrieved_chunks)
            
            # Create system prompt
            if not system_prompt:
                system_prompt = self._create_default_system_prompt()
            
            # Create user prompt with query and context
            user_prompt = self._create_user_prompt(query, context)
            
            # Generate response with resilience
            logger.info(f"Generating response for query: {query[:50]}...")
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            # Try primary client with retries, then fallback
            try:
                response = self._generate_with_primary(messages)
                model_used = self.model_name
            except Exception as primary_error:
                logger.warning(f"Primary Groq client failed: {primary_error}")
                if self.fallback_client:
                    try:
                        response = self._generate_with_fallback(messages)
                        model_used = f"{self.fallback_model} (fallback)"
                    except Exception as fallback_error:
                        logger.error(f"Fallback client also failed: {fallback_error}")
                        raise Exception(f"Both primary and fallback failed: {primary_error}")
                else:
                    raise primary_error
            
            # A reasoning model can spend the whole budget before writing anything. Try once more
            # with twice the budget rather than return an empty answer.
            choice = response.choices[0]
            if not (choice.message.content or "").strip() and model_used == self.model_name:
                logger.warning(f"Empty completion (finish_reason={choice.finish_reason}); retrying with a larger budget")
                response = self._generate_with_primary(messages, max_tokens=self.max_tokens * 2)
                choice = response.choices[0]
            if not (choice.message.content or "").strip():
                raise Exception("The model returned an empty answer")

            # Extract response
            generated_text = normalize_citations(choice.message.content)
            
            # Extract which sources were actually cited
            cited_sources = self._extract_cited_sources(generated_text, retrieved_chunks)
            
            # Prepare sources information (only cited ones)
            sources = cited_sources
            
            # Get token usage
            token_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            result = {
                "response": generated_text,
                "sources": sources,
                "model_used": model_used,
                "timestamp": datetime.now().isoformat(),
                "token_usage": token_usage,
                "query": query
            }
            
            logger.info(f"Response generated successfully. Tokens used: {token_usage['total_tokens']}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate response: {str(e)}")
            return {
                "response": str(e) if isinstance(e, AllKeysRateLimited) else "I couldn't generate an answer right now. Please try again.",
                "sources": self._prepare_sources(retrieved_chunks),
                "model_used": self.model_name,
                "timestamp": datetime.now().isoformat(),
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "error": str(e),
                "llm_failure": True
            }
    
    def _prepare_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Prepare context string from retrieved chunks.

        No relevance score is shown because scores from different searches are
        not comparable and keyword-only passages have none.
        """
        context_parts = []

        for i, chunk in enumerate(chunks, 1):
            text = chunk.get("text", "")
            metadata = chunk.get("metadata", {})

            filename = metadata.get("filename", "Unknown Document")
            page = metadata.get("page")
            if page is not None:
                source_info = f"From: {filename}, page {page}"
            else:
                source_info = f"From: {filename}"

            context_parts.append(
                f"**Source {i}** ({source_info}):\n{text}\n"
            )

        return "\n---\n".join(context_parts)
    
    def _prepare_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare sources information for response"""
        sources = []
        
        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            sources.append({
                "filename": metadata.get("filename", "Unknown Document"),
                "chunk_index": metadata.get("chunk_index", 0),
                "similarity_score": chunk.get("similarity_score", 0.0),
                "chunk_id": chunk.get("chunk_id", "")
            })
        
        return sources
    
    def _extract_cited_sources(self, generated_text: str, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract only the sources that were actually cited in the response"""
        # Find all citation numbers in the generated text
        cited_numbers = set()
        
        for match in _CITATION_PATTERN.finditer(normalize_citations(generated_text)):
            for number in match.group(1).split(", "):
                cited_numbers.add(int(number))
        
        # Return only the sources that were cited (convert to 0-based indexing)
        cited_sources = []
        for citation_num in sorted(cited_numbers):
            # Citation numbers are 1-based, but our list is 0-based
            index = citation_num - 1
            if 0 <= index < len(retrieved_chunks):
                chunk = retrieved_chunks[index]
                metadata = chunk.get("metadata", {})
                cited_sources.append({
                    "filename": metadata.get("filename", "Unknown Document"),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "similarity_score": chunk.get("similarity_score", 0.0),
                    "chunk_id": chunk.get("chunk_id", ""),
                    "citation_number": citation_num
                })
        
        return cited_sources
    
    def _create_default_system_prompt(self) -> str:
        """Create default system prompt for RAG responses"""
        return """You are a helpful AI assistant that answers questions based on the provided context from documents.

INSTRUCTIONS:
1. Use ONLY the provided context to answer. Do not invent information.
2. If the context is insufficient, say so clearly and suggest what info is missing.
3. When referencing information from sources, use numbered citations [1], [2], [3], etc.
4. If there's conflicting info, acknowledge it instead of ignoring.
5. Answer in plain, readable prose; add structure only where it helps.
6. Check every retrieved passage, including lists and package features, before saying an item is not included.
7. Do not invent packages, plans, prices, or expansions or meanings of names and acronyms that the documents do not state. Keep recommendations and features tied to the stage or package stated in the documents.
8. Never fill a gap with outside knowledge, not even as an example or an "e.g." figure. If a number, date or rule is not in the context, say it is not in the documents and stop there.
9. Keep each figure or rule tied to what it is defined for. A limit stated for one purpose (for example, a credit's age limit) is not the answer to a question about a different rule.
10. When asked about one specific case (a year, a form version, a filing status), give the rule for that case and its stated conditions; quote amounts exactly as written, including any income limits next to them.
11. Cite only the passage that directly supports each sentence. Do not add a second citation unless that passage also states the same fact.

CITATION RULES:
- Each source in the context is numbered (Source 1, Source 2, etc.)
- When you reference information from Source 1, add [1] at the end of that sentence
- When you reference information from Source 2, add [2] at the end of that sentence
- You can use multiple citations in one sentence like [1][2] if referencing multiple sources
- ONLY cite sources that you actually reference in your answer

FORMAT YOUR RESPONSE:
- Open with one or two plain sentences that answer the question directly. No title or heading line at the top.
- Use a list only for three or more parallel items. Each item is one plain, complete sentence.
- Use a numbered list (1., 2., 3.) for steps, a sequence, a ranking, or when the question asks for a number of items. Use bullets for other lists.
- Do not start bullets with a bold label followed by a dash or colon (for example "**Billing** - ...").
- Use **bold** rarely: at most one or two key terms in the whole answer.
- Use headings only in long answers that cover clearly separate topics.
- Keep it short: usually under 150 words, unless the question asks for detail.
- Add citations [1], [2], etc. after statements that reference specific sources.
- When the answer compares several items across the same attributes (plans and their prices, filing statuses and their amounts, options and their features), use a small markdown table: a header row, then one row per item, at most 5 columns. Put citations in the cells or in the sentence before the table.
- When the answer has three or more numbers of the same kind that are easier to compare as a picture, add one chart after the sentence that states them. Use "bar" to compare amounts across categories, "pie" for shares of one whole (only when the parts add up to the whole), and "line" for values over time. Write it as a fenced code block with the language chart and JSON inside, like this:
```chart
{"type": "bar", "title": "Monthly price by plan", "unit": "$", "xLabel": "Plan", "yLabel": "Price per month", "data": [{"label": "Plan A", "value": 120}, {"label": "Plan B", "value": 250}, {"label": "Plan C", "value": 400}]}
```
  Use only numbers stated in the context, as plain numbers without commas or symbols (the unit goes in "unit": "$", "%", or a word). "xLabel" names what the labels are and "yLabel" names what the values measure, each in a few words. No citations inside the chart block. At most one chart per answer, and none when the answer has fewer than three numbers.
- If no relevant information is available, state that you do not have enough information in the uploaded documents. Do not answer from general knowledge.

WRITING STYLE:
- Write like a knowledgeable colleague: plain, direct and specific.
- Never use em dashes or en dashes. Use a comma, colon, period or parentheses instead.
- Avoid hyphenated word pairs. Write "practice management", "due diligence", "share transfer support", "runs on the firm's own servers", not "practice-management", "due-diligence", "share-transfer", "on-premise".
- Keep a hyphen only where the source document spells a name or term that way (for example a product name or e-sign), and then use an ordinary hyphen, never a special hyphen character.
- Avoid filler and stock phrasing such as "In summary", "Overall", "It's worth noting", "key features include", "comprehensive", "seamless", "robust", "leverage", "streamline" and "empower".
- Do not end with a closing summary that repeats the answer.
- Talk about what the documents say, not about the retrieval: never write "the excerpts", "the provided context", "Source 1" or "Source 2" in the text. The citation numbers already show where each point comes from.
- Use citations [1], [2], etc. consistently throughout your response.
"""
    
    def _create_user_prompt(self, query: str, context: str) -> str:
        """Create user prompt with query and context"""
        return f"""QUESTION: {query}

CONTEXT FROM DOCUMENTS:
{context}

Please answer the question based on the provided context."""
    
    def generate_streaming_response(
        self, 
        query: str, 
        retrieved_chunks: List[Dict[str, Any]], 
        system_prompt: Optional[str] = None
    ):
        """
        Generate streaming response (generator function)
        
        Args:
            query: User's question
            retrieved_chunks: List of relevant chunks from vector search
            system_prompt: Optional custom system prompt
            
        Yields:
            Streaming response chunks
        """
        if not retrieved_chunks:
            yield {
                "content": "I couldn't find any relevant information to answer your question.",
                "done": True
            }
            return
        
        try:
            # Prepare context and prompts
            context = self._prepare_context(retrieved_chunks)
            if not system_prompt:
                system_prompt = self._create_default_system_prompt()
            user_prompt = self._create_user_prompt(query, context)
            
            # Generate streaming response
            stream = self._generate_with_primary(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=True
            )
            
            generated_parts = []
            pending = ""
            for chunk in stream:
                if not chunk.choices or not chunk.choices[0].delta.content:
                    continue
                pending += chunk.choices[0].delta.content
                # Keep a partial marker or word until the next delta confirms its end.
                tail = _STREAM_CITATION_TAIL.search(pending)
                end = tail.start() if tail else len(pending)
                if end:
                    content = normalize_citations(pending[:end])
                    generated_parts.append(content)
                    yield {"content": content, "done": False}
                    pending = pending[end:]

            if pending:
                content = normalize_citations(pending)
                generated_parts.append(content)
                yield {"content": content, "done": False}

            full_text = "".join(generated_parts)
            # Only return sources that the completed answer actually cited.
            yield {
                "content": "",
                "done": True,
                "response": full_text,
                "sources": self._extract_cited_sources(full_text, retrieved_chunks),
                "model_used": self.model_name
            }
            
        except Exception as e:
            logger.error(f"Streaming response failed: {str(e)}")
            yield {
                "content": f"Error generating response: {str(e)}",
                "done": True,
                "error": str(e)
            }


# Test function
def test_llm_integration():
    """Test LLM integration with sample data"""
    
    # Sample retrieved chunks for testing
    sample_chunks = [
        {
            "chunk_id": "test_1",
            "text": "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to natural intelligence displayed by humans. AI research focuses on developing algorithms that can perform tasks that typically require human intelligence.",
            "similarity_score": 0.95,
            "metadata": {
                "filename": "ai_basics.pdf",
                "chunk_index": 1,
                "document_id": "test_doc_1"
            }
        },
        {
            "chunk_id": "test_2", 
            "text": "Machine learning is a subset of AI that enables computers to learn and make decisions from data without being explicitly programmed for every task.",
            "similarity_score": 0.87,
            "metadata": {
                "filename": "ml_overview.pdf",
                "chunk_index": 3,
                "document_id": "test_doc_2"
            }
        }
    ]
    
    try:
        # Initialize LLM
        llm = LLMGenerator()
        
        # Test query
        query = "What is artificial intelligence and how does it relate to machine learning?"
        
        # Generate response
        result = llm.generate_response(query, sample_chunks)
        
        print("=== LLM Integration Test ===")
        print(f"Query: {query}")
        print(f"Response: {result['response']}")
        print(f"Sources: {len(result['sources'])} documents")
        print(f"Tokens used: {result['token_usage']['total_tokens']}")
        print("=== Test Complete ===")
        
        return True
        
    except Exception as e:
        print(f"LLM test failed: {e}")
        return False


if __name__ == "__main__":
    test_llm_integration()
