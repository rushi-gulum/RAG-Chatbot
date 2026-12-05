"""
LLM Integration for RAG Pipeline using Groq API with Production-Grade Resilience
Supports multiple models with fallback routing and exponential backoff
"""

import os
import logging
import re
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import List, Dict, Any, Optional
from groq import Groq, RateLimitError
import json
from datetime import datetime, timezone
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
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
        max_tokens: int = 1024,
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
        self.max_tokens = max_tokens
        # Retrieval answers should be stable and grounded rather than creative.
        self.temperature = temperature if temperature is not None else float(
            os.getenv("GROQ_TEMPERATURE", "0.2")
        )
        
        # Get API key
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Groq API key not provided. Set GROQ_API_KEY environment variable or pass api_key parameter."
            )
        
        try:
            # The generation retry policy owns backoff for both response modes.
            self.client = Groq(api_key=self.api_key, max_retries=0)
            logger.info(f"Groq LLM initialized successfully with model: {self.model_name}")
            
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
    
    @retry(
        stop=stop_after_attempt(3),
        wait=_wait_for_generation_retry,
        retry=retry_if_exception_type((Exception,)),
        reraise=True
    )
    def _generate_with_primary(self, messages: List[Dict[str, str]], stream: bool = False) -> Any:
        """Generate response using primary Groq client with exponential backoff"""
        logger.info("Attempting generation with primary Groq client")
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=stream
        )
        return response
    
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
            
            # Extract response
            generated_text = normalize_citations(response.choices[0].message.content)
            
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
                "response": "I couldn't generate an answer right now. Please try again.",
                "sources": self._prepare_sources(retrieved_chunks),
                "model_used": self.model_name,
                "timestamp": datetime.now().isoformat(),
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "error": str(e),
                "llm_failure": True
            }
    
    def _prepare_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Prepare context string from retrieved chunks"""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            text = chunk.get("text", "")
            metadata = chunk.get("metadata", {})
            similarity_score = chunk.get("similarity_score", 0.0)
            
            # Get document information
            filename = metadata.get("filename", "Unknown Document")
            chunk_index = metadata.get("chunk_index", "?")
            
            # Add chunk with source information
            context_parts.append(
                f"**Source {i}** (From: {filename}, Chunk: {chunk_index}, Relevance: {similarity_score:.1%}):\n{text}\n"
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
