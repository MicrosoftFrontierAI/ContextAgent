"""
LLM Utilities

Centralized utilities for LLM interactions with retry logic,
rate limiting handling, and common patterns.
"""

import time
import json
from typing import Dict, Any, Optional, Callable, List


class LLMRetryConfig:
    """Configuration for retry behavior"""
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay_seconds: int = 60,
        exponential_backoff: bool = False,
        verbose: bool = True
    ):
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.exponential_backoff = exponential_backoff
        self.verbose = verbose


# Default retry configuration
DEFAULT_RETRY_CONFIG = LLMRetryConfig()


def is_rate_limit_error(response: Any = None, exception: Exception = None) -> bool:
    """Check if an error is a rate limit error"""
    # Check response for rate limit indicators
    if response and isinstance(response, dict):
        error = response.get('error', {})
        if isinstance(error, dict):
            error_msg = str(error.get('message', '')).lower()
            error_code = str(error.get('code', '')).lower()
            if any(x in error_msg for x in ['rate', 'limit', 'throttl', 'quota', '429']):
                return True
            if any(x in error_code for x in ['rate', 'limit', 'throttl', '429']):
                return True
    
    # Check exception message
    if exception:
        error_str = str(exception).lower()
        if any(x in error_str for x in ['rate', 'limit', 'throttl', 'quota', '429']):
            return True
    
    return False


def send_request_with_retry(
    llm_client,
    model_name: str,
    request: Dict[str, Any],
    endpoint: str = "chat",
    retry_config: LLMRetryConfig = None
) -> Optional[Dict[str, Any]]:
    """
    Send an LLM request with automatic retry on rate limit errors.
    
    Args:
        llm_client: The LLM client instance (must have send_request method)
        model_name: Model to use
        request: The request payload
        endpoint: API endpoint (default: "chat")
        retry_config: Retry configuration (uses DEFAULT_RETRY_CONFIG if not provided)
    
    Returns:
        Response dict from the LLM, or None if all retries failed
    """
    if retry_config is None:
        retry_config = DEFAULT_RETRY_CONFIG
    
    for attempt in range(retry_config.max_retries + 1):
        try:
            response = llm_client.send_request(
                model_name=model_name,
                request=request,
                endpoint=endpoint
            )
            
            # Check for rate limit in response
            if is_rate_limit_error(response=response):
                if attempt < retry_config.max_retries:
                    delay = retry_config.retry_delay_seconds
                    if retry_config.exponential_backoff:
                        delay = delay * (2 ** attempt)
                    
                    if retry_config.verbose:
                        print(f"  ⏳ Rate limited, waiting {delay}s before retry ({attempt + 1}/{retry_config.max_retries})...")
                    time.sleep(delay)
                    continue
                else:
                    if retry_config.verbose:
                        print(f"  ❌ Rate limit persists after {retry_config.max_retries} retries")
                    return response
            
            return response
            
        except Exception as e:
            if is_rate_limit_error(exception=e):
                if attempt < retry_config.max_retries:
                    delay = retry_config.retry_delay_seconds
                    if retry_config.exponential_backoff:
                        delay = delay * (2 ** attempt)
                    
                    if retry_config.verbose:
                        print(f"  ⏳ Rate limited (exception), waiting {delay}s before retry ({attempt + 1}/{retry_config.max_retries})...")
                    time.sleep(delay)
                    continue
                else:
                    if retry_config.verbose:
                        print(f"  ❌ Rate limit persists after {retry_config.max_retries} retries")
                    raise
            else:
                # Not a rate limit error, re-raise
                raise
    
    return None


class LLMClientWrapper:
    """
    Wrapper around an LLM client that adds retry logic and convenience methods.
    
    Use this wrapper in strategies and benchmarks for consistent error handling.
    """
    
    def __init__(
        self,
        llm_client,
        default_model: str = "dev-gpt-4o-2024-05-13-chat-completions",
        retry_config: LLMRetryConfig = None
    ):
        self.llm_client = llm_client
        self.default_model = default_model
        self.retry_config = retry_config or DEFAULT_RETRY_CONFIG
    
    def send_request(
        self,
        request: Dict[str, Any],
        model_name: str = None,
        endpoint: str = "chat"
    ) -> Optional[Dict[str, Any]]:
        """Send a request with retry logic"""
        return send_request_with_retry(
            llm_client=self.llm_client,
            model_name=model_name or self.default_model,
            request=request,
            endpoint=endpoint,
            retry_config=self.retry_config
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model_name: str = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        tools: List[Dict[str, Any]] = None,
        **kwargs
    ) -> Optional[Dict[str, Any]]:
        """
        Send a chat completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model_name: Model to use (defaults to self.default_model)
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            tools: Optional list of tool definitions
            **kwargs: Additional request parameters
        
        Returns:
            Response dict from the LLM
        """
        request = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs
        }
        
        if tools:
            request["tools"] = tools
        
        return self.send_request(
            request=request,
            model_name=model_name or self.default_model,
            endpoint="chat"
        )
    
    def complete(
        self,
        prompt: str,
        model_name: str = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        **kwargs
    ) -> Optional[str]:
        """
        Simple completion (wraps in chat format).
        
        Returns just the response text, or None if failed.
        """
        response = self.chat(
            messages=[{"role": "user", "content": prompt}],
            model_name=model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        
        if response and 'choices' in response:
            return response['choices'][0].get('message', {}).get('content', '')
        return None


# Singleton pattern for easy access
_global_llm_wrapper: Optional[LLMClientWrapper] = None


def get_llm_wrapper() -> Optional[LLMClientWrapper]:
    """Get the global LLM wrapper instance"""
    return _global_llm_wrapper


def set_llm_wrapper(wrapper: LLMClientWrapper):
    """Set the global LLM wrapper instance"""
    global _global_llm_wrapper
    _global_llm_wrapper = wrapper


def init_llm_wrapper(
    use_dev_capacity: bool = True,
    default_model: str = "dev-gpt-4o-2024-05-13-chat-completions",
    retry_config: LLMRetryConfig = None
) -> LLMClientWrapper:
    """
    Initialize and return an LLM wrapper with the Substrate client.
    
    Args:
        use_dev_capacity: Use dev capacity for Substrate
        default_model: Default model for requests
        retry_config: Retry configuration
    
    Returns:
        LLMClientWrapper instance (also set as global)
    """
    try:
        from Agents.substrate import LLMClient
        llm_client = LLMClient(use_dev_capacity=use_dev_capacity)
        wrapper = LLMClientWrapper(
            llm_client=llm_client,
            default_model=default_model,
            retry_config=retry_config
        )
        set_llm_wrapper(wrapper)
        return wrapper
    except ImportError:
        print("Warning: LLMClient not available")
        return None
