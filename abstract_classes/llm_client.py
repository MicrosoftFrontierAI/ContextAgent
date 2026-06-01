"""
Abstract LLM Client

Base class for LLM interactions with built-in retry logic,
rate limiting handling, and common patterns.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Callable
import time
import json


@dataclass
class LLMRetryConfig:
    """Configuration for retry behavior"""
    max_retries: int = 3
    retry_delay_seconds: int = 60
    exponential_backoff: bool = False
    max_delay_seconds: int = 300
    verbose: bool = True
    
    # Error patterns to retry on
    retry_on_patterns: List[str] = field(default_factory=lambda: [
        'rate', 'limit', 'throttl', 'quota', '429', 'overload', 'capacity'
    ])


@dataclass
class LLMConfig:
    """Configuration for LLM client"""
    default_model: str = "gpt-4"
    default_max_tokens: int = 2048
    default_temperature: float = 0.0
    
    # Retry settings
    retry_config: LLMRetryConfig = field(default_factory=LLMRetryConfig)
    
    # Request defaults
    request_defaults: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryTurn:
    """A single turn in a conversation trajectory"""
    turn_number: int
    role: str  # 'user', 'assistant', 'tool'
    content: str
    
    # For assistant turns with tool calls
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    
    # For tool turns
    tool_name: str = ""
    tool_call_id: str = ""
    tool_arguments: Dict[str, Any] = field(default_factory=dict)
    
    # Token usage for this turn
    input_tokens: int = 0
    output_tokens: int = 0
    
    # Timing
    timestamp: str = ""
    latency_ms: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'turn_number': self.turn_number,
            'role': self.role,
            'content': self.content,
            'tool_calls': self.tool_calls,
            'tool_name': self.tool_name,
            'tool_call_id': self.tool_call_id,
            'tool_arguments': self.tool_arguments,
            'input_tokens': self.input_tokens,
            'output_tokens': self.output_tokens,
            'timestamp': self.timestamp,
            'latency_ms': self.latency_ms
        }


@dataclass
class Trajectory:
    """Full conversation trajectory with all turns and metadata"""
    turns: List[TrajectoryTurn] = field(default_factory=list)
    
    # Aggregates
    total_turns: int = 0
    total_tool_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: float = 0.0
    
    # Metadata
    model: str = ""
    start_timestamp: str = ""
    end_timestamp: str = ""
    
    # Initial context
    system_prompt: str = ""
    initial_context: str = ""
    question: str = ""
    
    # Final answer
    final_answer: str = ""
    
    def add_turn(self, turn: TrajectoryTurn):
        """Add a turn to the trajectory"""
        self.turns.append(turn)
        self.total_turns = len(self.turns)
        if turn.tool_calls:
            self.total_tool_calls += len(turn.tool_calls)
        if turn.role == 'tool':
            pass  # Tool responses don't add to tool call count
        self.total_input_tokens += turn.input_tokens
        self.total_output_tokens += turn.output_tokens
        self.total_latency_ms += turn.latency_ms
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'turns': [t.to_dict() for t in self.turns],
            'total_turns': self.total_turns,
            'total_tool_calls': self.total_tool_calls,
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_latency_ms': self.total_latency_ms,
            'model': self.model,
            'start_timestamp': self.start_timestamp,
            'end_timestamp': self.end_timestamp,
            'system_prompt': self.system_prompt,
            'initial_context': self.initial_context[:500] + '...' if len(self.initial_context) > 500 else self.initial_context,
            'question': self.question,
            'final_answer': self.final_answer
        }


@dataclass
class LLMResponse:
    """Standardized LLM response"""
    content: str
    
    # Token usage
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    
    # Tool calls (if any)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    
    # Raw response
    raw_response: Dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    model: str = ""
    finish_reason: str = ""
    
    # Trajectory (for multi-turn conversations)
    trajectory: Trajectory = None


class AbstractLLMClient(ABC):
    """
    Abstract base class for LLM clients.
    
    Provides:
    - Standardized interface for chat completions
    - Built-in retry logic for rate limiting
    - Token counting and tracking
    - Tool call handling
    
    Subclasses must implement:
    - _send_request(): Send request to the LLM API
    
    Optional overrides:
    - _is_rate_limit_error(): Custom rate limit detection
    - _parse_response(): Custom response parsing
    """
    
    def __init__(self, config: LLMConfig = None):
        """
        Initialize LLM client.
        
        Args:
            config: LLM configuration
        """
        self.config = config or LLMConfig()
        self._request_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
    
    @abstractmethod
    def _send_request(
        self,
        request: Dict[str, Any],
        model: str,
        endpoint: str = "chat"
    ) -> Dict[str, Any]:
        """
        Send request to the LLM API.
        
        Args:
            request: Request payload
            model: Model name
            endpoint: API endpoint
            
        Returns:
            Raw API response dict
        """
        pass
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        max_tokens: int = None,
        temperature: float = None,
        tools: List[Dict[str, Any]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of message dicts
            model: Model to use
            max_tokens: Maximum response tokens
            temperature: Sampling temperature
            tools: Tool definitions
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse with content and metadata
        """
        model = model or self.config.default_model
        max_tokens = max_tokens or self.config.default_max_tokens
        temperature = temperature if temperature is not None else self.config.default_temperature
        
        request = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self.config.request_defaults,
            **kwargs
        }
        
        if tools:
            request["tools"] = tools
        
        response = self._send_with_retry(request, model, "chat")
        return self._parse_response(response, model)
    
    def complete(
        self,
        prompt: str,
        model: str = None,
        max_tokens: int = None,
        temperature: float = None,
        **kwargs
    ) -> str:
        """
        Simple completion (wraps in chat format).
        
        Returns just the response text.
        """
        response = self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        return response.content
    
    def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict], str],
        model: str = None,
        max_turns: int = 10,
        track_trajectory: bool = True,
        **kwargs
    ) -> LLMResponse:
        """
        Chat with automatic tool execution and trajectory logging.
        
        Args:
            messages: Initial messages
            tools: Tool definitions
            tool_executor: Function to execute tools
            model: Model to use
            max_turns: Maximum conversation turns
            track_trajectory: Whether to track full conversation trajectory
            **kwargs: Additional parameters
            
        Returns:
            Final LLMResponse after tool execution (includes trajectory if tracked)
        """
        from datetime import datetime
        
        model = model or self.config.default_model
        current_messages = list(messages)
        turn_number = 0
        
        # Initialize trajectory
        trajectory = None
        if track_trajectory:
            trajectory = Trajectory(
                model=model,
                start_timestamp=datetime.now().isoformat()
            )
            
            # Capture initial context from messages
            for msg in messages:
                if msg.get('role') == 'system':
                    trajectory.system_prompt = msg.get('content', '')
                elif msg.get('role') == 'user':
                    content = msg.get('content', '')
                    # First user message is typically context, last is question
                    if not trajectory.initial_context:
                        trajectory.initial_context = content
                    trajectory.question = content
            
            # Log initial messages
            for msg in messages:
                turn = TrajectoryTurn(
                    turn_number=turn_number,
                    role=msg.get('role', 'user'),
                    content=msg.get('content', ''),
                    timestamp=datetime.now().isoformat()
                )
                trajectory.add_turn(turn)
                turn_number += 1
        
        for loop_turn in range(max_turns):
            start_time = time.time()
            
            response = self.chat(
                messages=current_messages,
                tools=tools,
                model=model,
                **kwargs
            )
            
            latency_ms = (time.time() - start_time) * 1000
            
            # Log assistant response
            if track_trajectory and trajectory:
                assistant_turn = TrajectoryTurn(
                    turn_number=turn_number,
                    role='assistant',
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    timestamp=datetime.now().isoformat(),
                    latency_ms=latency_ms
                )
                trajectory.add_turn(assistant_turn)
                turn_number += 1
            
            if not response.tool_calls:
                # Final response - no more tool calls
                if track_trajectory and trajectory:
                    trajectory.final_answer = response.content or ""
                    trajectory.end_timestamp = datetime.now().isoformat()
                    response.trajectory = trajectory
                return response
            
            # Add assistant message with tool calls
            current_messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": response.tool_calls
            })
            
            # Execute tools
            for tool_call in response.tool_calls:
                tool_name = tool_call.get('function', {}).get('name', '')
                try:
                    args = json.loads(tool_call.get('function', {}).get('arguments', '{}'))
                except json.JSONDecodeError:
                    args = {}
                
                tool_start = time.time()
                result = tool_executor(tool_name, args)
                tool_latency = (time.time() - tool_start) * 1000
                
                current_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.get('id', ''),
                    "content": result
                })
                
                # Log tool execution
                if track_trajectory and trajectory:
                    tool_turn = TrajectoryTurn(
                        turn_number=turn_number,
                        role='tool',
                        content=result,
                        tool_name=tool_name,
                        tool_call_id=tool_call.get('id', ''),
                        tool_arguments=args,
                        timestamp=datetime.now().isoformat(),
                        latency_ms=tool_latency
                    )
                    trajectory.add_turn(tool_turn)
                    turn_number += 1
        
        # Max turns reached, get final response without tools
        start_time = time.time()
        response = self.chat(
            messages=current_messages + [
                {"role": "user", "content": "Please provide your final answer now."}
            ],
            model=model,
            **kwargs
        )
        latency_ms = (time.time() - start_time) * 1000
        
        # Log final forced response
        if track_trajectory and trajectory:
            # Log the forced user message
            forced_user_turn = TrajectoryTurn(
                turn_number=turn_number,
                role='user',
                content="Please provide your final answer now.",
                timestamp=datetime.now().isoformat()
            )
            trajectory.add_turn(forced_user_turn)
            turn_number += 1
            
            # Log final assistant response
            final_turn = TrajectoryTurn(
                turn_number=turn_number,
                role='assistant',
                content=response.content or "",
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                timestamp=datetime.now().isoformat(),
                latency_ms=latency_ms
            )
            trajectory.add_turn(final_turn)
            
            trajectory.final_answer = response.content or ""
            trajectory.end_timestamp = datetime.now().isoformat()
            response.trajectory = trajectory
        
        return response
    
    def _send_with_retry(
        self,
        request: Dict[str, Any],
        model: str,
        endpoint: str
    ) -> Dict[str, Any]:
        """Send request with retry logic"""
        retry_config = self.config.retry_config
        
        for attempt in range(retry_config.max_retries + 1):
            try:
                response = self._send_request(request, model, endpoint)
                
                # Check for rate limit in response
                if self._is_rate_limit_error(response=response):
                    if attempt < retry_config.max_retries:
                        delay = self._get_retry_delay(attempt, retry_config)
                        if retry_config.verbose:
                            print(f"  ⏳ Rate limited, waiting {delay}s ({attempt + 1}/{retry_config.max_retries})...")
                        time.sleep(delay)
                        continue
                
                self._request_count += 1
                return response
                
            except Exception as e:
                if self._is_rate_limit_error(exception=e):
                    if attempt < retry_config.max_retries:
                        delay = self._get_retry_delay(attempt, retry_config)
                        if retry_config.verbose:
                            print(f"  ⏳ Rate limited (exception), waiting {delay}s ({attempt + 1}/{retry_config.max_retries})...")
                        time.sleep(delay)
                        continue
                raise
        
        return {}
    
    def _get_retry_delay(self, attempt: int, config: LLMRetryConfig) -> int:
        """Calculate retry delay"""
        delay = config.retry_delay_seconds
        if config.exponential_backoff:
            delay = min(delay * (2 ** attempt), config.max_delay_seconds)
        return delay
    
    def _is_rate_limit_error(
        self,
        response: Dict[str, Any] = None,
        exception: Exception = None
    ) -> bool:
        """
        Check if error is a rate limit error.
        Override for custom detection.
        """
        patterns = self.config.retry_config.retry_on_patterns
        
        if response and isinstance(response, dict):
            error = response.get('error', {})
            if isinstance(error, dict):
                error_str = str(error).lower()
                if any(p in error_str for p in patterns):
                    return True
        
        if exception:
            error_str = str(exception).lower()
            if any(p in error_str for p in patterns):
                return True
        
        return False
    
    def _parse_response(
        self,
        response: Dict[str, Any],
        model: str
    ) -> LLMResponse:
        """
        Parse raw response into LLMResponse.
        Override for custom parsing.
        """
        if not response or 'choices' not in response:
            return LLMResponse(content="", raw_response=response)
        
        choice = response['choices'][0]
        message = choice.get('message', {})
        
        # Extract content
        content = message.get('content', '')
        
        # Extract tool calls
        tool_calls = message.get('tool_calls', [])
        
        # Extract usage
        usage = response.get('usage', {})
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            tool_calls=tool_calls,
            raw_response=response,
            model=model,
            finish_reason=choice.get('finish_reason', '')
        )
    
    def get_usage_stats(self) -> Dict[str, int]:
        """Get cumulative usage statistics"""
        return {
            'request_count': self._request_count,
            'total_input_tokens': self._total_input_tokens,
            'total_output_tokens': self._total_output_tokens,
            'total_tokens': self._total_input_tokens + self._total_output_tokens
        }
    
    def reset_usage_stats(self):
        """Reset usage statistics"""
        self._request_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0


class MockLLMClient(AbstractLLMClient):
    """
    Mock LLM client for testing.
    
    Returns predefined responses or calls a callback function.
    """
    
    def __init__(
        self,
        responses: List[str] = None,
        response_callback: Callable[[Dict], str] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.responses = responses or ["Mock response"]
        self.response_callback = response_callback
        self._response_index = 0
        self.request_history: List[Dict] = []
    
    def _send_request(
        self,
        request: Dict[str, Any],
        model: str,
        endpoint: str = "chat"
    ) -> Dict[str, Any]:
        """Return mock response"""
        self.request_history.append(request)
        
        if self.response_callback:
            content = self.response_callback(request)
        else:
            content = self.responses[self._response_index % len(self.responses)]
            self._response_index += 1
        
        return {
            'choices': [{
                'message': {
                    'content': content,
                    'role': 'assistant'
                },
                'finish_reason': 'stop'
            }],
            'usage': {
                'prompt_tokens': 100,
                'completion_tokens': 50
            }
        }
