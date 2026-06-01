"""
Abstract Tool Executor

Base class for tool execution in LLM interactions.
Provides standardized tool definition, registration, and execution.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Callable, Optional, Union
from enum import Enum
import json
import traceback


class ToolParameterType(Enum):
    """JSON Schema types for tool parameters"""
    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


@dataclass
class ToolParameter:
    """Definition of a tool parameter"""
    name: str
    type: ToolParameterType
    description: str
    required: bool = True
    default: Any = None
    enum: List[Any] = None
    items_type: ToolParameterType = None  # For arrays
    
    def to_schema(self) -> Dict[str, Any]:
        """Convert to JSON Schema format"""
        schema = {
            "type": self.type.value,
            "description": self.description
        }
        
        if self.enum:
            schema["enum"] = self.enum
            
        if self.type == ToolParameterType.ARRAY and self.items_type:
            schema["items"] = {"type": self.items_type.value}
            
        return schema


@dataclass
class ToolDefinition:
    """
    Definition of a tool that can be called by an LLM.
    """
    name: str
    description: str
    parameters: List[ToolParameter] = field(default_factory=list)
    
    # Optional metadata
    category: str = ""
    tags: List[str] = field(default_factory=list)
    
    def to_openai_format(self) -> Dict[str, Any]:
        """Convert to OpenAI tools format"""
        properties = {}
        required = []
        
        for param in self.parameters:
            properties[param.name] = param.to_schema()
            if param.required:
                required.append(param.name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }


@dataclass
class ToolResult:
    """Result of a tool execution"""
    success: bool
    output: str
    
    # Metadata
    tool_name: str = ""
    execution_time_ms: float = 0
    error: str = ""
    
    # Raw result for further processing
    raw_result: Any = None


class AbstractToolExecutor(ABC):
    """
    Abstract base class for tool execution.
    
    Provides:
    - Tool registration and management
    - Standardized execution interface
    - Error handling and logging
    - Execution history tracking
    
    Subclasses must implement:
    - _execute_tool_impl(): Actual tool execution logic
    
    Optional overrides:
    - _validate_args(): Custom argument validation
    - _format_output(): Custom output formatting
    """
    
    def __init__(self):
        """Initialize tool executor"""
        self._tools: Dict[str, ToolDefinition] = {}
        self._handlers: Dict[str, Callable] = {}
        self._execution_history: List[Dict[str, Any]] = []
    
    def register_tool(
        self,
        definition: ToolDefinition,
        handler: Callable[..., Any]
    ):
        """
        Register a tool with its handler.
        
        Args:
            definition: Tool definition
            handler: Function to call when tool is invoked
        """
        self._tools[definition.name] = definition
        self._handlers[definition.name] = handler
    
    def register_function(
        self,
        name: str,
        description: str,
        parameters: List[ToolParameter] = None,
        category: str = ""
    ):
        """
        Decorator to register a function as a tool.
        
        Example:
            @executor.register_function(
                name="search",
                description="Search for information",
                parameters=[ToolParameter("query", ToolParameterType.STRING, "Search query")]
            )
            def search(query: str) -> str:
                return "results..."
        """
        def decorator(func: Callable) -> Callable:
            definition = ToolDefinition(
                name=name,
                description=description,
                parameters=parameters or [],
                category=category
            )
            self.register_tool(definition, func)
            return func
        return decorator
    
    def get_tools(self) -> List[ToolDefinition]:
        """Get all registered tools"""
        return list(self._tools.values())
    
    def get_tools_openai_format(self) -> List[Dict[str, Any]]:
        """Get all tools in OpenAI format"""
        return [tool.to_openai_format() for tool in self._tools.values()]
    
    def get_tools_by_category(self, category: str) -> List[ToolDefinition]:
        """Get tools filtered by category"""
        return [t for t in self._tools.values() if t.category == category]
    
    def execute(
        self,
        tool_name: str,
        arguments: Union[Dict[str, Any], str]
    ) -> ToolResult:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Arguments dict or JSON string
            
        Returns:
            ToolResult with output or error
        """
        import time
        start_time = time.time()
        
        # Parse arguments if string
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as e:
                return ToolResult(
                    success=False,
                    output="",
                    tool_name=tool_name,
                    error=f"Invalid JSON arguments: {e}"
                )
        
        # Check tool exists
        if tool_name not in self._tools:
            return ToolResult(
                success=False,
                output="",
                tool_name=tool_name,
                error=f"Unknown tool: {tool_name}"
            )
        
        tool_def = self._tools[tool_name]
        
        # Validate arguments
        validation_error = self._validate_args(tool_def, arguments)
        if validation_error:
            return ToolResult(
                success=False,
                output="",
                tool_name=tool_name,
                error=validation_error
            )
        
        # Execute
        try:
            raw_result = self._execute_tool_impl(tool_name, arguments)
            output = self._format_output(raw_result)
            
            execution_time = (time.time() - start_time) * 1000
            
            result = ToolResult(
                success=True,
                output=output,
                tool_name=tool_name,
                execution_time_ms=execution_time,
                raw_result=raw_result
            )
            
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            error_msg = f"{type(e).__name__}: {str(e)}"
            
            result = ToolResult(
                success=False,
                output="",
                tool_name=tool_name,
                execution_time_ms=execution_time,
                error=error_msg
            )
        
        # Track execution
        self._execution_history.append({
            'tool_name': tool_name,
            'arguments': arguments,
            'success': result.success,
            'execution_time_ms': result.execution_time_ms,
            'error': result.error
        })
        
        return result
    
    def _execute_tool_impl(
        self,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Any:
        """
        Execute tool implementation.
        Default uses registered handlers.
        Override for custom execution logic.
        """
        handler = self._handlers.get(tool_name)
        if handler:
            return handler(**arguments)
        raise NotImplementedError(f"No handler for tool: {tool_name}")
    
    def _validate_args(
        self,
        tool_def: ToolDefinition,
        arguments: Dict[str, Any]
    ) -> Optional[str]:
        """
        Validate arguments against tool definition.
        Override for custom validation.
        
        Returns:
            Error message if validation fails, None if valid
        """
        for param in tool_def.parameters:
            if param.required and param.name not in arguments:
                return f"Missing required parameter: {param.name}"
        return None
    
    def _format_output(self, result: Any) -> str:
        """
        Format tool output as string.
        Override for custom formatting.
        """
        if isinstance(result, str):
            return result
        elif result is None:
            return ""
        else:
            try:
                return json.dumps(result, indent=2, default=str)
            except:
                return str(result)
    
    def get_execution_history(self) -> List[Dict[str, Any]]:
        """Get tool execution history"""
        return list(self._execution_history)
    
    def clear_history(self):
        """Clear execution history"""
        self._execution_history.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get execution statistics"""
        if not self._execution_history:
            return {
                'total_executions': 0,
                'successful': 0,
                'failed': 0,
                'by_tool': {}
            }
        
        by_tool = {}
        successful = 0
        failed = 0
        
        for execution in self._execution_history:
            tool_name = execution['tool_name']
            if tool_name not in by_tool:
                by_tool[tool_name] = {'count': 0, 'successful': 0, 'failed': 0, 'total_time_ms': 0}
            
            by_tool[tool_name]['count'] += 1
            by_tool[tool_name]['total_time_ms'] += execution['execution_time_ms']
            
            if execution['success']:
                successful += 1
                by_tool[tool_name]['successful'] += 1
            else:
                failed += 1
                by_tool[tool_name]['failed'] += 1
        
        return {
            'total_executions': len(self._execution_history),
            'successful': successful,
            'failed': failed,
            'by_tool': by_tool
        }


class SimpleToolExecutor(AbstractToolExecutor):
    """
    Simple tool executor with basic handler registration.
    Ready to use without subclassing.
    """
    pass


def tool(
    name: str,
    description: str,
    parameters: List[ToolParameter] = None
):
    """
    Decorator to mark a function as a tool.
    
    Can be collected and registered with an executor later.
    
    Example:
        @tool("search", "Search for info", [ToolParameter("query", ToolParameterType.STRING, "Query")])
        def search(query: str) -> str:
            return "results"
    """
    def decorator(func: Callable) -> Callable:
        func._tool_definition = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters or []
        )
        return func
    return decorator


def collect_tools(obj: Any) -> List[tuple]:
    """
    Collect all functions decorated with @tool from an object.
    
    Returns:
        List of (ToolDefinition, handler) tuples
    """
    tools = []
    
    for attr_name in dir(obj):
        attr = getattr(obj, attr_name)
        if callable(attr) and hasattr(attr, '_tool_definition'):
            tools.append((attr._tool_definition, attr))
    
    return tools
