"""MCP (Model Context Protocol) integration for SGLang.

This module allows SGLang to discover and execute tools from MCP servers.
MCP is a standardized protocol for LLM-tool communication using JSON-RPC 2.0.
"""

import asyncio
import json
import traceback
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
import logging

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)

class MCPErrorType(Enum):
    """Types of MCP errors for better error handling."""
    CONNECTION_FAILED = "connection_failed"
    TOOL_NOT_FOUND = "tool_not_found" 
    INVALID_ARGUMENTS = "invalid_arguments"
    EXECUTION_ERROR = "execution_error"
    TIMEOUT = "timeout"

class MCPError(Exception):
    """Custom exception for MCP-related errors."""
    def __init__(self, error_type: MCPErrorType, message: str, details: dict = None):
        self.error_type = error_type
        self.message = message
        self.details = details or {}
        super().__init__(message)

@dataclass
class MCPTool:
    """Represents a tool discovered from an MCP server."""
    name: str
    description: str
    input_schema: dict
    server_name: str
    original_name: str  # Name without server prefix

class MCPManager:
    """Manages connections to multiple MCP servers and tool execution."""
    
    def __init__(self):
        self.sessions: Dict[str, ClientSession] = {}
        self.tools: Dict[str, MCPTool] = {}
        self._initialized = False
    
    async def initialize_from_config(self, config: Dict[str, Any]):
        """Initialize MCP connections from configuration.
        
        Config format:
        {
            "servers": {
                "calculator": {
                    "command": "python",
                    "args": ["path/to/calculator_server.py"],
                    "transport": "stdio"
                },
                "browser": {
                    "url": "http://localhost:8080/mcp",
                    "transport": "http"
                }
            }
        }
        """
        for server_name, server_config in config.get("servers", {}).items():
            try:
                if server_config["transport"] == "stdio":
                    await self._connect_stdio(server_name, server_config)
                elif server_config["transport"] == "http":
                    await self._connect_http(server_name, server_config)
                    
                # Discover tools from this server
                await self._discover_tools(server_name)
                
            except Exception as e:
                logger.error(f"Failed to connect to MCP server {server_name}: {e}")
                
        self._initialized = True
    
    async def _connect_stdio(self, name: str, config: dict):
        """Connect to an MCP server via stdio transport."""
        params = StdioServerParameters(
            command=config["command"],
            args=config.get("args", [])
        )
        
        read_stream, write_stream = await stdio_client(params).__aenter__()
        session = ClientSession(read_stream, write_stream)
        await session.initialize()
        
        self.sessions[name] = session
    
    async def _connect_http(self, name: str, config: dict):
        """Connect to an MCP server via HTTP transport."""
        # HTTP transport implementation would go here
        # For now, we'll raise an error as it's not implemented
        raise NotImplementedError("HTTP transport not yet implemented")
    
    async def _discover_tools(self, server_name: str):
        """Discover available tools from a connected MCP server."""
        session = self.sessions[server_name]
        response = await session.list_tools()
        
        for tool in response.tools:
            # Namespace tools to avoid conflicts between servers
            namespaced_name = f"{server_name}::{tool.name}"
            
            self.tools[namespaced_name] = MCPTool(
                name=namespaced_name,
                description=tool.description,
                input_schema=tool.inputSchema,
                server_name=server_name,
                original_name=tool.name
            )
            
            logger.info(f"Discovered tool: {namespaced_name}")
    
    async def execute_tool(self, tool_name: str, arguments: dict, timeout: float = 30.0) -> Any:
        """Execute a tool with comprehensive error handling.
        
        Args:
            tool_name: Namespaced tool name (e.g., "calculator::add")
            arguments: Tool arguments matching the tool's schema
            timeout: Timeout in seconds for tool execution
            
        Returns:
            Tool execution result
        """
        
        # Debug logging
        logger.debug(f"Executing tool: {tool_name} with args: {json.dumps(arguments)[:200]}")
        
        # Validate tool exists
        if tool_name not in self.tools:
            available = ", ".join(list(self.tools.keys())[:5])
            raise MCPError(
                MCPErrorType.TOOL_NOT_FOUND,
                f"Tool '{tool_name}' not found. Available tools: {available}..."
            )
        
        tool = self.tools[tool_name]
        
        # Validate arguments against schema
        try:
            self._validate_arguments(arguments, tool.input_schema)
        except Exception as e:
            raise MCPError(
                MCPErrorType.INVALID_ARGUMENTS,
                f"Invalid arguments for {tool_name}: {str(e)}",
                {"schema": tool.input_schema, "provided": arguments}
            )
        
        # Execute with timeout
        session = self.sessions.get(tool.server_name)
        if not session:
            raise MCPError(
                MCPErrorType.CONNECTION_FAILED,
                f"Server '{tool.server_name}' not connected"
            )
        
        try:
            result = await asyncio.wait_for(
                session.call_tool(tool.original_name, arguments),
                timeout=timeout
            )
            
            # Log success for debugging
            logger.debug(f"Tool {tool_name} succeeded: {str(result.content)[:200]}")
            
            return result.content
            
        except asyncio.TimeoutError:
            raise MCPError(
                MCPErrorType.TIMEOUT,
                f"Tool '{tool_name}' execution timed out after {timeout}s"
            )
        except Exception as e:
            logger.error(f"Tool execution failed: {traceback.format_exc()}")
            raise MCPError(
                MCPErrorType.EXECUTION_ERROR,
                f"Tool '{tool_name}' failed: {str(e)}",
                {"traceback": traceback.format_exc()}
            )
    
    def _validate_arguments(self, args: dict, schema: dict):
        """Basic JSON Schema validation for tool arguments."""
        if schema.get("type") != "object":
            return
            
        required = set(schema.get("required", []))
        properties = schema.get("properties", {})
        
        # Check required fields
        missing = required - set(args.keys())
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        
        # Check types (basic validation)
        for key, value in args.items():
            if key in properties:
                expected_type = properties[key].get("type")
                if expected_type:
                    if expected_type == "number" and not isinstance(value, (int, float)):
                        raise ValueError(f"Field '{key}' should be a number")
                    elif expected_type == "string" and not isinstance(value, str):
                        raise ValueError(f"Field '{key}' should be a string")
                    elif expected_type == "boolean" and not isinstance(value, bool):
                        raise ValueError(f"Field '{key}' should be a boolean")
    
    def get_tool_schemas(self) -> List[dict]:
        """Get OpenAI-compatible tool schemas for all discovered tools."""
        schemas = []
        for tool in self.tools.values():
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema
                }
            })
        return schemas
    
    async def test_connection(self) -> dict:
        """Test all MCP connections and return status."""
        status = {}
        for server_name, session in self.sessions.items():
            try:
                # Try to list tools as a health check
                response = await asyncio.wait_for(
                    session.list_tools(),
                    timeout=5.0
                )
                status[server_name] = {
                    "connected": True,
                    "tool_count": len(response.tools),
                    "tools": [t.name for t in response.tools]
                }
            except Exception as e:
                status[server_name] = {
                    "connected": False,
                    "error": str(e)
                }
        return status
    
    async def shutdown(self):
        """Properly shutdown all MCP connections."""
        for server_name, session in self.sessions.items():
            try:
                # Close the session if it has a close method
                if hasattr(session, 'close'):
                    await session.close()
                logger.info(f"Closed MCP connection to {server_name}")
            except Exception as e:
                logger.error(f"Error closing MCP connection to {server_name}: {e}")
        
        self.sessions.clear()
        self.tools.clear()
        self._initialized = False