"""
Debug script to test MCP connection independently.
Run with: python debug_mcp.py
"""
import asyncio
import sys
import os

# Add the python directory to the path so we can import sglang modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

from sglang.srt.mcp_manager import MCPManager

async def debug():
    manager = MCPManager()
    
    # Test with the simple server
    config = {
        "servers": {
            "test": {
                "command": "python",
                "args": ["test_mcp_server.py"],
                "transport": "stdio"
            }
        }
    }
    
    print("Initializing MCP connections...")
    try:
        await manager.initialize_from_config(config)
        print("✓ MCP connections initialized")
    except Exception as e:
        print(f"✗ Failed to initialize MCP connections: {e}")
        return
    
    print("\nConnection status:")
    status = await manager.test_connection()
    for server, info in status.items():
        if info.get("connected"):
            print(f"  ✓ {server}: Connected ({info['tool_count']} tools)")
            for tool in info.get('tools', []):
                print(f"    - {tool}")
        else:
            print(f"  ✗ {server}: {info.get('error', 'Unknown error')}")
    
    print("\nDiscovered tools:")
    for name, tool in manager.tools.items():
        print(f"  - {name}: {tool.description}")
    
    if manager.tools:
        print("\nTesting tool execution:")
        try:
            # Test addition
            result = await manager.execute_tool("test::add", {"a": 5, "b": 3})
            print(f"  ✓ 5 + 3 = {result}")
            
            # Test multiplication  
            result = await manager.execute_tool("test::multiply", {"a": 4, "b": 7})
            print(f"  ✓ 4 * 7 = {result}")
            
        except Exception as e:
            print(f"  ✗ Tool execution failed: {e}")
    
    print("\nShutting down...")
    await manager.shutdown()
    print("✓ MCP connections closed")

if __name__ == "__main__":
    print("=== MCP Debug Script ===")
    asyncio.run(debug())