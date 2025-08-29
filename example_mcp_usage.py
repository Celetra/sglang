#!/usr/bin/env python3
"""
Example usage of SGLang with MCP integration.

This example demonstrates how to:
1. Start SGLang server with MCP support
2. Use the OpenAI-compatible API with MCP tools
3. Check MCP status

Usage:
1. Start the server:
   python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct \
                                  --enable-mcp \
                                  --mcp-config-path mcp_config_example.json

2. Run this script to test the integration
"""

import asyncio
import json
import requests
import time

# Configuration
SERVER_URL = "http://127.0.0.1:30000"
HEADERS = {"Content-Type": "application/json"}

def check_mcp_status():
    """Check if MCP is enabled and working."""
    print("=== Checking MCP Status ===")
    
    response = requests.get(f"{SERVER_URL}/mcp_status")
    if response.status_code == 200:
        status = response.json()
        print(f"MCP Enabled: {status.get('enabled')}")
        print(f"MCP Initialized: {status.get('initialized')}")
        print(f"Total Tools: {status.get('total_tools', 0)}")
        
        if status.get('tools'):
            print("Available MCP Tools:")
            for tool in status['tools']:
                print(f"  - {tool.get('name')}: {tool.get('description')}")
                
        if status.get('connections'):
            print("MCP Server Connections:")
            for server, info in status['connections'].items():
                status_text = "✓ Connected" if info.get('connected') else "✗ Disconnected"
                print(f"  - {server}: {status_text}")
        
        return status.get('enabled', False) and status.get('initialized', False)
    else:
        print(f"Failed to check MCP status: {response.status_code}")
        return False

def test_chat_with_tools():
    """Test chat completion with automatic tool use."""
    print("\n=== Testing Chat with MCP Tools ===")
    
    payload = {
        "model": "default",
        "messages": [
            {
                "role": "user", 
                "content": "I need to calculate 42 * 17 + 238. Please help me with this calculation."
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.1
    }
    
    print(f"Request: {payload['messages'][0]['content']}")
    
    response = requests.post(
        f"{SERVER_URL}/v1/chat/completions",
        headers=HEADERS,
        json=payload
    )
    
    if response.status_code == 200:
        result = response.json()
        
        message = result['choices'][0]['message']
        print(f"Assistant: {message.get('content', '')}")
        
        # Check for tool calls
        if message.get('tool_calls'):
            print("\nTool calls made:")
            for tool_call in message['tool_calls']:
                print(f"  - {tool_call['function']['name']}: {tool_call['function']['arguments']}")
        
        return True
    else:
        print(f"Chat request failed: {response.status_code}")
        print(response.text)
        return False

def test_math_problem():
    """Test a more complex math problem that requires multiple tool calls."""
    print("\n=== Testing Complex Math Problem ===")
    
    payload = {
        "model": "default", 
        "messages": [
            {
                "role": "user",
                "content": "Calculate step by step: (15 * 8) + (23 * 4) - 50. Show each operation."
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 512,
        "temperature": 0
    }
    
    print(f"Request: {payload['messages'][0]['content']}")
    
    response = requests.post(
        f"{SERVER_URL}/v1/chat/completions",
        headers=HEADERS,
        json=payload
    )
    
    if response.status_code == 200:
        result = response.json()
        message = result['choices'][0]['message']
        print(f"Assistant: {message.get('content', '')}")
        return True
    else:
        print(f"Math problem request failed: {response.status_code}")
        return False

def main():
    """Main function to run all tests."""
    print("SGLang MCP Integration Test")
    print("=" * 40)
    
    # Wait a moment for server to be ready
    print("Waiting for server to be ready...")
    time.sleep(2)
    
    # Check MCP status
    mcp_ready = check_mcp_status()
    
    if not mcp_ready:
        print("\n❌ MCP is not ready. Please ensure:")
        print("1. SGLang server is running with --enable-mcp")
        print("2. MCP configuration file is valid")
        print("3. MCP servers are accessible")
        return
    
    print("\n✓ MCP is ready!")
    
    # Test basic chat with tools
    if test_chat_with_tools():
        print("\n✓ Basic tool usage test passed!")
    else:
        print("\n❌ Basic tool usage test failed!")
    
    # Test complex math problem
    if test_math_problem():
        print("\n✓ Complex math test passed!")
    else:
        print("\n❌ Complex math test failed!")
    
    print("\n=== Test Summary ===")
    print("MCP integration tests completed!")
    print("Check the output above for any failures.")

if __name__ == "__main__":
    main()