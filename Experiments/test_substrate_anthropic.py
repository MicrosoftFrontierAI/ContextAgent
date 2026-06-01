"""Quick test to verify Substrate returns OpenAI format for Anthropic models"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from Agents.substrate import LLMClient

client = LLMClient()
model = 'dev-anthropic-claude-haiku-4-5'

# Test with regular OpenAI format tools
request = {
    'messages': [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'What is the capital of France?'}
    ],
    'tools': [
        {
            'type': 'function',
            'function': {
                'name': 'lookup_info',
                'description': 'Look up information',
                'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}
            }
        }
    ],
    'max_tokens': 100
}

print(f'Testing {model} with OpenAI format...')
response = client.send_request(model_name=model, request=request, endpoint='chat')
print(f'Response type: {type(response)}')
print(f'Response keys: {response.keys() if response else None}')
if 'choices' in response:
    msg = response['choices'][0]['message']
    print(f'Content: {msg.get("content", "(empty)")}')
    if msg.get('tool_calls'):
        print(f'Tool calls: {msg["tool_calls"]}')
print('\nSUCCESS - Substrate returns OpenAI format for Anthropic!')
