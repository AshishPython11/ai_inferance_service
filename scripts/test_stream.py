import json
import sys
import httpx

# Configuration
API_URL = "http://localhost/v1/chat/completions"
API_KEY = "my-custom-secure-service-key-2026"  # Must match the API_KEYS in your .env

# Payload for testing streaming
payload = {
    "model": "qwen3-14b",
    "messages": [
        {"role": "user", "content": "Explain the concept of quantum computing in 3 simple sentences."}
    ],
    "temperature": 0.7,
    "max_tokens": 150,
    "stream": True  # Enable streaming
}

headers = {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY
}

print("Sending streaming request to AI Inference Service...")
print("-" * 60)

try:
    # Use SSE streaming via httpx client
    with httpx.stream("POST", API_URL, json=payload, headers=headers, timeout=60.0) as response:
        if response.status_code != 200:
            print(f"Error: Server responded with status code {response.status_code}")
            print(response.read().decode())
            sys.exit(1)

        # Read streaming lines
        for line in response.iter_lines():
            # Filter out keep-alive or empty lines
            if not line:
                continue

            # Remove 'data: ' prefix if present
            if line.startswith("data: "):
                line = line[6:]

            # Check for stream end
            if line.strip() == "[DONE]":
                print("\n\n[Stream Finished]")
                break

            try:
                # Parse JSON chunk
                chunk = json.loads(line)
                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    
                    # Print token immediately to stdout without newlines
                    print(content, end="", flush=True)
            except json.JSONDecodeError:
                # Handle non-JSON lines if any
                pass

except httpx.ConnectError:
    print("Error: Could not connect to the server. Is the Docker stack running at localhost?")
except Exception as e:
    print(f"\nAn error occurred: {e}")
