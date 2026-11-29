# Simple Reason-Act-Observe Agent

A simple ReAct agent loop: reason, act, observe, repeat, until it can answer.

## How it works

The agent asks the LLM for a JSON decision. It either calls tools or finishes with an answer. Tool results are added back as observations, and the loop repeats, up to 5 tool iterations. It keeps the last 10 memory entries. The model is gpt-4o-mini-2024-07-18.

## Tools

- Time Tool: current time for a timezone such as America/New_York or Asia/Kolkata.
- Weather Tool: current weather for a location, via OpenWeatherMap.

## Usage

Run it from inside this folder:

```
cd features/simple-ReActObserve-agent
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
export OPENWEATHERMAP_API_KEY=your_key
python main.py
```

The example in main.py asks: "What time is it in New York, and what's the weather like there?"

## Tests

```
python -m unittest discover -s tests -v
```

## Structure

- agent/: the ReAct loop, decision models, and the Tool protocol
- llm/: OpenAI chat client
- tools/: Time Tool and Weather Tool
- prompts/agent.md: the JSON decision instructions
- config.py: settings and API keys from environment variables
- main.py: example run
