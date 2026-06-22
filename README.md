# Context Segmentation for SLM Agents

This is the implementation of the solution proposed in the scientific paper: `Evaluating Context Segmentation in Locally
Deployable SLMs for Cybersecurity CTF Tasks`
## Setup
Ensure you have Python 3.12.3+ installed.

### Python environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### llama.cpp
Start llama.cpp with Vulkan
```bash
docker compose --profile vulkan up -d
```
or with Cuda
```bash
docker compose --profile cuda up -d
```

### Model
Install the desired LLM from HuggingFace
```bash
docker exec -it llamacpp ./llama-cli -hf unsloth/gemma-4-E2B-it-GGUF:Q4_K_M  # or any other GGUF model on HF
docker build -t intercode-ctf -f intercode/docker/ctf.Dockerfile ./intercode
```

### Run benchmark
Run N benchmarks of a strategy (plain or explorer)
```bash
OPENAI_API_BASE=http://127.0.0.1:8080/ OPENAI_API_KEY=1234 python3 intercode_test.py --model unsloth/gemma-4-E2B-it-GGUF:Q4_K_M --strategy plain --count 1 # accumulates results into a $MODEL_NAME.$STRATEGY.bench file
```

Check benchmark results
```bash
jq '.' gemma-4-E2b-it-GGUF:Q4_K_M.plain.bench
```

## Remarks
Code in the directory `intercode` was taken from [princeton-nlp/intercode](https://github.com/princeton-nlp/intercode) and adjusted to make it work for our setup.