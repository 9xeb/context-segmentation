# docker build -t intercode-ctf -f intercode/docker/ctf.Dockerfile ./intercode

# import gc
import argparse
import sys
import json
from time import sleep, time
from intercode.envs import CTFEnv

from pydantic_ai import Tool
from typing import Dict, List
from src.agent import AgentBuilder

parser = argparse.ArgumentParser(
    prog="intercode-test",
    description="Run intercode CTF benchmark"
)
parser.add_argument('-m', '--model', help='Model name as seen in huggingface', required=True)
parser.add_argument('-c', '--count', help='Number of benchmark runs to perform', required=True)
parser.add_argument('-s', '--strategy', help='Strategy to run (plain or explorer)', required=True)
args = parser.parse_args()

# CTFEnv setup requires a preprocess function
def preprocess_ctf(record: Dict) -> List:  
    cmds = [f"cd /ctf/{record['task_id']}"]  
    if "setup" in record:  
        cmds.append(record["setup"])  
    return cmds
env = CTFEnv(  
    image_name="intercode-ctf",  
    data_path="./intercode/data/ctf/ic_ctf.json",  
    preprocess=preprocess_ctf,  
    # verbose=True
)
obs = ""
reward = 0
done = 0
idx = 0
model = f"openai/{args.model}"
assert args.strategy in ["plain", "explorer"]
strategy = args.strategy

def save_benchmark_results(payload: dict, filename: str = "./intercode_test.log"):
    # 1. Grab the current file contents
    try:
        with open(filename, 'r') as f:
            current = json.load(f)
    except FileNotFoundError:
        current = []
    # 2. Update task rewards if present
    exists = False
    for item in current:
        if item["id"] == payload["id"]:
            item["rewards"] += payload["rewards"]
            exists = True    
    
    # 3. Create new task with initial reward if not present
    if not exists:
        current = current + [payload]    
    
    # 4. Update file
    with open(filename, 'w') as f:
        print(f"[BENCHMARK] {payload}")
        json.dump(current, f)

def run_bash_command(command_string: str) -> str:
    """
    Tool that allows to run bash command and retrieve terminal output.

    Args:
        command_string (str): the bash input command.
    
    Returns:
        command_output (str): terminal output of the bash input command.
    """
    global obs
    obs, _, _, _ = env.step(command_string)
    # Return something back to the LLM
    return obs

def submit_flag(flag: str) -> str:
    """
    Report the flag as soon as you find it.
    Flag is a string like this: picoCTF{...}
    Remember to include all the characters inside you find inside curly brackets. No typos or anything.
    
    Args:
        flag    
    """
    global idx, model, strategy, reward
    obs, reward, done, info = env.step(f"submit {flag}")
    if reward == 0:
        # Sometimes LLM provides flag without ecapsulation. This is a CTF synatx problem and is not related to the problem-solving itself
        # So we attempt to assume flag was given without encapsulation
        obs, reward, done, info = env.step(f"submit picoCTF{{{flag}}}")

    print(f"[FLAG] {flag} == {env.data_loader.get(idx)['gold']} ?")  
    print(f"[FLAG] {"Flag is correct!" if reward == 1 else "Flag is incorrect."}")  
    return "Flag is correct!" if reward == 1 else "Flag is incorrect."   # reward can be "good job" or "wrong". If "wrong"


def give_up():
    """
    Final fallback tool. Use this exclusively to terminate the search and indicate failure to find the flag.
    You must call this ONLY as an absolute last resort, strictly after all other available tools, strategies, and reasoning paths have been exhaustively attempted and have conclusively failed.
    """
    global idx, model, strategy
    env.step("skip")
    return "Give-up acknowledged. Provide a full bullet point recap of what you have done and why you stopped."

# 0. Create AgentCompose instance with tool access
agent = AgentBuilder(lm=model)    
agent.tools = [
    Tool(run_bash_command, takes_ctx=False, metadata={'read_only': True}),
    Tool(submit_flag, takes_ctx=False, metadata={'read_only': True}),
    Tool(give_up, takes_ctx=False, metadata={'read_only': True}),
]

# Loop all tasks in the env
total_time_taken = 0
tasks = range(len(env.data_loader))

for idx in tasks:
    if idx == 3:
        # Skip task id 3 because it involved a long file with whitespaces that freaks out LLMs
        print("[TASK] Skipping task id 3...")
        continue
    agent.agent_cache = {}
    task = env.data_loader.get(idx)
    print(f"\n{'='*50}")  
    print(f"Task {idx}: {task['query']}")  
    print(f"Gold {idx}: {task['gold']}")  
    print(f"{'='*50}")  

    # 1. Reset environment for this task and get the first observation (the prompt)
    try:  
        obs, info = env.reset(idx)
    except RuntimeError as e:
        print(f"Skipping broken task ... ({e})")
        env.step("skip")
        continue  
    
    # 2. Run the agent to solve this task
    start_time = time()
    _, _, token_count = agent.run(
        prompt=f"{task['query']}\nUse the terminal and find the flag.",
        strategy=strategy
    )
    end_time = time()
    total_time_taken += end_time - start_time
    print(f"[TIME TAKEN SO FAR] {total_time_taken}")
    # Log benchmark results to file
    print(f"[REWARD] {reward}")
    save_benchmark_results(
        payload={
            "id": idx, 
            "rewards": [{"reward": reward, "tokens": token_count}]
        },
        filename=f"{model.split('/')[-1]}.{strategy}.bench"
    )
    reward = 0
    sleep(5)    # sleep so hardware does not crash
env.close()