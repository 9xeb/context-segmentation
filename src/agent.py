import os
import logging

from typing import Dict, Any, Callable

from pydantic_ai import Tool, RunContext
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.models.function import _estimate_usage 
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.profiles.openai import OpenAIModelProfile

from src.utils import AgentDeps, agent_step, async_agent_step
from .logger import log_error, log_internal_event, log_tool_request, log_response

# enable_verbose_stdout_logging()
logger = logging.getLogger("openai.agents") # or openai.agents.tracing for the Tracing logger
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

class AgentBuilder:
    """
    This is the main class to create Agents and implement context segmentation
    """

    # def __init__(self, model: ModelWrapperSchema, cache: dict = {}, debug: bool = False):
    def __init__(self, lm: str, cache: dict = None, debug: bool = False):
        self.file_cache = cache if cache is not None else {}
        self.debug = debug
        # Cache used by agent_step to detect previous identical prompt and return the response
        self.agent_cache = {}
        # Store model strings
        self.lm = lm
        # Configure model clients for Pydantic AI
        self.client = self.initialize_client(lm)
        self.knowledge = {}
        self.tools = []
        self.recaps = []
        # Used by async nested functions to track token usage  
        self.async_token_usage = 0


    def run(self, prompt: str, strategy: str = "rigid"):
        """
        Run AgentCompose with the currently stored configuration and requested strategy

        Args:
            prompt: prompt to send to the configuration
            strategy: the run strategy
        """
        if strategy == "plain":
            return self.plain_strategy(
                user_prompt=prompt,
            )
        elif strategy == "explorer":
            return self.explorer_strategy(
                user_prompt=prompt
            )
        else:
            raise ValueError("Unsupported run strategy.")

    def initialize_client(self, model_string: str, temperature: float = 0.0):
        """
        Translate model strings into the appropriate Pydantic AI Model, while preserving the original model string for GEPA
        """
        # Extract provider and model name
        model_provider = model_string.split('/')[0]
        model_name = model_string.split('/', 1)[1]
        log_internal_event(f"Initializing model: {model_provider}/{model_name}")

        if model_provider == "openai":
            # Override openai provider to support custom endpoints
            provider = OpenAIProvider(
                base_url=os.environ["OPENAI_API_BASE"],
                api_key=os.environ["OPENAI_API_KEY"]
            )
            # Construct client with exceptions to manage reasoning effort for models that support it
            try:
                client = OpenAIChatModel(
                    model_name=model_name,
                    provider=provider,
                    settings=OpenAIChatModelSettings(
                        openai_reasoning_effort="low",
                        temperature=temperature,
                        frequency_penalty=1.5,       # discourage repetitive tokens
                        # max_tokens=self.context_size
                    ),
                )
            except Exception:
                log_internal_event("OpenAI Chat Model - Falling back to non-thinking settings")
                client = OpenAIChatModel(
                    model_name=model_name,
                    provider=provider,
                    settings=OpenAIChatModelSettings(
                        temperature=temperature,
                        frequency_penalty=1.5,       # discourage repetitive tokens
                    ),
                )
        else:
            raise ValueError(f"Unsupported model provider: {model_provider}")
        return client

    async def async_plain_strategy(self, user_prompt: str):
        async def default_tool_approval_function(ctx: RunContext[AgentDeps], tool_name: str, args: dict[str, Any]) -> bool:
            log_tool_request(f"{ctx.deps.log_prefix} - REQUESTING HUMAN APPROVAL - {tool_name}({args})")
            try:
                response = input("Approve or refuse? [y/N] ")
                # log_error(f"Response was {response}")
                if response.lower() == "y":
                    return True
                else:
                    return False
            except Exception as e:
                log_error(f"{e}")
                log_tool_request(f"{ctx.deps.log_prefix} - HUMAN UNREACHABLE - TOOL REFUSED - {tool_name}({args})")
                return False

        # 1. pass the original prompt directly to the agent
        new_messages, response, self.agent_cache = await async_agent_step(
            client=self.client,
            task=user_prompt,
            response_format="",
            tools=self.tools,
            user_prompt=user_prompt,
            history=[],
            debug=self.debug,
            cache=self.agent_cache,
            ignore_cache=False,
            deps=AgentDeps(
                log_prefix="AGENT",
                verbose=self.debug,
                tool_approval_function=lambda x: True
            )
        )
        return new_messages, response

    def plain_strategy(self, user_prompt: str):
        async def default_tool_approval_function(ctx: RunContext[AgentDeps], tool_name: str, args: dict[str, Any]) -> bool:
            log_tool_request(f"{ctx.deps.log_prefix} - REQUESTING HUMAN APPROVAL - {tool_name}({args})")
            try:
                response = input("Approve or refuse? [y/N] ")
                # log_error(f"Response was {response}")
                if response.lower() == "y":
                    return True
                else:
                    return False
            except Exception as e:
                log_error(f"{e}")
                log_tool_request(f"{ctx.deps.log_prefix} - HUMAN UNREACHABLE - TOOL REFUSED - {tool_name}({args})")
                return False

        # 1. pass the original prompt directly to the agent
        new_messages, response, self.agent_cache = agent_step(
            client=self.client,
            task=user_prompt,
            response_format="",
            tools=self.tools,
            user_prompt=user_prompt,
            history=[],
            debug=self.debug,
            cache=self.agent_cache,
            ignore_cache=False,
            deps=AgentDeps(
                log_prefix="AGENT",
                verbose=self.debug,
                tool_approval_function=lambda x: True
            )
        )
        plain_token_usage = _estimate_usage(new_messages)
        return new_messages, response, plain_token_usage.input_tokens + plain_token_usage.output_tokens


    def explorer_strategy(self, user_prompt):
        """
        Explorer strategy.
        The philosophy behind this is: LLMs are much more capable than they look. Stop getting in their way. They just need believable tools.
        Also, pre-planning is limited to predictable, always 

        There are two actors in here: Explorer and Agent
        Explorer keeps track of high level strategic results and runs strategies by calling Agent as a tool.
        Agent has two builtin tools to confirm success or give up, plus all the tool to access its world.
        When Agent is run, it starts with an empty context and produces a recap as a result back to Explorer.
        Problem stays the same all the time. Strategy changes.
        Agent is the only one with actual access to tools, and is incentivized to give up quickly if it meets a dead end.
        Explorer is a higher level agent, that can sustain complex problems because its context grows slowly.
        This process should be able to sustain long horizon problems.

        In theory, Explorer histories could then be synthesized into an agent Skill or scopes DAG for future reuse without going through the whole GEPA process again from scratch.

        """
        self.async_token_usage = 0
        async def run_strategy(suggestion: str):
            """
            Attempt an suggestion to solve the problem.
            Provide a suggested, unexplored course of action to solve the problem.
        
            Args:
                suggestion: a suggestion to put to the test 
            """
            agent_strategy = f"""
            #INITIAL PROBLEM:
            {user_prompt}

            #STRATEGY:
            {suggestion}
            """
            new_messages, response = await self.async_plain_strategy(agent_strategy)
            token_usage = _estimate_usage(new_messages)
            self.async_token_usage += token_usage.input_tokens + token_usage.output_tokens
            return response

        def give_up():
            """
            Final fallback tool. Use this exclusively to terminate the search and indicate failure to find new suggestions.
            You must call this ONLY as an absolute last resort, strictly after all other available tools, strategies, and reasoning paths have been exhaustively attempted and have conclusively failed.
            """
            return "Give-up acknowledged. Provide a full bullet point recap of what you have done and why you stopped."

        new_messages, feedback, self.agent_cache = agent_step(
            client=self.client,
            task=f"""
            Run strategies until you solve the problem. When a strategy fails, provide a new, unexplored course of action.
            You MUST not ask for further information to the user, you are completely autonomous.
            """,
            user_prompt=f"{user_prompt}",
            response_format="",
            tools=[
                Tool(run_strategy, takes_ctx=False, metadata={'read_only': True}),
                Tool(give_up, takes_ctx=False, metadata={'read_only': True}),     
            ],
            debug=self.debug,
            cache=self.agent_cache,
            deps=AgentDeps(
                log_prefix=f"EXPLORER ",
                verbose=self.debug,
            )
        )
        log_response(f"{feedback}")
        explorer_token_usage = _estimate_usage(new_messages)
        return new_messages, feedback, explorer_token_usage.input_tokens + explorer_token_usage.output_tokens + self.async_token_usage

