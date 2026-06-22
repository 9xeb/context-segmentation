import hashlib
import pickle
from typing import Any, Optional, Self
from dataclasses import dataclass
from collections.abc import Callable

from .logger import log_part, log_request, log_tool_response, log_error, log_internal_event
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai import Agent, UsageLimits, ModelMessage, RunContext, ToolDefinition, Tool, SkipToolExecution
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.capabilities import Hooks  
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai._utils import disable_threads 

# Used to provide data to Agent and its hooks from the outside

@dataclass
class AgentDeps:
    log_prefix: str
    verbose: bool
    # tool approval function takes (ctx, tool_name, args) -> bool. Defaults to returning always true
    tool_approval_function: Optional[Callable[[RunContext[Self], str, dict[str, Any]], bool]] = None
    # lambda tool_name, args: True

hooks = Hooks()
# Register tool execution logging hooks  
@hooks.on.before_tool_execute  
async def ensure_tool_approval(  
    ctx: RunContext[AgentDeps],   
    *,   
    call: ToolCallPart,   
    tool_def: ToolDefinition,   
    args: dict[str, Any]  
) -> dict[str, Any]:
    try:
        if not tool_def.metadata.get("read_only"):
            log_internal_event(f"{ctx.deps.log_prefix} - TOOL APPROVAL REQUIRED - {call.tool_name}({args})")
            # Ask for human confirmation using the provided approval function
            user_approved = await ctx.deps.tool_approval_function(ctx, call.tool_name, args)
        else:
            # Tool approval not required, approving by default
            user_approved = True
            # log_internal_event(f"{ctx.deps.log_prefix} - TOOL APPROVAL NOT REQUIRED - {call.tool_name}({args})")
    except Exception as e:
        log_error(f"{ctx.deps.log_prefix} - before_tool_execute hook error: {e}")
        user_approved = False
    
    # if user_approved:
    #     log_internal_event(f"{ctx.deps.log_prefix} - TOOL APPROVED - {call.tool_name}({args})")    
    if not user_approved:
        log_error(f"{ctx.deps.log_prefix} - TOOL REFUSED - {call.tool_name}({args})")
        # Skip execution and return a custom message  
        raise SkipToolExecution(result=f"Tool {call.tool_name} was not approved")
    return args

@hooks.on.after_tool_execute  
async def log_tool_result(  
    ctx: RunContext[AgentDeps],  
    *,  
    call: ToolCallPart,  
    tool_def: ToolDefinition,  
    args: dict[str, Any],  
    result: Any,  
) -> Any:
    try:  
        # Your logging logic here
        # if ctx.deps.verbose:
        print_output_limit = 200
        # agent_output_limit = 5000
        # truncated_result = f"{result[:agent_output_limit+1]} {"[... truncated due to exceeding output size limits. Try filtering or grepping.]" if len(result) > agent_output_limit else ""}"
        log_tool_response(f'{ctx.deps.log_prefix}{call.tool_name}\n{result[:print_output_limit]}{" [... truncated]" if len(result) > print_output_limit else ""}')
    except Exception as e:  
        # Don't let exceptions propagate - they cause retries  
        log_error(f"{ctx.deps.log_prefix} - after_tool_execute hook error: {e}")  
    # agent_output_limit = 5000
    # truncated_result = f"{result[:agent_output_limit+1]} {"[... truncated due to exceeding output size limits. Try filtering or grepping.]" if len(result) > agent_output_limit else ""}"
    return result

# Model request logging  
@hooks.on.before_model_request  
async def log_before_request(ctx: RunContext[AgentDeps], request_context):
    try:
        if ctx.deps.verbose:
            history_size = len(request_context.messages)
            # ctx.tool_manager.tools provides deep info about tools and available arguments
            tools = [key for key in ctx.tool_manager.tools.keys()]
            # log_request(f"- HOOK - {request_context.messages[0].parts[0].content}")
            log_payload = {
                "content": request_context.messages[0].parts[0].content,
                "history_size": history_size,
                "context_messages": request_context.messages,
                "tools": tools
            }
            log_request(f"{ctx.deps.log_prefix} - {log_payload}")
        # else:
        #     log_request(f"{ctx.deps.log_prefix}")
    except Exception as e:
        log_error(f"{ctx.deps.log_prefix} - before_model_request hook error: {e}")
    return request_context
  
@hooks.on.after_model_request  
async def log_after_response(ctx: RunContext[AgentDeps], *, request_context, response):  
    try:
        if ctx.deps.verbose:
            # Response can include tool calls, so we log them here instead of @hooks.on.before_tool_call
            for response_part in response.parts:
                log_part(
                    prefix=ctx.deps.log_prefix,
                    part=response_part
                )
        else:
            # Only log the last message (if present)
            if len(response.parts) > 0:
                log_part(
                    prefix=ctx.deps.log_prefix,
                    part=response.parts[-1]
                )
    except Exception as e:
        log_error(f"{ctx.deps.log_prefix} - after_model_request hook error: {e}")  
    return response  
  
# Error handling  
@hooks.on.tool_execute_error  
async def log_tool_error(ctx: RunContext[AgentDeps], *, call, tool_def, args, error):
    try:  
        log_error(f"{ctx.deps.log_prefix} - Tool {call.tool_name} failed: {error} (automatic retry)")  
    except Exception as e:
        log_error(f"{ctx.deps.log_prefix} - tool_execute_error hook error: {e}")
    raise error  # Re-raise to maintain normal retry flow  


def agent_step(client: OpenAIChatModel, deps: AgentDeps, task: str, response_format: str, user_prompt: str,  tools: list[Tool] = [], toolsets: dict[str, MCPServerStreamableHTTP] = {}, history: list[ModelMessage] = [], debug: bool = False, cache: dict = {}, ignore_cache: bool = False, metadata: dict = None):
    """
    Args:
        prefix: a prefix to add when logging

    Returns:
        current_history: the new messages generated right now
        result_output: the last message in the new messages
        cache: the updated cache that correlates inputs and outputs (used by agent_step if passed next time)
        ignore_cache: ignore existing cache and regenerate response, useful in retries after errors
        metadata: metadata useful for matching caches without sharing history
    """
    # Loop through prompts until it stops calling tools and gives a final answer

    # log_error(f"Declarative tools names: {[tool.__name__ for tool in tools]}")
    # log_error(f"Toolsets names: {[toolset_name for toolset_name in toolsets.keys()]}")
    input_bundle = (
        task,
        response_format,
        user_prompt,
        # history,
        metadata,
        # tuple([tool.__name__ for tool in tools]), 
        tuple([tool.name for tool in tools]), 
        tuple([toolset_name for toolset_name in toolsets.keys()])
    )
    input_hash = hashlib.sha256(pickle.dumps(input_bundle)).hexdigest()

    if input_hash not in cache.keys() or ignore_cache:
        # log_internal_event(f"{deps.log_prefix} - GENERATES RESPONSE")

        if debug:
            input("Debug agent_step")

        agent = Agent(
            model=client,
            system_prompt=task,
            # system_prompt=task + response_format,
            tools=tools,
            toolsets=[toolsets[toolset_name] for toolset_name in toolsets],
            capabilities=[hooks],
            deps_type=AgentDeps
        )

        attempts=0
        while True:
            try:
                # log_internal_event("run sync start")
                with disable_threads():
                    try: 
                        result = agent.run_sync(
                            user_prompt="""
                            {user_prompt}

                            {response_format}
                            """.format(response_format=response_format, user_prompt=user_prompt),
                            # Add history here if not thinking, else only refer to the thinking step
                            # message_history=history if not synthetic_thinking else [],
                            message_history=history,
                            deps=deps,
                            usage_limits=UsageLimits(tool_calls_limit=20)
                        )
                    except ModelHTTPError as e:
                        # Fall back to empty response
                        return [], "", cache
                # log_internal_event("run sync done")
                break
            except Exception as e:
                attempts+=1
                if attempts>3:
                    raise e
                continue
        cache[input_hash] = {
            "new_messages": result.new_messages(),
            "output": result.output,
        }
    return cache[input_hash]["new_messages"], cache[input_hash]["output"], cache

async def async_agent_step(client: OpenAIChatModel, deps: AgentDeps, task: str, response_format: str, user_prompt: str,  tools: list[Tool] = [], toolsets: dict[str, MCPServerStreamableHTTP] = {}, history: list[ModelMessage] = [], debug: bool = False, cache: dict = {}, ignore_cache: bool = False, metadata: dict = None):
    """
    Args:
        prefix: a prefix to add when logging

    Returns:
        current_history: the new messages generated right now
        result_output: the last message in the new messages
        cache: the updated cache that correlates inputs and outputs (used by agent_step if passed next time)
        ignore_cache: ignore existing cache and regenerate response, useful in retries after errors
        metadata: metadata useful for matching caches without sharing history
    """
    # Loop through prompts until it stops calling tools and gives a final answer

    input_bundle = (
        task,
        response_format,
        user_prompt,
        metadata,
        tuple([tool.name for tool in tools]), 
        tuple([toolset_name for toolset_name in toolsets.keys()])
    )
    input_hash = hashlib.sha256(pickle.dumps(input_bundle)).hexdigest()

    if input_hash not in cache.keys() or ignore_cache:

        if debug:
            input("Debug agent_step")

        agent = Agent(
            model=client,
            system_prompt=task,
            tools=tools,
            toolsets=[toolsets[toolset_name] for toolset_name in toolsets],
            capabilities=[hooks],
            deps_type=AgentDeps
        )

        attempts=0
        while True:
            try:
                result = await agent.run(
                    user_prompt="""
                    {user_prompt}
                
                    {response_format}
                    """.format(response_format=response_format, user_prompt=user_prompt),
                    # Add history here if not thinking, else only refer to the thinking step
                    # message_history=history if not synthetic_thinking else [],
                    message_history=history,
                    deps=deps,
                    usage_limits=UsageLimits(tool_calls_limit=20)
                )
                break
            except Exception as e:
                attempts+=1
                if attempts>3:
                    raise e
                continue
        cache[input_hash] = {
            "new_messages": result.new_messages(),
            "output": result.output,
        }
    return cache[input_hash]["new_messages"], cache[input_hash]["output"], cache
