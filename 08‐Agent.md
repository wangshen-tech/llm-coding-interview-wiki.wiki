[返回目录](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki)

## 8.1 工具注册与函数调用描述

工具注册表维护名称、用途、参数约束和执行函数。模型读取 JSON Schema，返回工具名和参数。程序检查名称与参数，然后执行登记的函数并记录结果。下面只登记可预测的本地计算示例。

~~~~python
from dataclasses import dataclass
import json


@dataclass
class Tool:
    description: str
    function: object
    fields: dict


class Registry:
    TYPES = {str: "string", int: "integer", bool: "boolean"}

    def __init__(self):
        self.tools = {}

    def register(self, name, description, function, fields):
        if name in self.tools:
            raise ValueError("工具名称重复")
        if any(kind not in self.TYPES for kind in fields.values()):
            raise ValueError("参数类型不受支持")
        self.tools[name] = Tool(description, function, dict(fields))

    def schemas(self):
        return [{"type": "function", "function": {
            "name": name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": self.TYPES[kind]}
                               for key, kind in tool.fields.items()},
                "required": list(tool.fields),
                "additionalProperties": False,
            },
        }} for name, tool in self.tools.items()]

    def run(self, name, arguments):
        if name not in self.tools:
            return {"error": "找不到工具"}
        tool = self.tools[name]
        if not isinstance(arguments, dict) or arguments.keys() != tool.fields.keys():
            return {"error": "参数字段有误"}
        if any(type(arguments[key]) is not kind for key, kind in tool.fields.items()):
            return {"error": "参数类型有误"}
        try:
            return {"value": tool.function(**arguments)}
        except (ValueError, TypeError, ArithmeticError) as error:
            return {"error": str(error)}


registry = Registry()
registry.register("estimate_minutes", "根据页数与每页分钟估计阅读时长",
                  lambda pages, minutes_per_page: pages * minutes_per_page,
                  {"pages": int, "minutes_per_page": int})
assert registry.run("estimate_minutes", {"pages": 12, "minutes_per_page": 2}) == {"value": 24}
~~~~

## 8.2 ReAct Agent

每轮根据当前问题和先前观察选择动作。动作交给工具，工具结果作为下一轮观察。模型可以在获得足够信息后返回最终回答。这个例子将模型适配器约定为输出 `{"tool": ..., "args": ...}` 或 `{"final": ...}`，以步数约束循环。

~~~~python
def react(model, question, registry, *, max_steps=6):
    transcript = [{"question": question}]
    for _ in range(max_steps):
        decision = model(transcript, registry.schemas())
        if "final" in decision:
            return {"answer": decision["final"], "steps": transcript[1:]}
        name = decision.get("tool", "")
        arguments = decision.get("args", {})
        result = registry.run(name, arguments)
        transcript.append({"action": name, "arguments": arguments, "observation": result})
    return {"error": "达到步数上限", "steps": transcript[1:]}


def choose_react_action(transcript, schemas):
    if len(transcript) == 1:
        return {"tool": "estimate_minutes", "args": {"pages": 12, "minutes_per_page": 2}}
    minutes = transcript[-1]["observation"]["value"]
    return {"final": f"预计需要 {minutes} 分钟。"}


assert react(choose_react_action, "读完 12 页需要多久？", registry)["answer"] == "预计需要 24 分钟。"
~~~~

## 8.3 函数调用循环

使用原生函数调用结构时，模型一次可返回多条调用。先将这一轮的 assistant 消息写入历史，再为每条调用补一条工具消息。`tool_call_id` 将结果与对应的调用配对。参数 JSON 解析错误也可作为结果交回模型处理。

~~~~python
def function_call_loop(model, question, registry, *, max_rounds=6):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_rounds):
        response = model(messages, registry.schemas())
        messages.append(response)
        calls = response.get("tool_calls") or []
        if not calls:
            return response.get("content", "")
        for call in calls:
            function = call["function"]
            try:
                arguments = json.loads(function["arguments"])
                result = registry.run(function["name"], arguments)
            except json.JSONDecodeError:
                result = {"error": "参数 JSON 无法解析"}
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
    return "达到工具调用轮数上限。"


def mock_model(messages, tools):
    if messages[-1]["role"] == "tool":
        result = json.loads(messages[-1]["content"])
        return {"role": "assistant", "content": f"预计 {result['value']} 分钟。"}
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "reading_duration",
        "type": "function",
        "function": {"name": "estimate_minutes",
                     "arguments": json.dumps({"pages": 12, "minutes_per_page": 2})},
    }]}


assert function_call_loop(mock_model, "读 12 页，每页 2 分钟。", registry) == "预计 24 分钟。"
~~~~

## 8.4 摘要缓冲记忆

保留最近若干轮原始消息，将更早的完整轮次压缩到滚动摘要。摘要保存已确定的约束、偏好与尚未完成的事项，近期消息保留细节。真实上下文预算可以用 tokenizer 计数。更新摘要成功后再裁剪旧消息，确保摘要过程失败时仍保留对话。

~~~~python
class SummaryBufferMemory:
    def __init__(self, summarize, keep_turns=2):
        if keep_turns < 0:
            raise ValueError("保留轮数必须非负")
        self.summarize = summarize
        self.keep_turns = keep_turns
        self.summary = ""
        self.turns = []

    def add_turn(self, user, assistant):
        self.turns.append((user, assistant))
        overflow = len(self.turns) - self.keep_turns
        if overflow > 0:
            updated_summary = self.summarize(self.summary, self.turns[:overflow])
            self.summary = updated_summary
            self.turns = self.turns[overflow:]

    def context(self):
        return {"summary": self.summary, "recent_turns": list(self.turns)}


memory = SummaryBufferMemory(lambda old, turns: " ".join([old, *(q for q, _ in turns)]).strip(), 1)
memory.add_turn("先练线性回归。", "收到。")
memory.add_turn("接着练 K-Means。", "收到。")
assert memory.context() == {"summary": "先练线性回归。", "recent_turns": [("接着练 K-Means。", "收到。")]}
~~~~

## 8.5 规划与执行

规划器先拆解任务并标出步骤依赖，执行器依次读取已完成结果。工具失败时返回失败步骤及已有结果，供上层决定是否修订计划。结果引用只允许依赖已经完成的步骤。

~~~~python
def execute_plan(plan, registry, *, max_steps=8):
    if len(plan) > max_steps:
        return {"error": "计划超过步数预算", "results": {}}
    results = {}
    for step in plan:
        sid = step["id"]
        if sid in results:
            return {"error": "步骤编号重复", "step": sid, "results": results}
        arguments = {}
        for key, value in step["arguments"].items():
            if isinstance(value, dict) and set(value) == {"from"}:
                dependency = value["from"]
                if dependency not in results:
                    return {"error": "依赖尚未完成", "step": sid, "results": results}
                value = results[dependency]
            arguments[key] = value
        outcome = registry.run(step["tool"], arguments)
        if "error" in outcome:
            return {"error": outcome["error"], "step": sid, "results": results}
        results[sid] = outcome["value"]
    return {"results": results}


registry.register("double", "将整数乘二", lambda number: number * 2, {"number": int})
plan = [
    {"id": "minutes", "tool": "estimate_minutes", "arguments": {"pages": 12, "minutes_per_page": 2}},
    {"id": "two_sessions", "tool": "double", "arguments": {"number": {"from": "minutes"}}},
]
assert execute_plan(plan, registry)["results"] == {"minutes": 24, "two_sessions": 48}
~~~~
