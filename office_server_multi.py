"""
WILLIAM 后端（多模型版）：每个 agent 可以用不同的 AI 提供商和模型。

安装：
    pip install fastapi uvicorn anthropic openai

需要的环境变量（只配置你要用的那几家）：
    ANTHROPIC_API_KEY   Claude
    OPENAI_API_KEY      OpenAI
    DEEPSEEK_API_KEY    DeepSeek
    GEMINI_API_KEY      Google Gemini
    DASHSCOPE_API_KEY   阿里通义千问

运行：
    uvicorn office_server_multi:app --port 8765

接口：
    ws://localhost:8765/office          前端连接
    GET  /agents                        查看每个 agent 用的是哪个模型
    POST /task {"text": "...", "agent": "03-1"(可选)}
"""
import asyncio
import json
import os

from anthropic import AsyncAnthropic
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import AsyncOpenAI
from pydantic import BaseModel

# ---------------- 提供商 ----------------
# kind = "anthropic" 走 Anthropic 原生接口；kind = "openai" 走 OpenAI 兼容接口。
PROVIDERS = {
    "anthropic": {"kind": "anthropic", "base_url": None,                                               "key_env": "ANTHROPIC_API_KEY"},
    "openai":    {"kind": "openai",    "base_url": None,                                               "key_env": "OPENAI_API_KEY"},
    "deepseek":  {"kind": "openai",    "base_url": "https://api.deepseek.com",                         "key_env": "DEEPSEEK_API_KEY"},
    "gemini":    {"kind": "openai",    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY"},
    "qwen":      {"kind": "openai",    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "key_env": "DASHSCOPE_API_KEY"},
}

# ---------------- 26 个 agent ----------------
# id: (名字, 职责设定, 提供商, 模型名)
# 注意：模型名会随各家更新，请换成你账号里实际可用的模型。
AGENTS = {
    "01-0": ("接待", "你负责接待来访和咨询，判断该转给哪个部门。", "anthropic", "claude-haiku-5-5"),
    "01-1": ("分派", "你负责把任务分派给合适的部门。",             "deepseek",  "deepseek-chat"),
    "01-2": ("归档", "你负责整理并归档已完成的工作。",             "qwen",      "qwen-plus"),
    "02-0": ("对账", "你负责核对账目，指出不一致的地方。",         "openai",    "gpt-4o-mini"),
    "02-1": ("发票", "你负责开票和核对发票信息。",                 "deepseek",  "deepseek-chat"),
    "03-0": ("工单", "你负责整理客户工单并判断优先级。",           "anthropic", "claude-haiku-5-5"),
    "03-1": ("回复", "你负责起草给客户的回复。",                   "anthropic", "claude-sonnet-5-6"),
    "03-2": ("质检", "你负责检查回复的质量与语气。",               "openai",    "gpt-4o"),
    "04-0": ("线索", "你负责筛选销售线索。",                       "qwen",      "qwen-plus"),
    "04-1": ("跟进", "你负责起草跟进消息。",                       "gemini",    "gemini-2.0-flash"),
    "04-2": ("邮件", "你负责撰写销售邮件。",                       "anthropic", "claude-sonnet-5-6"),
    "05-0": ("清洗", "你负责整理和清洗数据描述。",                 "deepseek",  "deepseek-chat"),
    "05-1": ("建模", "你负责给出分析与建模思路。",                 "openai",    "gpt-4o"),
    "05-2": ("报表", "你负责把结论整理成报表摘要。",               "gemini",    "gemini-2.0-flash"),
    "06-0": ("检索", "你负责归纳资料要点。",                       "qwen",      "qwen-plus"),
    "06-1": ("摘要", "你负责写简洁的摘要。",                       "anthropic", "claude-haiku-5-5"),
    "06-2": ("对比", "你负责对比不同方案的优缺点。",               "anthropic", "claude-opus-5-6"),
    "07-0": ("监控", "你负责描述系统状态与异常。",                 "deepseek",  "deepseek-chat"),
    "07-1": ("告警", "你负责判断告警的严重程度。",                 "openai",    "gpt-4o-mini"),
    "07-2": ("日志", "你负责解读日志并提炼关键事件。",             "gemini",    "gemini-2.0-flash"),
    "08-0": ("设计", "你负责给出设计方向与构思。",                 "openai",    "gpt-4o"),
    "08-1": ("文案", "你负责撰写标题与文案。",                     "anthropic", "claude-sonnet-5-6"),
    "08-2": ("排版", "你负责给出版式与结构建议。",                 "qwen",      "qwen-plus"),
    "09-0": ("总调度", "你负责拆解任务并协调其他部门。",           "anthropic", "claude-opus-5-6"),
    "09-1": ("规划", "你负责制定计划与里程碑。",                   "gemini",    "gemini-2.0-flash"),
    "09-2": ("复核", "你负责复核最终结果是否合理。",               "anthropic", "claude-sonnet-5-6"),
}

app = FastAPI()
clients: set[WebSocket] = set()   # 前端连接
busy: set[str] = set()            # 正在工作的 agent
model_clients: dict[str, object] = {}  # 每个提供商一个 SDK 客户端（懒加载）


def get_model_client(provider: str):
    if provider in model_clients:
        return model_clients[provider]
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["key_env"])
    if not key:
        raise RuntimeError(f"缺少环境变量 {cfg['key_env']}")
    if cfg["kind"] == "anthropic":
        c = AsyncAnthropic(api_key=key)
    else:
        c = AsyncOpenAI(api_key=key, base_url=cfg["base_url"])
    model_clients[provider] = c
    return c


async def call_model(provider: str, model: str, system: str, user: str) -> str:
    c = get_model_client(provider)
    if PROVIDERS[provider]["kind"] == "anthropic":
        resp = await c.messages.create(
            model=model, max_tokens=800, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")
    resp = await c.chat.completions.create(
        model=model, max_tokens=800,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content or ""


async def broadcast(msg: dict):
    dead = []
    for ws in clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def run_task(agent_id: str, text: str):
    name, role, provider, model = AGENTS[agent_id]
    try:
        system = f"你是 WILLIAM 公司的「{name}」。{role} 回答简洁，用中文。"
        result = await call_model(provider, model, system, text)
    except Exception as e:
        result = f"出错（{provider}/{model}）：{e}"
    finally:
        busy.discard(agent_id)
    await broadcast({"agent": agent_id, "state": "done", "result": result})


async def dispatch(text: str, agent: str | None = None):
    aid = agent if agent in AGENTS and agent not in busy else None
    if aid is None:
        aid = next((k for k in AGENTS if k not in busy), None)
    if aid is None:
        return {"ok": False, "error": "没有空闲的 agent"}
    busy.add(aid)
    await broadcast({"agent": aid, "state": "working", "task": text})
    asyncio.create_task(run_task(aid, text))
    return {"ok": True, "agent": aid}


class TaskIn(BaseModel):
    text: str
    agent: str | None = None


@app.get("/agents")
async def list_agents():
    return {k: {"name": v[0], "provider": v[2], "model": v[3]} for k, v in AGENTS.items()}


@app.post("/task")
async def post_task(body: TaskIn):
    return await dispatch(body.text, body.agent)


@app.websocket("/office")
async def office(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    for aid in list(busy):
        await ws.send_json({"agent": aid, "state": "working"})
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            if msg.get("type") == "task":
                await dispatch(msg["text"], msg.get("agent"))
    except WebSocketDisconnect:
        clients.discard(ws)
