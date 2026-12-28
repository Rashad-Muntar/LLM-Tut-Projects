import os, json, uuid
from typing import Annotated, List, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
import os
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
import serpapi
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

@tool("internet_search")
def internet_search(query: str) -> str:
    """Search Google via SerpAPI for up to date information. Returns compact JSON."""
    key = os.getenv("SERPAPI_API_KEY")
    if not key:
        return "[]"
    client = serpapi.Client(api_key=key)
    
    # data = params.get_dict()
    data = client.search({"engine": "google", "q": query, "api_key": key, "num": 5, "hl": "en", "gl": "us"})
    out = []
    for r in (data.get("organic_results") or [])[:5]:
        out.append({
            "title": r.get("title"),
            "link": r.get("link"),
            "snippet": r.get("snippet"),
            "source": r.get("source"),
        })
    return json.dumps(out, ensure_ascii=False)

tools = [internet_search]


gen_llm       = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, google_api_key=google_api_key)   # creative, cheaper
judge_llm     = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, google_api_key=google_api_key)   # stricter judge
research_llm  = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, google_api_key=google_api_key).bind_tools(tools, tool_choice="auto")
writer_llm    = gen_llm  # reuse small model for drafting


class Option(BaseModel):
    title: str
    audience: str
    angle: str
    outline: List[str] = Field(min_items=5, max_items=5)
    rationale: str

class OptionsPayload(BaseModel):
    options: List[Option] = Field(min_items=3, max_items=3)

class ChoicePayload(BaseModel):
    choice_index: int = Field(ge=0, le=2)
    rationale: str

class Queries(BaseModel):
    queries: List[str] = Field(min_items=3, max_items=5)


class BlogState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    topic: str
    options_json: str | None
    choice_json: str | None
    sources_json: str | None
    draft: str | None

def propose_options(state: BlogState) -> BlogState:
    """Generator (small): propose 3 creative approaches (ToT-style branching)."""
    proposer = gen_llm.with_structured_output(OptionsPayload)
    prompt = (
        "Generate exactly 3 distinct approaches for a developer-focused blog on:\n"
        f"{state['topic']}\n\nFor each option, provide: title, audience, angle, "
        "a 5-bullet outline, and a concise rationale."
    )
    payload: OptionsPayload = proposer.invoke(prompt)
    state["options_json"] = payload.model_dump_json()
    state["messages"].append(AIMessage(content=state["options_json"]))
    return state

def reflect_and_select(state: BlogState) -> BlogState:
    """Judge (stronger): critique options and select best one."""
    chooser = judge_llm.with_structured_output(ChoicePayload)
    eval_prompt = (
        "Evaluate the 3 approaches for clarity, originality, developer relevance, "
        "and feasibility under time constraints. Pick ONE by index 0..2 and justify.\n\n"
        f"Options JSON:\n{state['options_json']}"
    )
    choice: ChoicePayload = chooser.invoke(eval_prompt)
    # Defensive clamp
    opts = json.loads(state["options_json"])["options"]
    idx = max(0, min(choice.choice_index, len(opts)-1))
    choice.choice_index = idx
    state["choice_json"] = choice.model_dump_json()
    state["messages"].append(AIMessage(content=state["choice_json"]))
    return state

def research_with_tools(state: BlogState) -> BlogState:
    """Researcher (tool-using): propose queries, call search tool(s), synthesize sources JSON."""
    # 1) Ask for tight queries (structured)
    q_llm = research_llm.with_structured_output(Queries)
    q_payload: Queries = q_llm.invoke(
        "Propose 3–5 precise web queries (docs/repos/papers/blog posts) to support the chosen approach.\n"
        f"Topic: {state['topic']}\nOptions: {state['options_json']}\nChoice: {state['choice_json']}"
    )

    # 2) Call tool(s) explicitly (deterministic, observable)
    findings = []
    for q in q_payload.queries:
        res = internet_search.invoke({"query": q})
        try:
            findings.append({"query": q, "results": json.loads(res)})
        except Exception:
            findings.append({"query": q, "results": []})

    # 3) Synthesize to a clean JSON list of sources
    synth_prompt = (
        "From these search findings, produce JSON list 'sources': "
        "[{query, top_findings: [3-5 bullets], suggested_citations: [{title, url}]}]. "
        "Return JSON only."
    )
    synth = research_llm.invoke([
        ("system", "Return JSON only."),
        HumanMessage(content=json.dumps(findings, ensure_ascii=False))
    ])
    state["sources_json"] = synth.content
    state["messages"].append(AIMessage(content=state["sources_json"]))
    return state

def draft_outline_and_intro(state: BlogState) -> BlogState:
    """Writer (small): outline + intro from chosen plan and sources."""
    system = (
        "You are a senior technical writer. Using the chosen approach and sources, produce:\n"
        "1) Final title\n2) Audience sentence\n3) 5-section outline (2–3 bullets each)\n"
        "4) 150–200 word intro. Be clear, concrete, and avoid hype."
    )
    ai = writer_llm.invoke([
        ("system", system),
        HumanMessage(content=f"Choice:\n{state['choice_json']}\n\nSources:\n{state['sources_json']}")
    ])
    state["draft"] = ai.content
    state["messages"].append(ai)
    return state

graph = StateGraph(BlogState)
graph.add_node("propose", propose_options)        # small creative generator
graph.add_node("reflect", reflect_and_select)     # stronger judge/reflector
graph.add_node("research", research_with_tools)   # tool-using researcher
graph.add_node("draft", draft_outline_and_intro)  # small writer

graph.add_edge(START, "propose")
graph.add_edge("propose", "reflect")
graph.add_edge("reflect", "research")
graph.add_edge("research", "draft")
graph.add_edge("draft", END)

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

cfg = {"configurable": {"thread_id": f"blog-{uuid.uuid4()}"}, "recursion_limit": 40}
initial: BlogState = {
    "messages": [HumanMessage(content="Plan a blog post about AI agents for developers.")],
    "topic": "AI Agents for Developers: From LLMs to Tool-Using Systems",
    "options_json": None,
    "choice_json": None,
    "sources_json": None,
    "draft": None,
}

for update in app.stream(initial, config=cfg, stream_mode="updates"):
    for node, payload in update.items():
        print(f"\n[enter {node}] keys: {list(payload.keys())}")
        if "messages" in payload and payload["messages"]:
            m = payload["messages"][-1]
            text = getattr(m, "content", "")
            print((text if isinstance(text, str) else str(text))[:400], "...")

final = app.get_state(cfg).values
print("\n===== FINAL DRAFT =====\n")
print((final.get("draft") or ""))