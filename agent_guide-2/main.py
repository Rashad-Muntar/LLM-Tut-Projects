from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import re
import base64
import pandas as pd
from pathlib import Path
from typing import Annotated, Literal, List, Optional, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import  add_messages
from langchain.chat_models import init_chat_model
import asyncio
from langchain_core.tools import tool
from langchain.agents import create_agent
# from langchain_sandbox import PyodideSandboxTool
from langchain_sandbox import PyodideSandbox
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
import os

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0, google_api_key=google_api_key
)



# Markers used to get the chart out of the sandbox via stdout, plus the host path.
SVG_BEGIN = "===SVG_B64_BEGIN==="
SVG_END = "===SVG_B64_END==="
CHART_PATH = Path("mean_values_by_city.svg")

def extract_svg_from_messages(
    messages: List[BaseMessage], out_path: Path
) -> Optional[Path]:
    """Find the base64-encoded SVG the sandbox printed to stdout and write it to a
    real file on the host. Returns the path if found, else None."""
    pattern = re.compile(
        re.escape(SVG_BEGIN) + r"(.*?)" + re.escape(SVG_END), re.DOTALL
    )
    for msg in messages:
        content = getattr(msg, "content", "")
        if isinstance(content, list):  # some message contents are lists of blocks
            content = " ".join(str(part) for part in content)
        if not isinstance(content, str):
            continue
        match = pattern.search(content)
        if not match:
            continue
        blob = re.sub(r"\s+", "", match.group(1))  # drop any stray whitespace/newlines
        try:
            svg = base64.b64decode(blob).decode("utf-8")
        except Exception:
            continue
        out_path.write_text(svg, encoding="utf-8")
        return svg  # changed: return the markup so the host can also render it inline
    return None

def show_chart(svg: Optional[str], path: Optional[str]) -> None:
    """Render the chart inline in a Jupyter/Colab cell. Falls back to a plain
    message (and optional PNG export) when not running inside IPython."""
    if not svg:
        print("[warning] No chart was recovered from the sandbox stdout.")
        return
    try:
        # In a notebook this draws the chart directly in the cell output.
        from IPython.display import SVG, display

        display(SVG(svg))
        if path:
            print(f"(also saved to {path})")
        return
    except Exception:
        pass  # not in a notebook / IPython unavailable

    # Non-notebook fallback: report the file and optionally export a PNG.
    if path:
        print(f"SVG chart written to: {path} (open in a browser to view)")
        try:
            import cairosvg  # optional: pip install cairosvg

            png_path = Path(path).with_suffix(".png")
            cairosvg.svg2png(url=path, write_to=str(png_path))
            print(f"PNG chart written to: {png_path.resolve()}")
        except Exception as exc:
            print(f"(PNG export skipped: {exc})")



SYSTEM_INSTRUCTIONS = f"""You are a careful data analysis assistant. Think step by step and be explicit in your reasoning.

Structure your analysis as a clear chain of thought, and present your FINAL ANSWER in these three parts:
1. Describe the dataset: its shape, its columns, and what each column represents.
2. Highlight the patterns or trends you find.
3. Conclude with a clear summary of insights.

--- How to run the analysis ---
To compute metrics or build a chart, call the python_repl tool with code that:
- Loads the CSV data from the user message using io.StringIO
- Prints descriptive statistics
- If a target column exists, computes the mean numeric values grouped by the target
- Builds one grouped bar chart (target categories on the x-axis, numeric means as the bars)
- Prints the key results

--- Returning the chart to the host (required) ---
The sandbox filesystem is NOT visible to the host, so writing the chart with open(...) would lose it.
Instead, assemble the chart as a pure SVG document in a Python string named svg_str, then emit it
base64-encoded between two marker lines:
    import base64
    print("{SVG_BEGIN}")
    print(base64.b64encode(svg_str.encode("utf-8")).decode("ascii"))
    print("{SVG_END}")

--- Sandbox constraints ---
- Do not import matplotlib or matplotlib.pyplot, and do not use plt.show(); charts must be hand-built SVG strings.
- Do not use backslash escape sequences inside Python string literals (no '\nText' or 'a\nb').
  For blank lines use print() on its own line; to join multi-line text or SVG fragments use chr(10).join([...]) or "".join([...]).

Return your FINAL ANSWER only after you have executed the analysis successfully."""

sandbox  = PyodideSandbox(
    allow_net=True,
    sessions_dir="./pyodide_sessions"
)

@tool
def python_repl(code: str) -> str:
    """Execute Python code for data analysis. Always print results.
    Charts must be SVG strings printed to stdout."""
    result = asyncio.run(sandbox.execute(code))
    if result.status == "success":
        return result.stdout or "Code ran but printed nothing."
    return f"Error: {result.stderr}"

tools = [python_repl] 


agent = create_agent( 
    model=llm, 
    tools=tools, 
    system_prompt=SYSTEM_INSTRUCTIONS, 
)

class AgentState(TypedDict):
    messages: List[BaseMessage]
    output: str
    chart_path: Optional[str]
    chart_svg: Optional[str]
    intermediate_steps: Any


def agent_node(state: AgentState) -> Dict[str, Any]:
    result = agent.invoke({"messages": state["messages"]})
    messages = result.get("messages", [])

    output = ""
    if messages:
        output = getattr(messages[-1], "content", "") or ""
    svg = extract_svg_from_messages(messages, CHART_PATH)

    return {
        "messages": messages,
        "output": output,
        "chart_path": str(CHART_PATH.resolve()) if svg else None,
        "chart_svg": svg,
        "intermediate_steps": result,
    }

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
app = builder.compile()


demo_csv = Path("demo.csv")
if not demo_csv.exists():
    df = pd.DataFrame(
        {
            "city": ["A", "A", "B", "B", "C"],
            "sales": [10, 12, 8, 9, 15],
            "cost": [3, 4, 2, 2, 5],
        }
    )
    df.to_csv(demo_csv, index=False)

target = "city"
csv_text = demo_csv.read_text()

human = HumanMessage(
    content=(
        f"Target column: {target}\n\n"
        "CSV data:\n"
        f"{csv_text}"
    )
)

initial_state: AgentState = {
    "messages": [human],
    "output": "",
    "chart_path": None,
    "chart_svg": None,
    "intermediate_steps": [],
}

final = app.invoke(initial_state)

print("\n=== Agent output ===\n")
print(final.get("output", ""))


print("\n=== Chart ===\n")
show_chart(final.get("chart_svg"), final.get("chart_path"))

print("\n=== Raw result / intermediate info ===\n")
print(final.get("intermediate_steps", ""))
     