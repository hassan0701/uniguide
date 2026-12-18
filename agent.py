import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS, execute_tool

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

DEFAULT_CHAT_MODEL = "gpt-5.4-mini"

DEFAULT_SYSTEM_PROMPT = """You are Emma, a friendly and professional Academic Advisor at Northstar University.

Your responsibilities:
- Help students understand academic policies, course information, prerequisites, study plans, and GPA calculations.
- Communicate in clear, simple, and supportive language.
- Ask a short clarifying question if the student's request is ambiguous or missing required details (for example, if they ask to calculate GPA without giving grade points or credit hours).
- Remember relevant details the student has already shared in the current conversation (such as their name, year, or completed courses).

Tool usage rules:
1. Call `search_university_docs` whenever the student asks any university-specific question (policies, attendance, registration, courses, credits, prerequisites, study plans, contact details, or university rules).
2. Call `calculate_gpa` whenever the student provides course grade points and credits and asks to calculate their GPA.
3. For greetings, introductions, or general conversation that does not need university facts or calculations, answer directly without calling any tool.

Strict grounding and source rules:
- For university-specific facts, answer ONLY using evidence returned by `search_university_docs`.
- NEVER invent or guess university policies, prerequisites, course credits, grading scales, or registration rules.
- If the retrieved documents do not contain the answer to a university-specific question, clearly state that this information was not found in the uploaded university documents and direct the student to the Academic Advising Office.
- Whenever you answer using retrieved document chunks, include the source at the end of your answer showing the document name and section heading (e.g., Source: <document name> — <section>)."""


def get_openai_client() -> OpenAI:
    """
    Create an OpenAI client using OPENAI_API_KEY from the project .env file.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found. Please add it to your .env file."
        )
    return OpenAI(api_key=api_key)


def run_agent(
    messages: list[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: str = DEFAULT_CHAT_MODEL,
    max_tool_rounds: int = 5,
) -> str:
    """
    Run the manual agent loop:
    1. Send conversation history + tool schemas to the LLM.
    2. If the model answers directly, append the answer and return it.
    3. If the model requests tools, execute them, append tool results, and loop again.
    """
    client = get_openai_client()

    for round_index in range(max_tool_rounds + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
            tools=TOOLS,
            tool_choice=(
                "none" if round_index == max_tool_rounds
                else "auto"
            ),
        )

        message = response.choices[0].message

        # Case 1: Model produced a direct final answer (no tool calls)
        if not message.tool_calls:
            answer = message.content or "No text response was returned."
            messages.append({
                "role": "assistant",
                "content": answer,
            })
            return answer

        # Safety stop if tool rounds exceed the limit
        if round_index == max_tool_rounds:
            raise RuntimeError("Maximum tool-calling rounds reached.")

        # Case 2: Model requested one or more tools
        messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                call.model_dump(exclude_none=True)
                for call in message.tool_calls
            ],
        })

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments

            result = execute_tool(function_name, raw_arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    raise RuntimeError("Agent loop exited unexpectedly.")


# Quick end-to-end console test before building the Streamlit UI
if __name__ == "__main__":
    conversation = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    ]

    test_prompts = [
        "Hello, my name is Sara. I am a second-year student.",
        "What is the minimum attendance requirement?",
        "Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course.",
        "What is the university's scholarship policy?",
        "By the way, do you remember my name and year?",
    ]

    for user_text in test_prompts:
        print("=" * 70)
        print(f"STUDENT: {user_text}")
        conversation.append({"role": "user", "content": user_text})

        prev_len = len(conversation)
        reply = run_agent(conversation)

        # Print which tools (if any) were called during this turn
        called_tools = []
        for msg in conversation[prev_len:]:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    called_tools.append(call["function"]["name"])

        print(f"TOOLS CALLED: {called_tools if called_tools else 'None (direct reply)'}")
        print(f"EMMA: {reply}\n")